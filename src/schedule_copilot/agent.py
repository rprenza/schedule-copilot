"""The Schedule Copilot agent.

Pipeline (each step is a LangChain runnable call so it can be traced in MLflow):
  1. route      - decide whether the question needs the schedule (SQL), the documents, or both
  2. text2sql   - generate SQL, validate it with guardrails, execute read-only;
                  on error, feed the error back to the model and retry (self-correction)
  3. retrieve   - fetch relevant document chunks
  4. answer     - write the answer using ONLY the evidence, citing [A0123] activity IDs
                  and [doc#chunk] sources
  5. verify     - check every citation exists in the evidence (citation precision)
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from .db import SCHEMA_DOC, Database, QueryResult
from .guardrails import UnsafeSQL, extract_sql, validate
from .retriever import Retriever

ROUTE_PROMPT = """Classify the user question about a construction project. Two sources are available:
- Programme data: structured fields only, per activity and revision (names, WBS, zone, level, planned dates,
  durations, float, percent complete, status, criticality, logic links). It contains no explanations,
  causes, rules or procedures.
- Project documents (text): the monthly progress report (progress, causes of delay, risks), contract notes
  (contractual procedures and definitions), method statements (how the work is carried out) and the
  commissioning plan (testing and handover).
Reply with exactly one word:
- SQL   if the answer is a fact, list, count or date that can be read or computed from the programme data
- DOCS  if it asks why something happens, how something is done, what a term or rule means, or about procedures
- BOTH  if it needs both."""

SQL_PROMPT = f"""You translate questions about a construction programme into ONE SQLite SELECT query.
{SCHEMA_DOC}
Return only the SQL, no explanation."""

ANSWER_PROMPT = """You are a construction planning assistant. Answer the question using ONLY the evidence below.
Citations:
- When you mention an activity, cite its activity_id exactly as it appears in the SQL result, in square brackets.
- When you use a document excerpt, cite the label shown in square brackets at the start of that excerpt, copied exactly.
- Cite only labels and IDs that literally appear in the evidence. Never cite the SQL query, column names, row
  numbers or made-up labels. A fact from an aggregate result (a count, a total, a percentage) needs no citation.
Content:
- If the evidence is insufficient, say so plainly. Never invent dates, numbers or activities.
- Be concise: a direct answer first, then up to 5 supporting bullets."""

CITE_RE = re.compile(r"\[(A\d{4}|[\w\-]+\.md#\d+)\]")


@dataclass
class AgentResult:
    question: str
    route: str
    sql: str | None = None
    sql_error: str | None = None
    rows: QueryResult | None = None
    doc_ids: list[str] = field(default_factory=list)
    answer: str = ""
    citations: list[str] = field(default_factory=list)
    unsupported_citations: list[str] = field(default_factory=list)
    sql_attempts: int = 0
    latency_s: float = 0.0          # end-to-end latency EXCLUDING time spent waiting on rate limits (HTTP 429)
    wall_latency_s: float = 0.0     # end-to-end wall-clock latency, including rate-limit waits
    throttle_wait_s: float = 0.0    # time spent on rejected (429) calls and backoff sleeps
    rate_limit_retries: int = 0
    tokens: int = 0


def is_rate_limit(e: Exception) -> bool:
    """True for HTTP 429 / rate-limit errors from OpenAI-compatible or Databricks clients."""
    if getattr(e, "status_code", None) == 429 or type(e).__name__ == "RateLimitError":
        return True
    msg = str(e)
    return "429" in msg or "REQUEST_LIMIT_EXCEEDED" in msg or "rate limit" in msg.lower()


class ScheduleCopilot:
    def __init__(self, llm: BaseChatModel, db: Database | None = None, retriever: Retriever | None = None,
                 max_sql_retries: int = 2, max_rate_limit_retries: int = 12, backoff_s: float = 2.0,
                 max_backoff_s: float = 30.0):
        self.llm, self.db = llm, db or Database()
        self.retriever = retriever or Retriever()
        self.max_sql_retries = max_sql_retries
        # Rate-limit handling lives here (not in the HTTP client) so that the waiting time can be measured
        # and excluded from latency: on shared/free endpoints 429 back-off otherwise dominates the numbers.
        self.max_rate_limit_retries, self.backoff_s, self.max_backoff_s = max_rate_limit_retries, backoff_s, max_backoff_s

    # -- helpers -----------------------------------------------------------------
    def _invoke(self, messages, res: AgentResult):
        delay = self.backoff_s
        for attempt in range(self.max_rate_limit_retries + 1):
            t0 = time.perf_counter()
            try:
                return self.llm.invoke(messages)
            except Exception as e:  # noqa: BLE001
                if not is_rate_limit(e) or attempt == self.max_rate_limit_retries:
                    raise
                res.rate_limit_retries += 1
                time.sleep(delay)
                res.throttle_wait_s += time.perf_counter() - t0   # rejected call + back-off sleep
                delay = min(delay * 2, self.max_backoff_s)

    def _call(self, system: str, user: str, res: AgentResult) -> str:
        msg = self._invoke([SystemMessage(system), HumanMessage(user)], res)
        usage = getattr(msg, "usage_metadata", None) or {}
        res.tokens += int(usage.get("total_tokens", 0))
        return msg.content if isinstance(msg.content, str) else str(msg.content)

    def route(self, q: str, res: AgentResult) -> str:
        out = self._call(ROUTE_PROMPT, q, res).strip().upper()
        for label in ("BOTH", "SQL", "DOCS"):
            if label in out:
                return label
        return "BOTH"

    def text2sql(self, q: str, res: AgentResult) -> None:
        user, last_err = q, None
        for attempt in range(1, self.max_sql_retries + 2):
            res.sql_attempts = attempt
            raw = self._call(SQL_PROMPT, user, res)
            try:
                sql = validate(extract_sql(raw))
                res.rows, res.sql, res.sql_error = self.db.run(sql), sql, None
                return
            except (UnsafeSQL, Exception) as e:  # noqa: BLE001 - surface DB errors to the model
                last_err = f"{type(e).__name__}: {e}"
                res.sql = extract_sql(raw)
                user = f"{q}\n\nYour previous SQL:\n{res.sql}\nfailed with: {last_err}\nReturn a corrected query."
        res.sql_error = last_err

    # -- main --------------------------------------------------------------------
    def ask(self, question: str) -> AgentResult:
        t0 = time.perf_counter()
        res = AgentResult(question=question, route="")
        res.route = self.route(question, res)
        evidence = []
        if res.route in ("SQL", "BOTH"):
            self.text2sql(question, res)
            if res.rows is not None:
                evidence.append(f"SQL used:\n{res.sql}\n\nResult:\n{res.rows.to_markdown()}")
            else:
                evidence.append(f"The programme query failed: {res.sql_error}")
        if res.route in ("DOCS", "BOTH"):
            hits = self.retriever.search(question, k=3)
            res.doc_ids = [c.chunk_id for c, _ in hits]
            evidence += [f"[{c.chunk_id}] {c.text}" for c, _ in hits]
        res.answer = self._call(ANSWER_PROMPT, f"Question: {question}\n\nEvidence:\n" + "\n\n".join(evidence), res)
        res.citations, res.unsupported_citations = self.verify(res)
        res.wall_latency_s = round(time.perf_counter() - t0, 3)
        res.throttle_wait_s = round(res.throttle_wait_s, 3)
        res.latency_s = round(res.wall_latency_s - res.throttle_wait_s, 3)
        return res

    def verify(self, res: AgentResult) -> tuple[list[str], list[str]]:
        cited = sorted(set(CITE_RE.findall(res.answer)))
        known = set(res.doc_ids)
        if res.rows is not None:  # any activity ID in any returned column counts as evidence
            known |= {str(v) for r in res.rows.rows for v in r if re.fullmatch(r"A\d{4}", str(v))}
        return cited, [c for c in cited if c not in known]
