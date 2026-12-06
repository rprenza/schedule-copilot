import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from eval.run_eval import evaluate, load_golden, results_match  # noqa: E402
from schedule_copilot.agent import ScheduleCopilot  # noqa: E402
from schedule_copilot.db import Database  # noqa: E402
from schedule_copilot.guardrails import UnsafeSQL, extract_sql, validate  # noqa: E402
from schedule_copilot.retriever import Retriever  # noqa: E402
from tests.oracle_llm import OracleLLM  # noqa: E402


# --- guardrails ---------------------------------------------------------------
@pytest.mark.parametrize("bad", [
    "DROP TABLE activities",
    "DELETE FROM activities",
    "SELECT 1; SELECT 2",
    "SELECT * FROM sqlite_master",
    "UPDATE activities SET status='Completed'",
])
def test_guardrails_block_unsafe(bad):
    with pytest.raises(UnsafeSQL):
        validate(bad)


def test_guardrails_add_limit_and_allow_cte():
    assert "LIMIT 200" in validate("SELECT activity_id FROM activities")
    validate("WITH x AS (SELECT * FROM activities) SELECT COUNT(*) FROM x")


@pytest.mark.parametrize("reply", [
    "Here you go:\n```sql\nSELECT 1;\n```",
    "```sqlite\nSELECT 1\n```",
    "```SQL\nSELECT 1\n```",
    "```\nSELECT 1\n```",
    "SELECT 1;",
])
def test_extract_sql_from_fenced_reply(reply):
    assert extract_sql(reply) == "SELECT 1"


# --- retrieval ----------------------------------------------------------------
def test_retriever_finds_relevant_chunk():
    hits = Retriever().search("wind speed crane lifting")
    assert hits and hits[0][0].chunk_id == "method_statement_facade.md#3"


# --- metric -------------------------------------------------------------------
def test_results_match_is_order_insensitive_and_allows_extra_columns():
    gold = [["A0002", "A0001"]]
    pred = [["A0001", "A0002"], ["Piling", "Columns"]]
    assert results_match(gold, pred)
    assert not results_match(gold, [["A0001"]])


def test_results_match_tolerates_gold_rounding_only():
    assert results_match([[60.8]], [[60.824742268041234]])     # unrounded but correct
    assert results_match([[15]], [[15.0]])
    assert not results_match([[60.8]], [[60.9]])
    assert not results_match([["A0101"]], [["A0101", "A0101"]])  # duplicates still count


# --- agent --------------------------------------------------------------------
def test_agent_self_corrects_bad_sql():
    llm = FakeListChatModel(responses=[
        "SQL",                                     # route
        "SELECT nope FROM activities",              # bad column -> DB error
        "SELECT COUNT(*) FROM activities WHERE revision_id='R02'",  # corrected
        "There are 291 activities.",               # answer
    ])
    res = ScheduleCopilot(llm).ask("How many activities?")
    assert res.sql_attempts == 2 and res.sql_error is None
    assert res.rows.rows[0][0] == 291


def test_agent_retries_rate_limits_and_excludes_wait_from_latency():
    class RateLimited(Exception):
        status_code = 429

    class FlakyLLM(FakeListChatModel):
        fails_left: int = 2

        def invoke(self, *a, **kw):
            if self.fails_left:
                self.fails_left -= 1
                raise RateLimited("429 REQUEST_LIMIT_EXCEEDED")
            return super().invoke(*a, **kw)

    llm = FlakyLLM(responses=["DOCS", "Crane lifting stops above the wind limit [method_statement_facade.md#1]"])
    res = ScheduleCopilot(llm, backoff_s=0.05).ask("At what wind speed does crane lifting stop?")
    assert res.rate_limit_retries == 2 and res.route == "DOCS"
    assert res.throttle_wait_s >= 0.1
    assert abs(res.wall_latency_s - res.throttle_wait_s - res.latency_s) < 0.01


def test_agent_flags_invented_citation():
    llm = FakeListChatModel(responses=["DOCS", "Crane stops at 12 m/s [method_statement_facade.md#3] [A9999]"])
    res = ScheduleCopilot(llm).ask("At what wind speed does crane lifting stop?")
    assert "A9999" in res.unsupported_citations


def test_eval_harness_end_to_end_with_oracle():
    golden = load_golden()
    summary, _ = evaluate(ScheduleCopilot(OracleLLM(golden=golden)), golden, Database())
    assert summary["execution_accuracy"] == 1.0 and summary["errors"] == 0
