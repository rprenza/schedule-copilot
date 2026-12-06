# Schedule Copilot

**Grounded GenAI Q&A over construction programmes: Text2SQL + document retrieval, with guardrails, citation checks and an evaluation harness. Runs locally or on Databricks (Free Edition), with MLflow tracing.**

Planners and project managers ask questions in plain English, for example *"Which envelope activities are critical in R02 and what is causing the facade delay?"*. The copilot queries the programme data, reads the project documents and answers. **Every activity and document it mentions is cited, and every citation is checked against the evidence.**

This is a compact, open version of the approach behind [FloatSight](https://app.floatsight.com), a production product I built and run: in a high-stakes domain, the model must never invent a date or an activity.

## Architecture

```
question
   │
   ▼
[1] Router (LLM) ──► SQL | DOCS | BOTH
   │
   ├─► [2] Text2SQL (LLM) ─► guardrails (sqlglot: single read-only SELECT, allow-listed tables, row limit)
   │        └─► execute (read-only DB) ─► on error: feed error back, retry (self-correction, max 2)
   │
   ├─► [3] Retrieval over project docs (TF-IDF locally; swap for Mosaic AI Vector Search on Databricks)
   │
   ▼
[4] Answer (LLM) using ONLY the evidence, citing [A0123] and [doc.md#n]
   │
   ▼
[5] Citation verification: flags any citation not present in the evidence
```

| Concern | How it's handled |
|---|---|
| Hallucinated numbers | All figures come from SQL results; the answer prompt forbids invented facts |
| Unsafe SQL | Parsed with `sqlglot`; writes/DDL, multiple statements and unknown tables are rejected; `LIMIT` enforced; DB opened read-only |
| Broken SQL | Error message is fed back to the model for a corrected query |
| Unverifiable answers | Citations are extracted and checked against the returned rows and retrieved chunks |
| Cost and latency | Tokens and latency are recorded per question and reported by the eval |
| Model lock-in | Any OpenAI-compatible endpoint, including Databricks Foundation Model APIs |

## Data

`data/generate_data.py` builds a **synthetic**, deterministic programme with two revisions (R01 September, R02 November). R02 includes facade and MEP slippage, like a real monthly update. There are 291 activities per revision with logic links, WBS, float and status. Four short project documents (progress report, contract notes, facade method statement, commissioning plan) are used for retrieval. All data is invented, and the contract notes are an internal-style summary, not contract text.

## Evaluation

`eval/golden.jsonl` holds **29 questions**: 20 SQL, 7 document and 2 mixed. Each SQL question has a gold query and each document question has gold chunk IDs.

| Metric | Definition |
|---|---|
| route_accuracy | router chose the right path (BOTH is accepted for a single-source question, since it still covers it) |
| sql_valid_rate | generated SQL passed guardrails and executed |
| **execution_accuracy** | on the 22 questions with a gold query (20 SQL + 2 mixed): generated SQL returns the same result as the gold SQL (order-insensitive, extra columns allowed, numbers within ±0.05 because gold values are rounded) |
| retrieval_recall@3 | share of gold chunks retrieved (retrieval only runs when the router picks DOCS or BOTH) |
| citation_precision | share of citations in the answer that exist in the evidence (activity IDs in the SQL result, retrieved chunk labels) |
| latency p50/p95 | end-to-end per question, **excluding** time spent waiting on rate limits (HTTP 429); wall-clock p50 and retry counts are reported separately |
| avg tokens, est. cost | tokens per question; cost = MLflow trace cost estimate summed over the run |

```bash
python eval/run_eval.py --llm oracle     # harness self-check with a stub model (validates the plumbing, NOT a model score)
python eval/run_eval.py                  # real model from env vars
python eval/run_eval.py --mlflow         # also log metrics + per-question table to MLflow
```

### Results

Run on **2026-12-06** on **Databricks Free Edition** (serverless job running `notebooks/01_run_on_databricks.py` from a Git folder), Foundation Model API pay-per-token endpoints, temperature 0, prompt v1, all 29 questions. Metrics and per-question tables are logged to the MLflow experiment `schedule-copilot-eval`.

| Model / endpoint | Exec. accuracy | SQL valid | Route acc. | Recall@3 | Citation precision | p50 latency | Avg tokens | Est. cost / question |
|---|---|---|---|---|---|---|---|---|
| Llama 3.3 70B (`databricks-meta-llama-3-3-70b-instruct`) | **77.3%** (17/22) | 100% | 100% | 1.00 | 96.9% | 2.27 s | 1,093 | $0.00071 |
| Gemma 3 12B (`databricks-gemma-3-12b`) | 68.2% (15/22) | 100% | 100% | 1.00 | 95.5% | 2.12 s | 979 | $0.00020 |

- Latency excludes rate-limit back-off. Free Edition throttles requests per minute: each run hit 34–35 HTTP 429 retries (76–78 s of waiting in total), so the wall-clock p50 was 4.70 s (Llama) and 4.86 s (Gemma).
- Cost is MLflow's per-trace estimate summed over each run (29 questions): $0.021 for Llama, $0.006 for Gemma.
- One run per model at temperature 0, so there is no variance estimate. With 22 SQL-graded questions, one question is 4.5 points: the accuracy gap between the two models is 2 questions.

![MLflow run comparison: Gemma 3 12B vs Llama 3.3 70B](docs/mlflow.png)

*MLflow experiment `schedule-copilot-eval`, comparison of the two v1 runs.*

**Findings.** Llama 3.3 70B answers two more SQL questions correctly than Gemma 3 12B (77% vs 68% execution accuracy) at about 3.6× the estimated cost per question, with similar model latency (~2.2 s p50). On a 22-question SQL set that gap is small, so a larger golden set is needed before choosing a model on accuracy alone. The most common failure for both models is date logic on ISO-string dates: subtracting or adding days to text dates and reversed slip comparisons (q04, q09, q10, b02). The next most common is filtering on the wrong field or an exact name (q15, q19), and q17 is ambiguous (21 activities tie for the longest duration, gold lists all of them). Next steps: SQLite date-function guidance and few-shot examples written independently of the golden set, a hold-out question set to measure them, repeated runs for variance, and an LLM-as-judge faithfulness check.

### Iterations

All on Llama 3.3 70B, Databricks Free Edition, same 29 questions. No golden question, paraphrase or gold SQL was put into any prompt, and the SQL prompt was not changed.

| Version | Change | Exec. accuracy | Route acc. | Recall@3 | Citation precision | p50 latency | Avg tokens |
|---|---|---|---|---|---|---|---|
| v0 | initial prompts | 77.3% (17/22)* | 89.7% | 0.667 | 27.0% | 2.59 s | 961 |
| v1 | router and answer prompts rewritten | 77.3% (17/22) | 100% | 1.00 | 96.9% | 2.27 s | 1,093 |

\* The v0 run logged 72.7% (16/22). It was re-scored offline to 77.3% after the numeric-tolerance harness fix below, by re-executing its generated SQL on the same database (no new model calls); only q20 changed.

- **v0 → v1, answer prompt.** v0 showed citation examples (`[A0123]`, `[file.md#n]`) and Llama copied them literally, even "citing" the SQL query. The citation check flagged them correctly. v1 describes the citation format without copyable placeholders and says to cite only IDs and labels that literally appear in the evidence.
- **v0 → v1, router prompt.** v0 sent "why / how / what does X mean" document questions to SQL, which also skipped retrieval (hence recall 0.667). v1 describes what the programme data contains (structured fields only, no causes or rules) and what the four documents cover.
- **Harness fixes** (bugs in the evaluation code, found while reviewing failures; none of them changes a gold answer):
  1. Rate-limit-aware latency: client-side retries were hiding ~60 s HTTP 429 back-offs inside the latency metric. The agent now retries 429s itself and excludes the waiting time.
  2. SQL extraction: replies fenced as ```` ```sqlite ```` left a stray `ite` before the query, turning correct SQL into errors.
  3. Numeric tolerance: an unrounded but correct percentage (60.82 vs gold `ROUND(..., 1)` = 60.8) was scored wrong.

## Quick start (local)

```bash
pip install -r requirements.txt && pip install -e .
python data/generate_data.py
pytest -q                                  # 17 tests: guardrails, SQL extraction, retrieval, metric, self-correction, rate-limit retry, citation check, harness

export LLM_BASE_URL="https://<workspace>.cloud.databricks.com/serving-endpoints"   # or any OpenAI-compatible URL
export LLM_API_KEY="<token>"
export LLM_MODEL="databricks-meta-llama-3-3-70b-instruct"
python -m schedule_copilot.cli "Which activities slipped by more than 10 days between R01 and R02?"
python eval/run_eval.py
```

## Run on Databricks (Free Edition)

1. Workspace → **Create → Git folder** → paste this repo URL.
2. Open `notebooks/01_run_on_databricks.py` and **Run all**. It:
   - generates the data and registers it as Delta tables (`workspace.default.schedule_*`);
   - runs the agent on a **Foundation Model API** endpoint (OpenAI-compatible `/serving-endpoints` API, same client as local runs), with **MLflow tracing**;
   - runs the evaluation and logs metrics plus a per-question table to **MLflow**;
   - lets you change the `endpoint` widget (or job parameter) and compare models (accuracy vs latency vs cost) in the `schedule-copilot-eval` experiment;
   - returns the metrics as JSON via `dbutils.notebook.exit`, so it can run as a job (`databricks jobs submit` with `base_parameters: {"endpoint": "..."}`).

## Next steps

- Execute against the Delta tables with Spark SQL (dialect-aware guardrails are already in `sqlglot`).
- Replace TF-IDF with Mosaic AI Vector Search, then add a reranker.
- Add LLM-as-judge for answer faithfulness (MLflow GenAI evaluation).
- Serve as an agent endpoint (Mosaic AI Agent Framework) with a feedback app for planners.

## Project layout

```
data/        synthetic programme generator, CSV/SQLite, project documents
src/schedule_copilot/   agent.py (pipeline), guardrails.py, retriever.py, db.py, llm.py, cli.py
eval/        golden.jsonl, run_eval.py
notebooks/   01_run_on_databricks.py (Databricks source notebook)
tests/       unit tests + deterministic stub model for offline testing
```

---
Built by Riccardo Prenza · [github.com/rprenza](https://github.com/rprenza)
