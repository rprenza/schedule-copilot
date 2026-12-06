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
| route_accuracy | router chose the right path |
| sql_valid_rate | generated SQL passed guardrails and executed |
| **execution_accuracy** | generated SQL returns the same result as the gold SQL (order-insensitive, extra columns allowed) |
| retrieval_recall@3 | share of gold chunks retrieved |
| citation_precision | share of citations that exist in the evidence |
| latency p50/p95, avg tokens | operational cost |

```bash
python eval/run_eval.py --llm oracle     # harness self-check with a stub model (validates the plumbing, NOT a model score)
python eval/run_eval.py                  # real model from env vars
python eval/run_eval.py --mlflow         # also log metrics + per-question table to MLflow
```

### Results

| Model / endpoint | Exec. accuracy | SQL valid | Route acc. | Recall@3 | Citation precision | p50 latency | Avg tokens |
|---|---|---|---|---|---|---|---|
| _fill in after your first run_ | | | | | | | |

The retrieval step is deterministic: recall@3 = 1.0 on the golden set with TF-IDF.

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
   - lets you change `ENDPOINT` and compare models (accuracy vs latency vs cost) in the Experiment UI.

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
