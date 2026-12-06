# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Schedule Copilot on Databricks
# MAGIC Grounded Q&A over a construction programme: Text2SQL + document retrieval, with guardrails,
# MAGIC citation checking, MLflow tracing and an evaluation run logged to MLflow.
# MAGIC
# MAGIC **Works on Databricks Free Edition.** Import this repo as a Git folder (Workspace > Create > Git folder),
# MAGIC open this notebook from inside the repo and run all cells.

# COMMAND ----------

# MAGIC %pip install -q --retries 5 --timeout 60 langchain-core langchain-openai sqlglot scikit-learn mlflow
# MAGIC %restart_python

# COMMAND ----------

# Parameters (also settable as job base_parameters)
dbutils.widgets.text("endpoint", "databricks-meta-llama-3-3-70b-instruct")
ENDPOINT = dbutils.widgets.get("endpoint")

import os, sys
# Locate the repo root from this notebook's own path (works from a Git folder, interactively or as a job).
_ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
_nb_path = _ctx.notebookPath().get()                     # e.g. /Users/<me>/schedule-copilot/notebooks/01_run_on_databricks
if not _nb_path.startswith("/Workspace"):
    _nb_path = "/Workspace" + _nb_path
REPO = os.path.dirname(os.path.dirname(_nb_path))         # notebook lives in <repo>/notebooks
if not os.path.exists(os.path.join(REPO, "src")):          # fallback: cwd is <repo>/notebooks
    REPO = os.path.dirname(os.getcwd())
sys.path[:0] = [os.path.join(REPO, "src"), REPO]
os.chdir(REPO)

import mlflow
USER = _ctx.userName().get()
mlflow.set_experiment(f"/Users/{USER}/schedule-copilot-eval")   # one experiment for all endpoints -> easy comparison
mlflow.langchain.autolog()                    # every LLM call in the pipeline becomes a trace

# COMMAND ----------

# MAGIC %md ## 1. Data: register the synthetic programme as Delta tables
# MAGIC The CSVs and SQLite DB are committed (deterministic, `data/generate_data.py`). SQLite is copied to local
# MAGIC disk because SQLite does not work reliably on the workspace file system.

# COMMAND ----------

import shutil, tempfile
import pandas as pd

if not os.path.exists(os.path.join(REPO, "data", "schedule.db")):
    import subprocess
    subprocess.run([sys.executable, "data/generate_data.py"], check=True)
LOCAL_DB = os.path.join(tempfile.gettempdir(), "schedule.db")
shutil.copy(os.path.join(REPO, "data", "schedule.db"), LOCAL_DB)

CATALOG_SCHEMA = "workspace.default"         # Free Edition default; change if needed
for t in ["activities", "relationships", "revisions", "wbs"]:
    pdf = pd.read_csv(os.path.join(REPO, "data", f"{t}.csv"), dtype={"wbs_code": str})
    spark.createDataFrame(pdf).write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{CATALOG_SCHEMA}.schedule_{t}")
display(spark.sql(f"SELECT revision_id, COUNT(*) n, SUM(is_critical) critical FROM {CATALOG_SCHEMA}.schedule_activities GROUP BY 1"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Model: Databricks Foundation Model API
# MAGIC The agent is model-agnostic. Here it uses a pay-per-token serving endpoint (set with the `endpoint` widget),
# MAGIC called through the workspace's OpenAI-compatible `/serving-endpoints` API with the notebook's own credentials.
# MAGIC The same client is used for local runs, so results are comparable. Rate-limited calls (HTTP 429, common on
# MAGIC Free Edition) are retried by the agent and their waiting time is excluded from the latency metric.

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from schedule_copilot.llm import get_llm
HOST = WorkspaceClient().config.host.rstrip("/")
llm = get_llm(ENDPOINT, base_url=f"{HOST}/serving-endpoints", api_key=_ctx.apiToken().get())

from schedule_copilot.agent import ScheduleCopilot
from schedule_copilot.db import Database
db = Database(LOCAL_DB)        # the eval uses the SQLite copy so that results are identical to local runs
agent = ScheduleCopilot(llm, db=db)

r = agent.ask("Which envelope activities are critical in R02 and what is causing the facade delay?")
print(r.route, "|", r.sql, "|", r.doc_ids)
print(r.answer)
print("Unsupported citations:", r.unsupported_citations)

# COMMAND ----------

# MAGIC %md ## 3. Evaluation logged to MLflow

# COMMAND ----------

from eval.run_eval import evaluate, load_golden

golden = load_golden()
with mlflow.start_run(run_name=f"eval-{ENDPOINT}"):
    summary, per = evaluate(agent, golden, db)
    mlflow.log_params({"endpoint": ENDPOINT, "n_questions": summary["n"]})
    mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in summary.items() if isinstance(v, (int, float))})
    mlflow.log_table({k: [str(p.get(k)) for p in per] for k in ["id", "question", "route", "sql", "exec_match", "recall", "answer"]},
                     artifact_file="per_question.json")
summary

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Compare models
# MAGIC Re-run with another `endpoint` (e.g. a smaller, cheaper model) and compare runs in the
# MAGIC `schedule-copilot-eval` MLflow experiment: execution accuracy vs latency vs tokens is the trade-off a customer cares about.

# COMMAND ----------

# Return the metrics (and per-question results) to the caller, e.g. `databricks jobs get-run-output`.
import json
dbutils.notebook.exit(json.dumps({"endpoint": ENDPOINT, "summary": summary, "per_question": per}, default=str))
