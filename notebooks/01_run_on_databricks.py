# Databricks notebook source
# MAGIC %md
# MAGIC # Schedule Copilot on Databricks
# MAGIC Grounded Q&A over a construction programme: Text2SQL + document retrieval, with guardrails,
# MAGIC citation checking, MLflow tracing and an evaluation run logged to MLflow.
# MAGIC
# MAGIC **Works on Databricks Free Edition.** Import this repo as a Git folder (Workspace > Create > Git folder),
# MAGIC open this notebook from inside the repo and run all cells.

# COMMAND ----------

# MAGIC %pip install -q langchain-core langchain-openai databricks-langchain sqlglot scikit-learn mlflow
# MAGIC %restart_python

# COMMAND ----------

import os, sys
REPO = os.path.dirname(os.getcwd())          # notebook lives in <repo>/notebooks
sys.path[:0] = [os.path.join(REPO, "src"), REPO]
os.chdir(REPO)

import mlflow
mlflow.langchain.autolog()                    # every LLM call in the pipeline becomes a trace

# COMMAND ----------

# MAGIC %md ## 1. Data: build the synthetic programme and register it as Delta tables

# COMMAND ----------

import subprocess
subprocess.run([sys.executable, "data/generate_data.py"], check=True)

CATALOG_SCHEMA = "workspace.default"         # Free Edition default; change if needed
for t in ["activities", "relationships", "revisions", "wbs"]:
    (spark.read.option("header", True).option("inferSchema", True).csv(f"file:{REPO}/data/{t}.csv")
        .write.mode("overwrite").saveAsTable(f"{CATALOG_SCHEMA}.schedule_{t}"))
display(spark.sql(f"SELECT revision_id, COUNT(*) n, SUM(is_critical) critical FROM {CATALOG_SCHEMA}.schedule_activities GROUP BY 1"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Model: Databricks Foundation Model API
# MAGIC The agent is model-agnostic. Here it uses a pay-per-token serving endpoint available in the workspace.

# COMMAND ----------

from databricks_langchain import ChatDatabricks
ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"   # pick any chat endpoint listed under Serving
llm = ChatDatabricks(endpoint=ENDPOINT, temperature=0)

from schedule_copilot.agent import ScheduleCopilot
agent = ScheduleCopilot(llm)   # the eval uses the SQLite copy so that results are identical to local runs

r = agent.ask("Which envelope activities are critical in R02 and what is causing the facade delay?")
print(r.route, "|", r.sql, "|", r.doc_ids)
print(r.answer)
print("Unsupported citations:", r.unsupported_citations)

# COMMAND ----------

# MAGIC %md ## 3. Evaluation logged to MLflow

# COMMAND ----------

from eval.run_eval import evaluate, load_golden
from schedule_copilot.db import Database

golden = load_golden()
with mlflow.start_run(run_name=f"eval-{ENDPOINT}"):
    summary, per = evaluate(agent, golden, Database())
    mlflow.log_params({"endpoint": ENDPOINT, "n_questions": summary["n"]})
    mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in summary.items() if isinstance(v, (int, float))})
    mlflow.log_table({k: [str(p.get(k)) for p in per] for k in ["id", "question", "route", "sql", "exec_match", "recall", "answer"]},
                     artifact_file="per_question.json")
summary

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Compare models
# MAGIC Re-run section 3 with another `ENDPOINT` (e.g. a smaller, cheaper model) and compare runs in the
# MAGIC MLflow Experiment UI: execution accuracy vs latency vs tokens is the trade-off a customer cares about.
