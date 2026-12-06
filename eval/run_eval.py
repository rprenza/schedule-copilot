"""Evaluate Schedule Copilot against the golden set.

Metrics
  route_accuracy        router picked the expected path (SQL / DOCS / BOTH)
  sql_valid_rate        generated SQL passed guardrails and executed
  execution_accuracy    result of generated SQL matches the gold SQL result
                        (order-insensitive; every gold column must appear among predicted columns)
  retrieval_recall@3    share of gold document chunks retrieved
  citation_precision    share of citations in the answer that exist in the evidence
  latency p50 / p95     end-to-end per question, EXCLUDING time waiting on rate limits (HTTP 429)
  wall_latency_p50      wall clock, including rate-limit waits; rate_limit_retries, throttle_wait_total_s
  avg tokens per question

Usage
  python eval/run_eval.py                    # uses the real LLM from env vars (see llm.py)
  python eval/run_eval.py --llm oracle       # harness self-check with a stub model (NOT a model score)
  python eval/run_eval.py --mlflow           # also log params/metrics/table to MLflow
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from schedule_copilot.agent import ScheduleCopilot  # noqa: E402
from schedule_copilot.db import Database  # noqa: E402


def load_golden(path: Path = ROOT / "eval" / "golden.jsonl") -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _norm(v):
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, str):
        return v.strip().lower()
    return v


NUM_TOL = 0.05  # gold numbers are rounded to at most 1 decimal; an unrounded but correct value must still match


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _sort_key(v):
    return (0, float(v), "") if _is_num(v) else (1, 0.0, str(v))


def _col_equal(g: list, p: list) -> bool:
    if len(g) != len(p):
        return False
    for a, b in zip(sorted(g, key=_sort_key), sorted(p, key=_sort_key)):
        if _is_num(a) and _is_num(b):
            if abs(a - b) > NUM_TOL + 1e-9:
                return False
        elif a != b:
            return False
    return True


def results_match(gold_cols: list[list], pred_cols: list[list]) -> bool:
    """Each gold column (as a multiset) must equal some predicted column (numbers within NUM_TOL)."""
    preds = [list(map(_norm, c)) for c in pred_cols]
    return all(any(_col_equal(list(map(_norm, g)), p) for p in preds) for g in gold_cols)


def columns(rows: list[tuple]) -> list[list]:
    return [list(c) for c in zip(*rows)] if rows else []


def evaluate(agent: ScheduleCopilot, golden: list[dict], db: Database) -> tuple[dict, list[dict]]:
    per = []
    for g in golden:
        t0 = time.perf_counter()
        try:
            r = agent.ask(g["question"])
            err = None
        except Exception as e:  # noqa: BLE001
            r, err = None, f"{type(e).__name__}: {e}"
        row = {"id": g["id"], "type": g["type"], "question": g["question"], "error": err,
               "latency_s": round(time.perf_counter() - t0, 3)}
        if r is not None:
            row.update(latency_s=r.latency_s, wall_latency_s=r.wall_latency_s, throttle_wait_s=r.throttle_wait_s,
                       rate_limit_retries=r.rate_limit_retries)
            row.update(route=r.route, sql=r.sql, sql_error=r.sql_error, docs=r.doc_ids, answer=r.answer,
                       citations=r.citations, unsupported=r.unsupported_citations, tokens=r.tokens,
                       sql_attempts=r.sql_attempts)
            row["route_ok"] = r.route == g["type"] or (g["type"] != "BOTH" and r.route == "BOTH")
            if "gold_sql" in g:
                row["sql_valid"] = r.rows is not None
                gold = db.run(g["gold_sql"]).rows
                row["exec_match"] = bool(r.rows is not None and results_match(columns(gold), columns(r.rows.rows)))
            if "gold_docs" in g:
                row["recall"] = len(set(g["gold_docs"]) & set(r.doc_ids)) / len(g["gold_docs"])
            if r.citations:
                row["cite_precision"] = 1 - len(r.unsupported_citations) / len(r.citations)
        per.append(row)

    def mean(key):
        vals = [p[key] for p in per if key in p]
        return round(sum(vals) / len(vals), 3) if vals else None

    lat = sorted(p["latency_s"] for p in per)
    wall = sorted(p.get("wall_latency_s", p["latency_s"]) for p in per)
    summary = {
        "n": len(per),
        "errors": sum(1 for p in per if p["error"]),
        "route_accuracy": mean("route_ok"),
        "sql_valid_rate": mean("sql_valid"),
        "execution_accuracy": mean("exec_match"),
        "retrieval_recall@3": mean("recall"),
        "citation_precision": mean("cite_precision"),
        "latency_p50_s": round(statistics.median(lat), 3),
        "latency_p95_s": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 3),
        "wall_latency_p50_s": round(statistics.median(wall), 3),
        "rate_limit_retries": sum(p.get("rate_limit_retries", 0) for p in per),
        "throttle_wait_total_s": round(sum(p.get("throttle_wait_s", 0) for p in per), 1),
        "avg_tokens": mean("tokens"),
    }
    return summary, per


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["real", "oracle"], default="real")
    ap.add_argument("--model", default=None)
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args()

    golden, db = load_golden(), Database()
    if args.llm == "oracle":
        from tests.oracle_llm import OracleLLM
        llm = OracleLLM(golden=golden)
    else:
        from schedule_copilot.llm import get_llm
        llm = get_llm(args.model)
    agent = ScheduleCopilot(llm, db=db)
    summary, per = evaluate(agent, golden, db)

    label = "HARNESS SELF-CHECK (oracle stub, not a model score)" if args.llm == "oracle" else (args.model or "env model")
    out_dir = ROOT / "eval" / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out_dir / f"{stamp}-{args.llm}.json").write_text(json.dumps({"label": label, "summary": summary, "per_question": per}, indent=2, default=str), encoding="utf-8")
    print(label)
    print(json.dumps(summary, indent=2))
    failed = [p["id"] for p in per if p.get("exec_match") is False or p.get("error")]
    if failed:
        print("Failed SQL questions:", failed)

    if args.mlflow:
        import mlflow
        with mlflow.start_run(run_name=f"eval-{args.llm}-{stamp}"):
            mlflow.log_params({"llm": label, "n_questions": summary["n"]})
            mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in summary.items() if isinstance(v, (int, float))})
            mlflow.log_table({k: [str(p.get(k)) for p in per] for k in ["id", "question", "route", "sql", "exec_match", "recall", "answer"]},
                             artifact_file="per_question.json")


if __name__ == "__main__":
    main()
