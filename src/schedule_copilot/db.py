"""Database access: schema description for the prompt and read-only execution."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "schedule.db"

SCHEMA_DOC = """
Tables (SQLite dialect; dates are ISO strings 'YYYY-MM-DD'):

activities(revision_id TEXT, activity_id TEXT, name TEXT, wbs_code TEXT, discipline TEXT,
           zone TEXT, level TEXT, planned_start TEXT, planned_finish TEXT, duration_days INT,
           total_float_days INT, percent_complete REAL, status TEXT, is_critical INT)
  - one row per activity per programme revision; key = (revision_id, activity_id)
  - status in ('Completed','In progress','Not started'); is_critical = 1 when total_float_days <= 0
  - zone in ('North','South','Core'); level in ('B1','L00','L01','L02','L03','L04','Roof')
relationships(pred_id TEXT, succ_id TEXT, link_type TEXT, lag_days INT, revision_id TEXT)
revisions(revision_id TEXT, data_date TEXT, description TEXT)   -- 'R01' (September), 'R02' (November, latest)
wbs(wbs_code TEXT, description TEXT)   -- e.g. '4' = Envelope, '8' = Testing and commissioning

Rules: unless the user names a revision, use the latest revision 'R02'.
Always select activity_id when returning activity rows, so answers can cite them.
""".strip()


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]

    def to_markdown(self, max_rows: int = 30) -> str:
        if not self.rows:
            return "(no rows)"
        head = "| " + " | ".join(self.columns) + " |\n|" + "---|" * len(self.columns)
        body = "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in self.rows[:max_rows])
        more = f"\n... {len(self.rows) - max_rows} more rows" if len(self.rows) > max_rows else ""
        return f"{head}\n{body}{more}"


class Database:
    def __init__(self, path: Path | str = DEFAULT_DB):
        # read-only connection: the guardrails also block writes, this is defence in depth
        self.con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)

    def run(self, sql: str) -> QueryResult:
        cur = self.con.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        return QueryResult(cols, cur.fetchall())
