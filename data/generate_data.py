"""Generate a synthetic construction programme (two revisions) as CSV + SQLite.

The data is fully synthetic and deterministic (fixed seed). It mimics what a
planner exports from Primavera P6 / Asta: activities, logic links, WBS and
programme revisions, with realistic slippage between revision R01 and R02.

Usage:  python data/generate_data.py
"""
from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
SEED = 42
DATA_DATE_R01 = date(2026, 9, 1)
DATA_DATE_R02 = date(2026, 11, 2)

WBS = [
    ("1", "Enabling works"),
    ("2", "Substructure"),
    ("3", "Frame"),
    ("4", "Envelope"),
    ("5", "MEP first fix"),
    ("6", "MEP second fix"),
    ("7", "Fit-out"),
    ("8", "Testing and commissioning"),
    ("9", "Handover"),
]
DISCIPLINE = {
    "1": "Civils", "2": "Civils", "3": "Structures", "4": "Facade",
    "5": "MEP", "6": "MEP", "7": "Architectural", "8": "MEP", "9": "Management",
}
TASKS = {
    "1": ["Site set-up", "Demolition", "Utility diversions"],
    "2": ["Piling", "Pile caps", "Basement slab", "Basement walls"],
    "3": ["Columns", "Slab pour", "Core walls"],
    "4": ["Curtain wall install", "Roof membrane", "Glazing"],
    "5": ["Ductwork first fix", "Containment", "Pipework first fix"],
    "6": ["Ductwork second fix", "Final connections", "Lighting install"],
    "7": ["Partitions", "Ceilings", "Floor finishes", "Joinery"],
    "8": ["Pressure testing", "Electrical testing", "Cx witness tests"],
    "9": ["Snagging", "O&M manuals", "Practical completion"],
}
ZONES = ["North", "South", "Core"]
LEVELS = ["B1", "L00", "L01", "L02", "L03", "L04", "Roof"]


def _status(start: date, finish: date, data_date: date) -> tuple[str, float]:
    if finish <= data_date:
        return "Completed", 100.0
    if start <= data_date:
        span = max((finish - start).days, 1)
        return "In progress", round(100 * (data_date - start).days / span, 0)
    return "Not started", 0.0


def build() -> dict[str, pd.DataFrame]:
    rng = random.Random(SEED)
    rows, links = [], []
    cursor = date(2026, 1, 12)
    n = 0
    prev_id = None
    for wbs_code, _ in WBS:
        for task in TASKS[wbs_code]:
            levels = ["B1"] if wbs_code in {"1", "2"} else (["Roof"] if task == "Roof membrane" else LEVELS[1:6])
            if wbs_code == "9":
                levels = ["L00"]
            for lvl in levels:
                for zone in (ZONES if wbs_code not in {"1", "9"} else ["Core"]):
                    n += 1
                    aid = f"A{n:04d}"
                    dur = rng.randint(3, 15)
                    start = cursor + timedelta(days=rng.randint(0, 2))
                    finish = start + timedelta(days=dur)
                    rows.append(dict(activity_id=aid, name=f"{task} - {lvl} {zone}", wbs_code=wbs_code,
                                     discipline=DISCIPLINE[wbs_code], zone=zone, level=lvl,
                                     base_start=start, base_finish=finish, duration_days=dur))
                    if prev_id:
                        links.append(dict(pred_id=prev_id, succ_id=aid, link_type="FS", lag_days=0))
                    prev_id = aid
                    cursor = start + timedelta(days=max(1, dur // 5))
    base = pd.DataFrame(rows)

    def revision(rev: str, data_date: date, slip: bool) -> pd.DataFrame:
        r = random.Random(SEED + (2 if slip else 1))
        out = []
        for _, a in base.iterrows():
            start, finish = a.base_start, a.base_finish
            if slip and a.wbs_code in {"4", "5", "6", "7", "8", "9"}:
                delay = r.choice([0, 0, 3, 5, 7, 10, 14]) + (7 if a.wbs_code in {"4", "8"} else 0)
                start, finish = start + timedelta(days=delay), finish + timedelta(days=delay)
            status, pct = _status(start, finish, data_date)
            tf = r.choice([0, 0, 0, 2, 5, 10, 15, 20]) if not slip else r.choice([-5, 0, 0, 0, 2, 5, 10])
            out.append(dict(revision_id=rev, activity_id=a.activity_id, name=a["name"], wbs_code=a.wbs_code,
                            discipline=a.discipline, zone=a.zone, level=a.level,
                            planned_start=start.isoformat(), planned_finish=finish.isoformat(),
                            duration_days=int(a.duration_days), total_float_days=int(tf),
                            percent_complete=pct, status=status, is_critical=int(tf <= 0)))
        return pd.DataFrame(out)

    acts = pd.concat([revision("R01", DATA_DATE_R01, False), revision("R02", DATA_DATE_R02, True)], ignore_index=True)
    rel = pd.DataFrame(links)
    rel = pd.concat([rel.assign(revision_id="R01"), rel.assign(revision_id="R02")], ignore_index=True)
    revs = pd.DataFrame([
        dict(revision_id="R01", data_date=DATA_DATE_R01.isoformat(), description="Contract programme update, September"),
        dict(revision_id="R02", data_date=DATA_DATE_R02.isoformat(), description="Programme update, November (facade and MEP delays)"),
    ])
    wbs = pd.DataFrame(WBS, columns=["wbs_code", "description"])
    return {"activities": acts, "relationships": rel, "revisions": revs, "wbs": wbs}


def main() -> None:
    tables = build()
    db_path = HERE / "schedule.db"
    if db_path.exists():
        db_path.unlink()
    with sqlite3.connect(db_path) as con:
        for name, df in tables.items():
            df.to_csv(HERE / f"{name}.csv", index=False)
            df.to_sql(name, con, index=False)
    print({k: len(v) for k, v in tables.items()}, "->", db_path)


if __name__ == "__main__":
    main()
