"""SQL guardrails: only a single read-only SELECT over allowed tables, with a row limit."""
from __future__ import annotations

import re

import sqlglot
from sqlglot import exp

ALLOWED_TABLES = {"activities", "relationships", "revisions", "wbs"}
MAX_ROWS = 200
# language tag right after an opening ``` fence: "sql", "sqlite", "SQL", ... (followed by newline or space)
_FENCE_LANG = re.compile(r"^[ \t]*(?:sqlite3?|sql|postgresql|postgres|mysql|ansi)?[ \t]*(?:\r?\n|(?=\s))", re.I)


class UnsafeSQL(ValueError):
    pass


def extract_sql(text: str) -> str:
    """Pull SQL out of an LLM reply (handles ```sql / ```sqlite / bare fences and leading prose)."""
    t = text.strip()
    if "```" in t:
        parts = t.split("```")
        t = next((p for p in parts[1::2]), t)
        # drop the fence's language tag (e.g. "sql", "sqlite", "SQL") on the opening line
        t = _FENCE_LANG.sub("", t, count=1)
    return t.strip().rstrip(";").strip()


def validate(sql: str, dialect: str = "sqlite") -> str:
    """Return a safe, limited SQL string or raise UnsafeSQL."""
    try:
        statements = sqlglot.parse(sql, read=dialect)
    except sqlglot.errors.ParseError as e:
        raise UnsafeSQL(f"Could not parse SQL: {e}") from e
    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise UnsafeSQL("Exactly one statement is allowed.")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.With)) and not tree.find(exp.Select):
        raise UnsafeSQL("Only SELECT queries are allowed.")
    forbidden = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command)
    if any(tree.find(f) for f in forbidden):
        raise UnsafeSQL("Write or DDL operations are not allowed.")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    tables = {t.name.lower() for t in tree.find_all(exp.Table)} - ctes
    unknown = tables - ALLOWED_TABLES
    if unknown:
        raise UnsafeSQL(f"Unknown or forbidden tables: {sorted(unknown)}")
    if isinstance(tree, exp.Select) and not tree.args.get("limit"):
        tree = tree.limit(MAX_ROWS)
    return tree.sql(dialect=dialect)
