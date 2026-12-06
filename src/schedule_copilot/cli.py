"""Ask a question from the command line.

  python -m schedule_copilot.cli "Which envelope activities are critical in R02 and why is the facade late?"
"""
from __future__ import annotations

import sys

from .agent import ScheduleCopilot
from .llm import get_llm


def main() -> None:
    q = " ".join(sys.argv[1:]) or "Which activities slipped by more than 10 days between R01 and R02?"
    r = ScheduleCopilot(get_llm()).ask(q)
    print(f"Route: {r.route}   SQL attempts: {r.sql_attempts}   Latency: {r.latency_s}s   Tokens: {r.tokens}")
    if r.sql:
        print(f"\nSQL:\n{r.sql}")
    if r.doc_ids:
        print(f"\nDocuments: {', '.join(r.doc_ids)}")
    print(f"\nAnswer:\n{r.answer}")
    if r.unsupported_citations:
        print(f"\nWARNING - citations not found in evidence: {r.unsupported_citations}")


if __name__ == "__main__":
    main()
