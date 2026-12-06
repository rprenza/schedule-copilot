"""A deterministic stub chat model used ONLY to test the pipeline and eval harness offline.

It answers the router with the golden type, returns the golden SQL, and writes an
answer that cites the evidence. Scores obtained with it check the plumbing, not a model.
"""
from __future__ import annotations

import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class OracleLLM(BaseChatModel):
    golden: list[dict]

    @property
    def _llm_type(self) -> str:
        return "oracle-stub"

    def _lookup(self, text: str) -> dict:
        for g in self.golden:
            if g["question"] in text:
                return g
        return {}

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        system, user = messages[0].content, messages[-1].content
        g = self._lookup(user)
        if system.startswith("Classify"):
            out = g.get("type", "BOTH")
        elif system.startswith("You translate"):
            out = f"```sql\n{g.get('gold_sql', 'SELECT 1')}\n```"
        else:
            ids = sorted(set(re.findall(r"\| (A\d{4}) \|", user)))[:3]
            docs = re.findall(r"\[([\w\-]+\.md#\d+)\]", user)[:2]
            out = "Stub answer. " + " ".join(f"[{i}]" for i in ids + docs)
        msg = AIMessage(content=out, usage_metadata={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
        return ChatResult(generations=[ChatGeneration(message=msg)])
