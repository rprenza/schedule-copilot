"""LLM factory.

Any OpenAI-compatible chat endpoint works, including Databricks Foundation Model
APIs (base URL https://<workspace-host>/serving-endpoints, token = Databricks PAT).

Environment variables:
  LLM_BASE_URL   e.g. https://<workspace>.cloud.databricks.com/serving-endpoints
  LLM_API_KEY    API key / Databricks token
  LLM_MODEL      e.g. databricks-meta-llama-3-3-70b-instruct
"""
from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel


def get_llm(model: str | None = None, temperature: float = 0.0) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model or os.environ.get("LLM_MODEL", "databricks-meta-llama-3-3-70b-instruct"),
        base_url=os.environ.get("LLM_BASE_URL"),
        api_key=os.environ.get("LLM_API_KEY"),
        temperature=temperature,
        timeout=60,
        max_retries=2,
    )
