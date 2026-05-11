"""Ensure keyword-extraction LLM calls pass a bounded max_tokens."""
import pytest
from unittest.mock import AsyncMock, MagicMock

from lightrag import QueryParam
from lightrag.constants import DEFAULT_KEYWORD_EXTRACTION_MAX_TOKENS


@pytest.mark.asyncio
async def test_extract_keywords_only_caps_max_tokens(monkeypatch):
    from lightrag import operate

    captured_kwargs: dict = {}

    async def fake_llm(prompt, **kwargs):
        captured_kwargs.update(kwargs)
        return '{"high_level_keywords": ["a"], "low_level_keywords": ["b"]}'

    # Bypass cache
    monkeypatch.setattr(operate, "handle_cache", AsyncMock(return_value=None))
    monkeypatch.setattr(operate, "save_to_cache", AsyncMock())

    param = QueryParam(mode="global")
    param.model_func = fake_llm

    global_config = {
        "llm_model_func": fake_llm,
        "tokenizer": MagicMock(encode=lambda s: list(s)),
        "addon_params": {},
        "enable_llm_cache": False,
    }

    hl, ll = await operate.extract_keywords_only(
        "hello world",
        param,
        global_config,
        hashing_kv=MagicMock(global_config=global_config),
    )

    assert hl == ["a"]
    assert ll == ["b"]
    assert captured_kwargs.get("max_tokens") == DEFAULT_KEYWORD_EXTRACTION_MAX_TOKENS
    assert captured_kwargs.get("keyword_extraction") is True
    assert captured_kwargs.get("temperature") == 0
