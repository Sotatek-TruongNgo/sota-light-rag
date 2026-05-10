"""Unit tests for progress_callback plumbing in aquery_llm / kg_query."""
from unittest.mock import AsyncMock, MagicMock

import pytest

from lightrag import QueryParam


@pytest.mark.asyncio
async def test_kg_query_emits_phase_callbacks(monkeypatch):
    """kg_query must call progress_callback with known phase names in order."""
    from lightrag import operate

    received: list[str] = []

    async def cb(phase: str) -> None:
        received.append(phase)

    # Short-circuit heavy work
    async def fake_get_keywords(*args, **kwargs):
        return (["foo"], ["bar"])

    async def fake_build_ctx(*args, **kwargs):
        ctx = MagicMock()
        ctx.context = "CTX"
        ctx.raw_data = {"metadata": {}}
        return ctx

    async def fake_llm(*args, **kwargs):
        return "answer"

    monkeypatch.setattr(operate, "get_keywords_from_query", fake_get_keywords)
    monkeypatch.setattr(operate, "_build_query_context", fake_build_ctx)
    monkeypatch.setattr(operate, "handle_cache", AsyncMock(return_value=None))
    monkeypatch.setattr(operate, "save_to_cache", AsyncMock())

    param = QueryParam(mode="global", stream=False)
    param.model_func = fake_llm

    global_config = {
        "llm_model_func": fake_llm,
        "tokenizer": MagicMock(encode=lambda s: list(s)),
        "addon_params": {},
        "enable_llm_cache": False,
    }

    await operate.kg_query(
        "q",
        knowledge_graph_inst=MagicMock(),
        entities_vdb=MagicMock(),
        relationships_vdb=MagicMock(),
        text_chunks_db=MagicMock(global_config=global_config),
        query_param=param,
        global_config=global_config,
        hashing_kv=MagicMock(global_config=global_config),
        progress_callback=cb,
    )

    assert received == ["extracting_keywords", "retrieving", "generating"]
