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


@pytest.mark.asyncio
async def test_query_stream_emits_status_before_response():
    """First NDJSON line on the wire must be a status frame, not the final answer."""
    import json
    import sys

    # lightrag.api.utils_api parses argparse at import time; pytest's argv breaks it.
    # Pre-patch sys.argv to a minimal stub before importing the router.
    original_argv = sys.argv
    sys.argv = [sys.argv[0]]
    try:
        from fastapi.testclient import TestClient
        from lightrag.api.routers.query_routes import create_query_routes
    finally:
        sys.argv = original_argv

    # Minimal fake rag
    async def fake_aquery_llm(query, param=None, system_prompt=None, progress_callback=None):
        if progress_callback:
            await progress_callback("extracting_keywords")
            await progress_callback("retrieving")
            await progress_callback("generating")

        async def gen():
            yield "hello"
            yield " world"

        return {
            "status": "success",
            "data": {"references": [{"reference_id": "1", "file_path": "/a.pdf"}]},
            "llm_response": {
                "is_streaming": True,
                "response_iterator": gen(),
                "content": "",
            },
        }

    fake_rag = type("R", (), {"aquery_llm": staticmethod(fake_aquery_llm)})()
    router = create_query_routes(fake_rag, api_key=None)

    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(router)

    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/query/stream",
            json={"query": "what", "mode": "global", "stream": True, "enable_rerank": False},
        ) as r:
            lines = [ln for ln in r.iter_lines() if ln.strip()]

    parsed = [json.loads(ln) for ln in lines]
    # First frame must be a status frame (not response/references)
    assert "status" in parsed[0], f"expected status first, got {parsed[0]}"
    # All three phases must appear in order before the first response chunk
    status_frames = [p for p in parsed if "status" in p]
    assert [f["status"] for f in status_frames] == [
        "extracting_keywords",
        "retrieving",
        "generating",
    ]
    # Response chunks must arrive after
    response_frames = [p for p in parsed if "response" in p]
    assert response_frames[0]["response"] == "hello"
