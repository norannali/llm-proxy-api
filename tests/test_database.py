
import pytest

from app.database.db import init_db
from app.database.repository import (
    log_request,
    get_daily_stats,
)


@pytest.mark.asyncio
async def test_log_request_and_daily_stats(tmp_path):

    database_path = str(tmp_path / "test.db")

    await init_db(database_path)

    await log_request(
        database_path=database_path,
        prompt="Explain RAG",
        response="RAG combines retrieval and generation.",
        model="test-model",
        input_tokens=10,
        output_tokens=20,
        latency_ms=850.5,
        status="success",
    )

    await log_request(
        database_path=database_path,
        prompt="Explain embeddings",
        response=None,
        model="test-model",
        input_tokens=None,
        output_tokens=None,
        latency_ms=1200.0,
        status="failed",
        error="Provider timeout",
    )

    stats = await get_daily_stats(database_path)

    assert len(stats) == 1
    assert stats[0]["total_requests"] == 2
    assert stats[0]["average_latency_ms"] == 1025.25


@pytest.mark.asyncio
async def test_failed_request_can_be_logged(tmp_path):

    database_path = str(tmp_path / "failed.db")

    await init_db(database_path)

    await log_request(
        database_path=database_path,
        prompt="Test prompt",
        response=None,
        model="test-model",
        input_tokens=None,
        output_tokens=None,
        latency_ms=500.0,
        status="failed",
        error="Provider unavailable",
    )

    stats = await get_daily_stats(database_path)

    assert stats[0]["total_requests"] == 1
