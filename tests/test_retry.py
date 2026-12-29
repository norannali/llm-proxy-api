
from unittest.mock import AsyncMock

import pytest
import httpx

from app.config import Settings
from app.services.llm_client import LLMResult
from app.services.retry import generate_with_retry


@pytest.mark.asyncio
async def test_retry_then_success():

    settings = Settings(
        openrouter_api_key="test-key",
        max_retries=3,
        base_retry_delay_seconds=0.5,
        max_retry_delay_seconds=8,
    )

    request = httpx.Request("POST", "https://example.com")
    response = httpx.Response(503, request=request)

    provider_error = httpx.HTTPStatusError(
        "Service unavailable",
        request=request,
        response=response,
    )

    fake_result = LLMResult(
        response="Success",
        model="test-model",
        input_tokens=10,
        output_tokens=5,
    )

    fake_client = AsyncMock()

    fake_client.generate.side_effect = [
        provider_error,
        provider_error,
        fake_result,
    ]

    result = await generate_with_retry(
        fake_client,
        "Hello",
        settings,
    )

    assert result.response == "Success"
    assert fake_client.generate.await_count == 3
