
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from app.services.llm_client import LLMResult
from app.services.retry import (
    generate_with_retry,
    get_retry_after_seconds,
)

def make_settings(max_retries=3):
    return SimpleNamespace(
        max_retries=max_retries,
        base_retry_delay_seconds=0.5,
        max_retry_delay_seconds=8.0,
    )


def make_status_error(status_code):
    request = httpx.Request(
        "POST",
        "https://provider.example.com/chat/completions",
    )
    response = httpx.Response(
        status_code,
        request=request,
    )

    return httpx.HTTPStatusError(
        f"HTTP {status_code}",
        request=request,
        response=response,
    )


@pytest.fixture
def disable_retry_delays(monkeypatch):
    # Avoid waiting during tests.
    sleep_mock = AsyncMock()
    monkeypatch.setattr(
        "app.services.retry.asyncio.sleep",
        sleep_mock,
    )

    # Remove random jitter to make tests deterministic.
    monkeypatch.setattr(
        "app.services.retry.random.uniform",
        lambda a, b: 0,
    )

    return sleep_mock


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [429, 503])
async def test_retryable_status_codes(
    status_code,
    disable_retry_delays,
):
    expected_result = LLMResult(
        response="Success",
        model="test-model",
        input_tokens=10,
        output_tokens=5,
    )

    llm_client = SimpleNamespace(
        generate=AsyncMock(
            side_effect=[
                make_status_error(status_code),
                expected_result,
            ]
        )
    )

    result = await generate_with_retry(
        llm_client=llm_client,
        prompt="Test prompt",
        settings=make_settings(),
    )

    assert result == expected_result
    assert llm_client.generate.await_count == 2
    assert disable_retry_delays.await_count == 1


@pytest.mark.asyncio
async def test_non_retryable_400_error(
    disable_retry_delays,
):
    llm_client = SimpleNamespace(
        generate=AsyncMock(
            side_effect=make_status_error(400)
        )
    )

    with pytest.raises(httpx.HTTPStatusError):
        await generate_with_retry(
            llm_client=llm_client,
            prompt="Test prompt",
            settings=make_settings(),
        )

    assert llm_client.generate.await_count == 1
    assert disable_retry_delays.await_count == 0


@pytest.mark.asyncio
async def test_retry_exhaustion(
    disable_retry_delays,
):
    llm_client = SimpleNamespace(
        generate=AsyncMock(
            side_effect=make_status_error(503)
        )
    )

    with pytest.raises(httpx.HTTPStatusError):
        await generate_with_retry(
            llm_client=llm_client,
            prompt="Test prompt",
            settings=make_settings(max_retries=3),
        )

    # 1 initial attempt + 3 retries = 4 attempts.
    assert llm_client.generate.await_count == 4

    # Wait only between attempts, not after the final failure.
    assert disable_retry_delays.await_count == 3


@pytest.mark.asyncio
async def test_timeout_then_success(
    disable_retry_delays,
):
    expected_result = LLMResult(
        response="Recovered after timeout",
        model="test-model",
        input_tokens=12,
        output_tokens=6,
    )

    llm_client = SimpleNamespace(
        generate=AsyncMock(
            side_effect=[
                httpx.ReadTimeout("Provider timed out"),
                expected_result,
            ]
        )
    )

    result = await generate_with_retry(
        llm_client=llm_client,
        prompt="Test prompt",
        settings=make_settings(),
    )

    assert result == expected_result
    assert llm_client.generate.await_count == 2
    assert disable_retry_delays.await_count == 1


@pytest.mark.asyncio
async def test_remote_protocol_error_then_success(
    disable_retry_delays,
):
    expected_result = LLMResult(
        response="Recovered after protocol error",
        model="test-model",
        input_tokens=12,
        output_tokens=6,
    )

    llm_client = SimpleNamespace(
        generate=AsyncMock(
            side_effect=[
                httpx.RemoteProtocolError(
                    "Server disconnected unexpectedly"
                ),
                expected_result,
            ]
        )
    )

    result = await generate_with_retry(
        llm_client=llm_client,
        prompt="Test prompt",
        settings=make_settings(),
    )

    assert result == expected_result
    assert llm_client.generate.await_count == 2
    assert disable_retry_delays.await_count == 1


def test_retry_after_seconds_header():
    request = httpx.Request(
        "POST",
        "https://provider.example.com/chat/completions",
    )

    response = httpx.Response(
        429,
        headers={"Retry-After": "3"},
        request=request,
    )

    delay = get_retry_after_seconds(
        response=response,
        max_delay=8.0,
    )

    assert delay == 3.0


def test_retry_after_http_date_header():
    retry_date = datetime.now(timezone.utc) + timedelta(seconds=10)

    retry_after = format_datetime(
        retry_date,
        usegmt=True,
    )

    request = httpx.Request(
        "POST",
        "https://provider.example.com/chat/completions",
    )

    response = httpx.Response(
        429,
        headers={"Retry-After": retry_after},
        request=request,
    )

    delay = get_retry_after_seconds(
        response=response,
        max_delay=20.0,
    )

    assert delay is not None
    assert 8.0 <= delay <= 10.0


def test_invalid_retry_after_header():
    request = httpx.Request(
        "POST",
        "https://provider.example.com/chat/completions",
    )

    response = httpx.Response(
        429,
        headers={"Retry-After": "invalid-value"},
        request=request,
    )

    delay = get_retry_after_seconds(
        response=response,
        max_delay=8.0,
    )

    assert delay is None


@pytest.mark.asyncio
async def test_retry_loop_respects_retry_after(
    disable_retry_delays,
):
    expected_result = LLMResult(
        response="Success",
        model="test-model",
        input_tokens=10,
        output_tokens=5,
    )

    request = httpx.Request(
        "POST",
        "https://provider.example.com/chat/completions",
    )

    response = httpx.Response(
        429,
        headers={"Retry-After": "3"},
        request=request,
    )

    provider_error = httpx.HTTPStatusError(
        "Rate limited",
        request=request,
        response=response,
    )

    llm_client = SimpleNamespace(
        generate=AsyncMock(
            side_effect=[
                provider_error,
                expected_result,
            ]
        )
    )

    result = await generate_with_retry(
        llm_client=llm_client,
        prompt="Test prompt",
        settings=make_settings(),
    )

    assert result == expected_result
    assert llm_client.generate.await_count == 2

    # The retry loop must use Retry-After, not random jitter.
    disable_retry_delays.assert_awaited_once_with(3.0)

