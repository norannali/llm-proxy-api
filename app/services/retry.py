
import asyncio
import logging
import random
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

from app.config import Settings
from app.services.llm_client import LLMClient, LLMResult


logger = logging.getLogger(__name__)


RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

RETRYABLE_EXCEPTIONS = (
    httpx.TimeoutException,
    httpx.ConnectError,
    httpx.ReadError,
    httpx.WriteError,
    httpx.RemoteProtocolError,
)


def get_retry_after_seconds(
    response: httpx.Response,
    max_delay: float,
) -> float | None:
    """
    Extract the retry delay from the Retry-After header.

    Supports:
    - Delay in seconds.
    - HTTP-date format.

    Returns None if the header is missing or invalid.
    """

    retry_after = response.headers.get("Retry-After")

    if retry_after is None:
        return None

    try:
        # Format 1: Delay in seconds.
        delay = float(retry_after)

    except ValueError:
        try:
            # Format 2: HTTP date.
            retry_date = parsedate_to_datetime(retry_after)

            if retry_date.tzinfo is None:
                retry_date = retry_date.replace(
                    tzinfo=timezone.utc
                )

            delay = (
                retry_date - datetime.now(timezone.utc)
            ).total_seconds()

        except (TypeError, ValueError, OverflowError):
            return None

    if delay < 0:
        return 0.0

    return min(delay, max_delay)


async def generate_with_retry(
    llm_client: LLMClient,
    prompt: str,
    settings: Settings,
) -> LLMResult:

    total_attempts = settings.max_retries + 1

    for attempt in range(total_attempts):

        retry_after = None

        try:
            logger.info(
                "LLM request attempt %d/%d",
                attempt + 1,
                total_attempts,
            )

            return await llm_client.generate(prompt)

        except httpx.HTTPStatusError as exc:

            status_code = exc.response.status_code

            if status_code not in RETRYABLE_STATUS_CODES:
                logger.error(
                    "Non-retryable provider error: HTTP %d",
                    status_code,
                )
                raise

            error = exc

            retry_after = get_retry_after_seconds(
                response=exc.response,
                max_delay=settings.max_retry_delay_seconds,
            )

        except RETRYABLE_EXCEPTIONS as exc:
            error = exc

        if attempt == settings.max_retries:
            logger.error(
                "LLM request failed after %d attempts",
                total_attempts,
            )
            raise error

        if retry_after is not None:
            delay = retry_after

        else:
            exponential_delay = min(
                settings.max_retry_delay_seconds,
                settings.base_retry_delay_seconds * (2 ** attempt),
            )

            # Full Jitter: random delay between zero and the
            # calculated exponential backoff duration.
            delay = random.uniform(0, exponential_delay)

        logger.warning(
            "Transient provider error: %s. "
            "Retrying in %.2f seconds. Next attempt: %d/%d",
            type(error).__name__,
            delay,
            attempt + 2,
            total_attempts,
        )

        await asyncio.sleep(delay)

    raise RuntimeError("Unexpected retry loop termination")
