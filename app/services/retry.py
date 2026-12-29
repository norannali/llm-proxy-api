
import asyncio
import logging
import random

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
)


async def generate_with_retry(
    llm_client: LLMClient,
    prompt: str,
    settings: Settings,
) -> LLMResult:

    total_attempts = settings.max_retries + 1

    for attempt in range(total_attempts):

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

        except RETRYABLE_EXCEPTIONS as exc:
            error = exc

        if attempt == settings.max_retries:
            logger.error(
                "LLM request failed after %d attempts",
                total_attempts,
            )
            raise error

        exponential_delay = min(
            settings.max_retry_delay_seconds,
            settings.base_retry_delay_seconds * (2 ** attempt),
        )

        jitter = random.uniform(
            0,
            settings.base_retry_delay_seconds * 0.1,
        )

        delay = min(
            settings.max_retry_delay_seconds,
            exponential_delay + jitter,
        )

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
