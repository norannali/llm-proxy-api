
import logging
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request

from app.config import settings
from app.database.db import init_db
from app.database.repository import log_request
from app.schemas import ChatRequest, ChatResponse
from app.services.llm_client import LLMClient, ProviderResponseError
from app.services.retry import generate_with_retry


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize the database when the application starts.
    await init_db(settings.database_path)

    # Reuse one async HTTP client throughout the application's lifetime.
    async with httpx.AsyncClient(
        timeout=settings.request_timeout_seconds
    ) as http_client:
        app.state.llm_client = LLMClient(
            settings=settings,
            http_client=http_client,
        )
        yield


app = FastAPI(
    title="LLM Proxy API",
    description="An async API proxy for an LLM provider.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, http_request: Request):
    start_time = time.perf_counter()

    llm_client = http_request.app.state.llm_client

    # Default values used when the provider request fails.
    response_text = None
    model = settings.model_name
    input_tokens = None
    output_tokens = None
    status = "failed"
    error_message = None

    try:
        # Apply the configured prompt limit.
        if len(request.prompt) > settings.max_prompt_chars:
            raise HTTPException(
                status_code=422,
                detail=f"Prompt exceeds the maximum length of "
                       f"{settings.max_prompt_chars} characters.",
            )

        result = await generate_with_retry(
            llm_client=llm_client,
            prompt=request.prompt,
            settings=settings,
        )

        response_text = result.response
        model = result.model
        input_tokens = result.input_tokens
        output_tokens = result.output_tokens
        status = "success"

        latency_ms = (time.perf_counter() - start_time) * 1000

        return ChatResponse(
            response=response_text,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=round(latency_ms, 2),
        )

    except HTTPException as exc:
        error_message = f"HTTP {exc.status_code}: {exc.detail}"
        raise

    except httpx.HTTPStatusError as exc:
        provider_status = exc.response.status_code
        error_message = f"Provider returned HTTP {provider_status}"

        # Do not expose the provider's raw response to the API consumer.
        if provider_status == 429 or provider_status >= 500:
            raise HTTPException(
                status_code=503,
                detail="The LLM provider is temporarily unavailable.",
            ) from exc

        raise HTTPException(
            status_code=502,
            detail="The LLM provider rejected the request.",
        ) from exc

    except (httpx.RequestError, ProviderResponseError) as exc:
        error_message = type(exc).__name__

        raise HTTPException(
            status_code=502,
            detail="Could not get a valid response from the LLM provider.",
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected error while processing chat request")
        error_message = "Internal proxy error"

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred.",
        ) from exc

    finally:
        latency_ms = (time.perf_counter() - start_time) * 1000

        try:
            await log_request(
                database_path=settings.database_path,
                prompt=request.prompt,
                response=response_text,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=round(latency_ms, 2),
                status=status,
                error=error_message,
            )
        except Exception:
            # A logging failure should not hide the original API result.
            logger.exception("Failed to write request log to the database")
