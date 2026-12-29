
from dataclasses import dataclass

import httpx

from app.config import Settings


@dataclass(frozen=True)
class LLMResult:
    response: str
    model: str
    input_tokens: int
    output_tokens: int


class ProviderResponseError(Exception):
    """Raised when the provider returns an invalid response."""


class LLMClient:

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient,
    ):
        self.settings = settings
        self.http_client = http_client

        self.url = (
            f"{settings.base_url.rstrip('/')}/chat/completions"
        )

    async def generate(self, prompt: str) -> LLMResult:

        headers = {
            "Authorization": (
                f"Bearer {self.settings.openrouter_api_key.get_secret_value()}"
            ),
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.settings.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "max_tokens": self.settings.max_tokens,
        }

        response = await self.http_client.post(
            self.url,
            headers=headers,
            json=payload,
        )

        response.raise_for_status()

        try:
            data = response.json()

            message = data["choices"][0]["message"]["content"]
            usage = data["usage"]

            input_tokens = usage["prompt_tokens"]
            output_tokens = usage["completion_tokens"]

            if not isinstance(message, str):
                raise ValueError("Response content is not a string")

            if not isinstance(input_tokens, int) or input_tokens < 0:
                raise ValueError("Invalid input token count")

            if not isinstance(output_tokens, int) or output_tokens < 0:
                raise ValueError("Invalid output token count")

            return LLMResult(
                response=message,
                model=data.get("model", self.settings.model_name),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderResponseError(
                "The LLM provider returned an invalid response."
            ) from exc
