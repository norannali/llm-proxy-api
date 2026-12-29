
from pydantic import SecretStr, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Provider
    openrouter_api_key: SecretStr
    model_name: str = "openai/gpt-4o-mini"
    base_url: str = "https://openrouter.ai/api/v1"

    # Request Configuration
    request_timeout_seconds: float = Field(default=30.0, gt=0)
    max_tokens: int = Field(default=512, gt=0, le=2048)
    max_prompt_chars: int = Field(default=8000, gt=0)

    # Retry Configuration
    max_retries: int = Field(default=3, ge=0, le=5)
    base_retry_delay_seconds: float = Field(default=0.5, gt=0)
    max_retry_delay_seconds: float = Field(default=8.0, gt=0)

    # Database
    database_path: str = "llm_proxy.db"


settings = Settings()
