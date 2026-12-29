
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    prompt: str = Field(
        min_length=1,
        max_length=8000,
        description="The user's prompt sent to the LLM.",
    )


class ChatResponse(BaseModel):
    response: str
    model: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0)
