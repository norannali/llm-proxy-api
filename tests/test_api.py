
import sqlite3

import httpx
import respx
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app


def read_logs(database_path):
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row

    rows = connection.execute(
        """
        SELECT status, model, input_tokens, output_tokens, error
        FROM request_logs
        ORDER BY id
        """
    ).fetchall()

    connection.close()
    return [dict(row) for row in rows]


def test_chat_success(monkeypatch, tmp_path):
    database_path = str(tmp_path / "success.db")
    monkeypatch.setattr(settings, "database_path", database_path)

    provider_url = (
        f"{settings.base_url.rstrip('/')}/chat/completions"
    )

    provider_response = {
        "id": "test-request",
        "model": settings.model_name,
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "RAG retrieves external information."
                }
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 8,
        },
    }

    with respx.mock:
        respx.post(provider_url).mock(
            return_value=httpx.Response(
                200,
                json=provider_response,
            )
        )

        with TestClient(app) as client:
            response = client.post(
                "/chat",
                json={"prompt": "Explain RAG"},
            )

    assert response.status_code == 200

    data = response.json()

    assert data["response"] == "RAG retrieves external information."
    assert data["model"] == settings.model_name
    assert data["input_tokens"] == 10
    assert data["output_tokens"] == 8
    assert data["latency_ms"] >= 0

    logs = read_logs(database_path)

    assert len(logs) == 1
    assert logs[0]["status"] == "success"
    assert logs[0]["input_tokens"] == 10
    assert logs[0]["output_tokens"] == 8
    assert logs[0]["error"] is None


def test_chat_provider_error(monkeypatch, tmp_path):
    database_path = str(tmp_path / "failure.db")
    monkeypatch.setattr(settings, "database_path", database_path)

    provider_url = (
        f"{settings.base_url.rstrip('/')}/chat/completions"
    )

    with respx.mock:
        respx.post(provider_url).mock(
            return_value=httpx.Response(400)
        )

        with TestClient(app) as client:
            response = client.post(
                "/chat",
                json={"prompt": "Explain RAG"},
            )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "The LLM provider rejected the request."
    )

    logs = read_logs(database_path)

    assert len(logs) == 1
    assert logs[0]["status"] == "failed"
    assert logs[0]["error"] == "Provider returned HTTP 400"
    assert logs[0]["input_tokens"] is None
    assert logs[0]["output_tokens"] is None


def test_chat_rejects_empty_prompt():
    with TestClient(app) as client:
        response = client.post(
            "/chat",
            json={"prompt": ""},
        )

    assert response.status_code == 422


def test_chat_rejects_long_prompt():
    with TestClient(app) as client:
        response = client.post(
            "/chat",
            json={"prompt": "A" * 8001},
        )

    assert response.status_code == 422
