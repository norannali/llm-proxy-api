# LLM Proxy API

An asynchronous FastAPI service that acts as a proxy between clients and an LLM provider through OpenRouter.

The service exposes a single chat endpoint, handles transient provider failures using retry logic with exponential backoff and jitter, and stores request logs in a local SQLite database.

## Features

- **Asynchronous API:** Built with FastAPI and HTTPX for non-blocking HTTP requests.
- **LLM Integration:** Sends prompts to an LLM through the OpenRouter API.
- **Retry Mechanism:** Retries transient failures using exponential backoff with Full Jitter.
- **Retry-After Support:** Respects the provider's `Retry-After` header when available.
- **Request Logging:** Stores successful and failed requests in SQLite.
- **Input Validation:** Validates prompts and enforces configurable length limits.
- **Configuration Management:** Loads settings and secrets from environment variables.
- **Automated Testing:** Includes API, database, and retry logic tests.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| FastAPI | API framework |
| HTTPX | Asynchronous HTTP client |
| Pydantic | Request and response validation |
| Pydantic Settings | Environment-based configuration |
| SQLite | Request logging database |
| Pytest | Automated testing |
| OpenRouter | LLM provider interface |

## Project Structure

```text
llm-proxy-api/
│
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── main.py
│   ├── schemas.py
│   │
│   ├── database/
│   │   ├── __init__.py
│   │   ├── db.py
│   │   └── repository.py
│   │
│   └── services/
│       ├── __init__.py
│       ├── llm_client.py
│       └── retry.py
│
├── tests/
│   ├── test_api.py
│   ├── test_database.py
│   ├── test_retry.py
│   └── test_retry_edge_cases.py
│
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/norannali/llm-proxy-api.git
cd llm-proxy-api
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create your local `.env` file from the example:

```powershell
Copy-Item .env.example .env
```

Add your OpenRouter API key to `.env`.

```env
OPENROUTER_API_KEY=your_openrouter_api_key

MODEL_NAME=openai/gpt-4o-mini
BASE_URL=https://openrouter.ai/api/v1

REQUEST_TIMEOUT_SECONDS=30
MAX_TOKENS=512
MAX_PROMPT_CHARS=8000

MAX_RETRIES=3
BASE_RETRY_DELAY_SECONDS=0.5
MAX_RETRY_DELAY_SECONDS=8

DATABASE_PATH=llm_proxy.db
```

**Important:** Never commit your actual `.env` file or expose your API key. The `.env` file is excluded through `.gitignore`.

## Configuration

The application uses environment-based settings managed by Pydantic Settings.

| Variable | Default | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | Required | API key used to authenticate with OpenRouter |
| `MODEL_NAME` | `openai/gpt-4o-mini` | LLM model identifier |
| `BASE_URL` | `https://openrouter.ai/api/v1` | Provider API base URL |
| `REQUEST_TIMEOUT_SECONDS` | `30` | HTTP request timeout |
| `MAX_TOKENS` | `512` | Maximum generated tokens |
| `MAX_PROMPT_CHARS` | `8000` | Maximum allowed prompt length |
| `MAX_RETRIES` | `3` | Maximum retry attempts after the initial request |
| `BASE_RETRY_DELAY_SECONDS` | `0.5` | Initial exponential backoff delay |
| `MAX_RETRY_DELAY_SECONDS` | `8` | Maximum retry delay |
| `DATABASE_PATH` | `llm_proxy.db` | SQLite database file path |

## Running the Application

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

### 1. Health Check

**GET** `/health`

Checks whether the API service is running.

Example response:

```json
{
  "status": "ok"
}
```

### 2. Chat Completion

**POST** `/chat`

Sends a prompt to the configured LLM provider and returns the generated response.

Request body:

```json
{
  "prompt": "Explain what an API is."
}
```

Example response:

```json
{
  "response": "An API is an interface that allows software applications to communicate with each other.",
  "model": "openai/gpt-4o-mini",
  "input_tokens": 6,
  "output_tokens": 19,
  "latency_ms": 850.5
}
```

Response fields:

| Field | Description |
|---|---|
| `response` | Generated text from the LLM |
| `model` | Model identifier returned by the provider |
| `input_tokens` | Number of input tokens |
| `output_tokens` | Number of generated tokens |
| `latency_ms` | Request processing latency in milliseconds |

## Retry Strategy

The service implements a retry mechanism to handle temporary provider failures.

### Retryable HTTP Status Codes

The following status codes trigger a retry:

- `429` – Too Many Requests
- `500` – Internal Server Error
- `502` – Bad Gateway
- `503` – Service Unavailable
- `504` – Gateway Timeout

### Retryable Network Exceptions

The retry mechanism also handles selected transient HTTPX exceptions, including:

- Timeout exceptions
- Connection errors
- Read and write errors
- Remote protocol errors

### Exponential Backoff with Full Jitter

When a retryable failure occurs, the service calculates an exponentially increasing delay.

The exponential delay is calculated as:

```text
delay = min(
    base_delay * (2 ** retry_number),
    max_delay
)
```

Full Jitter selects a random delay between zero and the calculated exponential delay:

```text
retry_delay = random.uniform(0, exponential_delay)
```

This helps prevent multiple clients from retrying simultaneously.

### Retry-After Header

When the provider returns a valid `Retry-After` header, the service uses its value as the retry delay, subject to the configured maximum delay.

The implementation supports:

- Delay in seconds.
- HTTP-date format.
- Invalid or missing header fallback to exponential backoff.

The maximum number of retries is configurable through `MAX_RETRIES`. The initial request is not counted as a retry.

## Database and Request Logging

The application uses SQLite to persist request logs.

The `request_logs` table stores information such as:

- Request timestamp.
- Original prompt.
- Generated response.
- Model identifier.
- Input and output token counts.
- Request latency.
- Request status (`success` or `failed`).
- Error information when a request fails.

The database layer is organized into:

- `db.py`: Database initialization and table/index creation.
- `repository.py`: Database operations, including request logging and daily statistics.

The application initializes the database during its startup lifecycle.

## Running Tests

Run the complete test suite:

```bash
pytest -v
```

Run tests by module:

```bash
pytest tests/test_api.py -v
pytest tests/test_database.py -v
pytest tests/test_retry.py -v
pytest tests/test_retry_edge_cases.py -v
```

The test suite covers:

- Successful API requests.
- Provider errors.
- Empty and oversized prompts.
- Database logging and daily statistics.
- Retryable and non-retryable status codes.
- Retry exhaustion.
- Network exceptions.
- `Retry-After` header handling.
- Retry behavior after transient failures.

## Design Considerations

- **Separation of Concerns:** API routes, provider communication, retry logic, configuration, and database operations are organized into separate modules.
- **Asynchronous Communication:** HTTPX is used to communicate with the provider asynchronously.
- **Configurable Behavior:** Timeouts, token limits, retry settings, and database paths are configurable.
- **Failure Handling:** Transient provider failures are retried, while non-retryable failures are handled without unnecessary retries.
- **Observability:** Request information and failure details are persisted for later inspection.

## Future Improvements

Potential extensions for a later version include:

- Support for multiple LLM providers.
- API authentication and rate limiting.
- Request usage and cost analytics.
- Structured logging and monitoring.
- Docker deployment.
- More advanced provider failover strategies.

## Author

**Noran Ali**

GitHub: [norannali](https://github.com/norannali)

---

**Project:** LLM Proxy API  
**Stage:** 1 – Single Provider Proxy Service