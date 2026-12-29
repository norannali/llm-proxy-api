
import aiosqlite


CREATE_REQUEST_LOGS_TABLE = """
CREATE TABLE IF NOT EXISTS request_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,

    created_at TEXT NOT NULL,

    prompt TEXT NOT NULL,
    response TEXT,

    model TEXT NOT NULL,

    input_tokens INTEGER,
    output_tokens INTEGER,

    latency_ms REAL NOT NULL,

    status TEXT NOT NULL
        CHECK (status IN ('success', 'failed')),

    error TEXT,

    CHECK (input_tokens IS NULL OR input_tokens >= 0),
    CHECK (output_tokens IS NULL OR output_tokens >= 0),
    CHECK (latency_ms >= 0)
);
"""


CREATE_CREATED_AT_INDEX = """
CREATE INDEX IF NOT EXISTS idx_request_logs_created_at
ON request_logs(created_at);
"""


async def init_db(database_path: str) -> None:

    async with aiosqlite.connect(database_path) as db:

        await db.execute(CREATE_REQUEST_LOGS_TABLE)

        await db.execute(CREATE_CREATED_AT_INDEX)

        await db.commit()
