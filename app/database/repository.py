   
from datetime import datetime, timezone

import aiosqlite


async def log_request(
    database_path: str,
    prompt: str,
    response: str | None,
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
    latency_ms: float,
    status: str,
    error: str | None = None,
) -> None:

    created_at = datetime.now(timezone.utc).isoformat()

    query = """
    INSERT INTO request_logs (
        created_at,
        prompt,
        response,
        model,
        input_tokens,
        output_tokens,
        latency_ms,
        status,
        error
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    values = (
        created_at,
        prompt,
        response,
        model,
        input_tokens,
        output_tokens,
        latency_ms,
        status,
        error,
    )

    async with aiosqlite.connect(database_path) as db:

        await db.execute(query, values)

        await db.commit()


async def get_daily_stats(
    database_path: str,
) -> list[dict]:

    query = """
    SELECT
        DATE(created_at) AS request_date,
        COUNT(*) AS total_requests,
        ROUND(AVG(latency_ms), 2) AS average_latency_ms

    FROM request_logs

    GROUP BY DATE(created_at)

    ORDER BY request_date DESC
    """

    async with aiosqlite.connect(database_path) as db:

        db.row_factory = aiosqlite.Row

        async with db.execute(query) as cursor:

            rows = await cursor.fetchall()

            return [dict(row) for row in rows]
