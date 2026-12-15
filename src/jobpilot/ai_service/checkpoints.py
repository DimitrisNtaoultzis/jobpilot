"""The Postgres checkpointer: where paused analyses wait for the user's answer."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from .schemas import AnalyzeResponse, SkillResources

# How long startup waits for the database before it gives up (fail fast)
CONNECT_TIMEOUT = 10  # seconds

CONNECTION_KWARGS = {
    # Required by AsyncPostgresSaver (the same settings as its from_conn_string)
    "autocommit": True,
    "row_factory": dict_row,
    "prepare_threshold": 0,
    # Its SQL names the tables without a schema: keep them in "ai", away from
    # Django's tables in "public"
    "options": "-c search_path=ai",
}


# Our own classes in the graph state (AnalysisState). LangGraph rebuilds only these from a
# checkpoint, so changed data in the database cannot create arbitrary objects. Add a class
# here when a state key starts to use it; classes nested inside these are included.
CHECKPOINT_TYPES = [AnalyzeResponse, SkillResources]


def create_serializer() -> JsonPlusSerializer:
    """The serializer of the checkpoints (tests use it too, with an in-memory saver)."""
    return JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES)


@asynccontextmanager
async def open_checkpointer(database_url: str) -> AsyncIterator[AsyncPostgresSaver]:
    """Open a connection pool, create the checkpoint tables if missing, and yield the
    checkpointer; the pool is closed on exit.

    Raises if the database cannot be reached: without checkpoints no analysis can run
    (human_review needs them), so the service should not start at all.
    """
    pool = AsyncConnectionPool(
        database_url, min_size=1, max_size=4, kwargs=CONNECTION_KWARGS, open=False
    )
    try:
        # wait=True: fail here, with a clear error, instead of on the first request
        await pool.open(wait=True, timeout=CONNECT_TIMEOUT)
        async with pool.connection() as conn:
            # setup() creates its tables in the search_path schema, so it must exist
            # (a new database may not have run the ingestion yet)
            await conn.execute("CREATE SCHEMA IF NOT EXISTS ai")
        checkpointer = AsyncPostgresSaver(pool, serde=create_serializer())
        # Idempotent: creates the tables once, then runs only new migrations
        await checkpointer.setup()
        yield checkpointer
    finally:
        await pool.close()
