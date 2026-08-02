"""
migration.py
------------
Idempotent startup migration for pgvector support.

Steps performed (all safe to run multiple times):
  1. Enable the pgvector Postgres extension.
  2. Dispose the connection pool so subsequent connections re-run the
     `connect` event and successfully register the pgvector codec.
  3. Drop the old JSON-typed `embedding` column on `resume_chunks`.
  4. Add a native `vector(1536)` column in its place.
  5. Reset any resumes whose status is INDEXED back to PENDING so the
     background indexer re-embeds them into the new column type.
  6. Create the HNSW index for fast ANN cosine search.

Call `run_migration(engine)` once at application startup, before
`Base.metadata.create_all(...)`.
"""
import logging

from sqlalchemy import text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

# Dimension of text-embedding-3-small (OpenAI / OpenRouter).
# Update this constant if the embedding model changes.
EMBEDDING_DIM = 1536


def run_migration(engine: Engine) -> None:
    """
    Execute the pgvector migration against the connected database.

    Args:
        engine: The SQLAlchemy engine bound to the target database.
    """
    # ------------------------------------------------------------------ #
    # Step 1 – enable pgvector extension on a short-lived connection.
    # This connection's _register_vector event will silently skip because
    # the extension doesn't exist yet — that is expected and safe.
    # ------------------------------------------------------------------ #
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        logger.info("migration: pgvector extension enabled.")

    # ------------------------------------------------------------------ #
    # Step 2 – dispose the pool so all future connections re-run the
    # `connect` event.  Now that the extension exists, _register_vector
    # will succeed and the vector codec will be properly registered.
    # ------------------------------------------------------------------ #
    engine.dispose()
    logger.info("migration: connection pool disposed; codec will be registered on next connect.")

    # ------------------------------------------------------------------ #
    # Step 3 – check whether the column is already the right type.
    # If it is already 'vector', skip the drop/add cycle.
    # ------------------------------------------------------------------ #
    with engine.begin() as conn:
        result = conn.execute(
            text(
                """
                SELECT data_type, udt_name
                FROM information_schema.columns
                WHERE table_name  = 'resume_chunks'
                  AND column_name = 'embedding'
                """
            )
        ).fetchone()

        if result is None:
            # Column doesn't exist yet — just add it.
            logger.info(
                "migration: 'embedding' column not found; adding vector(%d).",
                EMBEDDING_DIM,
            )
            conn.execute(
                text(
                    f"ALTER TABLE resume_chunks "
                    f"ADD COLUMN embedding vector({EMBEDDING_DIM})"
                )
            )

        elif result.udt_name == "vector":
            # Already the correct pgvector type — nothing to do.
            logger.info(
                "migration: 'embedding' column is already vector type. "
                "Skipping column migration."
            )

        else:
            # Old JSON (or other) type — drop and recreate.
            logger.info(
                "migration: 'embedding' column has type '%s'; "
                "dropping and recreating as vector(%d). "
                "Existing embeddings will be lost; resumes reset to PENDING.",
                result.data_type,
                EMBEDDING_DIM,
            )
            conn.execute(
                text("ALTER TABLE resume_chunks DROP COLUMN embedding")
            )
            conn.execute(
                text(
                    f"ALTER TABLE resume_chunks "
                    f"ADD COLUMN embedding vector({EMBEDDING_DIM})"
                )
            )

            # Reset INDEXED resumes so they get re-embedded
            updated = conn.execute(
                text(
                    "UPDATE resumes SET indexing_status = 'PENDING' "
                    "WHERE indexing_status = 'INDEXED'"
                )
            )
            logger.info(
                "migration: reset %d resume(s) from INDEXED → PENDING.",
                updated.rowcount,
            )

        # ------------------------------------------------------------------ #
        # Step 4 – create HNSW index (IF NOT EXISTS is supported on Neon).
        # ------------------------------------------------------------------ #
        try:
            conn.execute(
                text(
                    f"""
                    CREATE INDEX IF NOT EXISTS ix_resume_chunks_embedding_hnsw
                    ON resume_chunks
                    USING hnsw (embedding vector_cosine_ops)
                    WITH (m = 16, ef_construction = 64)
                    """
                )
            )
            logger.info(
                "migration: HNSW index on resume_chunks.embedding ensured."
            )
        except Exception:
            logger.exception(
                "migration: could not create HNSW index — "
                "vector search will still work, just without the index."
            )

    logger.info("migration: pgvector migration complete.")
