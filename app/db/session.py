from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from app.core.config import settings
import logging

logger = logging.getLogger(__name__)


def _register_vector(dbapi_conn, connection_record):
    """
    Register the pgvector codec with every new psycopg2 connection.

    Called automatically by SQLAlchemy's `connect` pool event.
    Silently skips if the `vector` extension hasn't been installed yet
    (this happens on the very first connection during startup, before
    the migration runs CREATE EXTENSION).  The migration disposes the
    pool afterwards, so all subsequent connections will succeed here.
    """
    try:
        from pgvector.psycopg2 import register_vector as _reg
        _reg(dbapi_conn)
    except Exception as exc:
        # Extension not yet installed — migration will enable it and then
        # dispose the pool so the next connection retries successfully.
        logger.debug("pgvector codec registration skipped: %s", exc)


engine = create_engine(
    settings.DATABASE_URL,
    # Test every connection before handing it to application code.
    # Transparently replaces connections that were closed by Neon's
    # serverless pooler (SSL connection has been closed unexpectedly).
    pool_pre_ping=True,
    # Proactively retire connections after 5 minutes so they are
    # recycled before Neon's idle timeout kills them server-side.
    pool_recycle=300,
    # Pool sizing — 5 persistent + 10 overflow covers typical FastAPI
    # concurrency without exhausting Neon's connection limit.
    pool_size=5,
    max_overflow=10,
    # Wait at most 30 s for a free connection before raising.
    pool_timeout=30,
)

# Attach codec registration to every new connection in the pool.
event.listen(engine, "connect", _register_vector)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
