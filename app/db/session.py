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


engine = create_engine(settings.DATABASE_URL)

# Attach codec registration to every new connection in the pool.
event.listen(engine, "connect", _register_vector)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
