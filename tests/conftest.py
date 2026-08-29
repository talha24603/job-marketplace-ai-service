"""
tests/conftest.py
------------------
Pytest configuration that mocks the SQLAlchemy engine and SessionLocal
BEFORE any application module is imported.

Why this is needed
------------------
``app/db/session.py`` calls ``create_engine(settings.DATABASE_URL)`` at
module-load time.  In the test environment there is no real PostgreSQL
server, so we inject a mock ``session`` module into ``sys.modules`` before
any test imports trigger the engine creation.

This conftest is loaded by pytest before test collection and is therefore
the earliest reliable hook for doing this.
"""
import sys
import os
from unittest.mock import MagicMock

# Set env vars first (needed by Settings() constructor)
os.environ.setdefault("DATABASE_URL", "postgresql://user:pass@localhost/testdb")
os.environ.setdefault("GROQ_API_KEY", "test-key")
os.environ.setdefault("OPENROUTER_API_KEY", "test-key")
os.environ.setdefault("GMAIL_CREDENTIALS_PATH", "credentials.json")
os.environ.setdefault("GMAIL_TOKEN_PATH", "gmail_token.json")
os.environ.setdefault("GMAIL_SENDER_EMAIL", "test@example.com")
os.environ.setdefault("INTERVIEW_SCHEDULING_URL", "https://calendly.com/test")
os.environ.setdefault("COMPANY_NAME", "Test Company")

# ------------------------------------------------------------------
# Inject a mock db.session module so SQLAlchemy never tries to connect.
# This must happen before any app module is imported.
# ------------------------------------------------------------------
_mock_session_module = MagicMock()
_mock_session_module.SessionLocal = MagicMock()
_mock_session_module.get_db = MagicMock()
_mock_session_module.engine = MagicMock()
sys.modules["app.db.session"] = _mock_session_module

# ------------------------------------------------------------------
# Mock PostgreSQL checkpointer for LangGraph in test environment
# ------------------------------------------------------------------
from langgraph.checkpoint.memory import MemorySaver

def _make_mock_saver(pool=None):
    saver = MemorySaver()
    saver.setup = MagicMock()
    return saver

_mock_pg_saver = MagicMock()
_mock_pg_saver.PostgresSaver = _make_mock_saver
sys.modules["langgraph.checkpoint.postgres"] = _mock_pg_saver

_mock_psycopg_pool = MagicMock()
_mock_psycopg_pool.ConnectionPool = MagicMock()
sys.modules["psycopg_pool"] = _mock_psycopg_pool


