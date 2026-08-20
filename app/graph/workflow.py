"""
graph/workflow.py
-----------------
Assembles and compiles the candidate ranking LangGraph StateGraph.

Graph topology
--------------
    START
      │
      ▼
  ranking_node               ← calls CandidateRankingService; stores ranked list
      │
      ▼
  human_approval_node        ← interrupt(); pauses for HR; resumes with approvals
      │
      ▼
  send_interview_emails_node ← sends Gmail invitations to approved candidates
      │
      ▼
    END

Persistence
-----------
Uses ``PostgresSaver`` from ``langgraph-checkpoint-postgres`` backed by the
project's primary PostgreSQL database (``settings.DATABASE_URL``).

PostgreSQL is the **only** supported checkpointer backend.  If initialization
fails the application raises immediately so that workflow state is never
silently lost or split across two storage backends.
"""
from __future__ import annotations

import logging

from langgraph.graph import END, START, StateGraph

from app.core.config import settings
from app.graph.nodes import human_approval_node, ranking_node, send_interview_emails_node
from app.graph.state import RankingState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Checkpointer setup — PostgreSQL (production-only)
# ---------------------------------------------------------------------------

def _get_checkpointer():
    """
    Initialize and return a production PostgreSQL checkpointer.

    Raises on failure so the application fails fast rather than silently
    degrading to an alternative persistence backend.  Workflow state MUST
    remain persistent and consistent; there is no acceptable fallback.
    """
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg_pool import ConnectionPool

    try:
        # Strip parameters unsupported by psycopg / the pool driver.
        # channel_binding=require is a libpq-only hint; psycopg_pool rejects it.
        conninfo = settings.DATABASE_URL
        for param in ("&channel_binding=require", "?channel_binding=require"):
            conninfo = conninfo.replace(param, "")

        # min_size=0           → no connections are pre-opened at startup;
        #                         they are created on demand, avoiding stale SSL state.
        # max_size=10          → cap concurrent DB connections.
        # reconnect_timeout=60 → keep retrying dropped connections for up to
        #                         60 s (Neon serverless pooler closes idle SSL
        #                         connections); raises after the timeout expires.
        # reconnect_failed     → log but do not crash; the next request retries.
        pool = ConnectionPool(
            conninfo=conninfo,
            min_size=0,
            max_size=10,
            reconnect_timeout=60.0,
            reconnect_failed=lambda pool: logger.warning(
                "PostgreSQL connection pool failed to reconnect; will retry on next request."
            ),
            kwargs={"autocommit": True},
        )
        # Validate connectivity before the graph is compiled.
        pool.open(wait=True, timeout=10)

        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
        logger.info("LangGraph checkpointer initialized using PostgreSQL.")
        return checkpointer
    except Exception as exc:
        logger.error(
            "Failed to initialize PostgreSQL checkpointer: %s. "
            "Application startup aborted — no alternative persistence backend is available.",
            exc,
        )
        raise


checkpointer = _get_checkpointer()

# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def _build_graph() -> StateGraph:
    builder = StateGraph(RankingState)

    builder.add_node("ranking_node", ranking_node)
    builder.add_node("human_approval_node", human_approval_node)
    builder.add_node("send_interview_emails_node", send_interview_emails_node)

    builder.add_edge(START, "ranking_node")
    builder.add_edge("ranking_node", "human_approval_node")
    builder.add_edge("human_approval_node", "send_interview_emails_node")
    builder.add_edge("send_interview_emails_node", END)

    return builder


# ``app_graph`` is the compiled, ready-to-invoke graph instance.
# Import this in the API layer to invoke or resume the workflow.
app_graph = _build_graph().compile(checkpointer=checkpointer)
