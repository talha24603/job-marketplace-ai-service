"""
graph/workflow.py
-----------------
Assembles and compiles the candidate ranking LangGraph StateGraph.

Graph topology
--------------
    START
      │
      ▼
  ranking_node          ← calls CandidateRankingService; stores ranked list
      │
      ▼
  human_approval_node   ← interrupt(); pauses for HR; resumes with approvals
      │
      ▼
    END

Persistence
-----------
Uses ``PostgresSaver`` from ``langgraph-checkpoint-postgres`` backed by the
project's primary PostgreSQL database (``settings.DATABASE_URL``).

If connecting to PostgreSQL fails (e.g. offline dev), it gracefully falls
back to ``SqliteSaver`` as a backup checkpointer.
"""
from __future__ import annotations

import logging
import sqlite3

from langgraph.graph import END, START, StateGraph

from app.core.config import settings
from app.graph.nodes import human_approval_node, ranking_node
from app.graph.state import RankingState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Checkpointer setup — PostgreSQL primary, SQLite fallback
# ---------------------------------------------------------------------------

def _get_checkpointer():
    """
    Initialize and return a production PostgreSQL checkpointer.

    Falls back to SqliteSaver if PostgreSQL checkpoint setup fails.
    """
    try:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg_pool import ConnectionPool

        # Clean query parameters for psycopg pool compatibility if needed
        conninfo = settings.DATABASE_URL.replace("&channel_binding=require", "").replace("?channel_binding=require", "")
        pool = ConnectionPool(conninfo=conninfo, max_size=10, kwargs={"autocommit": True})
        
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
        logger.info("LangGraph checkpointer initialized using PostgreSQL.")
        return checkpointer
    except Exception as exc:
        logger.warning(
            f"Failed to initialize PostgreSQL checkpointer ({exc}). "
            "Falling back to SQLite checkpointer."
        )
        from langgraph.checkpoint.sqlite import SqliteSaver
        conn = sqlite3.connect("checkpoints.sqlite", check_same_thread=False)
        return SqliteSaver(conn)


checkpointer = _get_checkpointer()

# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def _build_graph() -> StateGraph:
    builder = StateGraph(RankingState)

    builder.add_node("ranking_node", ranking_node)
    builder.add_node("human_approval_node", human_approval_node)

    builder.add_edge(START, "ranking_node")
    builder.add_edge("ranking_node", "human_approval_node")
    builder.add_edge("human_approval_node", END)

    return builder


# ``app_graph`` is the compiled, ready-to-invoke graph instance.
# Import this in the API layer to invoke or resume the workflow.
app_graph = _build_graph().compile(checkpointer=checkpointer)
