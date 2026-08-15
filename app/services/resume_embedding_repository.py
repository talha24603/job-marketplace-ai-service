"""
resume_embedding_repository.py
-------------------------------
Handles all SQLAlchemy queries related to vector retrieval.

With pgvector, the database now handles both the nearest-neighbour search
and the similarity ranking via the `<=>` cosine-distance operator and an
HNSW index.  The caller (RetrievalService) receives pre-ranked results
and only needs to convert them to LangChain Documents.
"""
import logging

from sqlalchemy import literal_column, text
from sqlalchemy.orm import Session

from app.models.resume import Resume
from app.models.resume_chunk import ResumeChunk

logger = logging.getLogger(__name__)


def _vec_literal(embedding: list[float]) -> str:
    """
    Serialize a Python float list to a Postgres vector literal string,
    e.g. '[0.1,0.2,...]'.

    Using a pre-formatted string literal passed through sqlalchemy.text()
    is the only approach that bypasses SQLAlchemy's compiled-query cache
    completely.  All ORM-side approaches — literal(), bindparam+cast,
    func.cast() — carry cache_ok=True somewhere in their chain.  On a cache
    hit SQLAlchemy reuses the compiled statement but drops the vector value
    from the parameter map, emitting [parameters: [{}]].  pgvector's
    bind_processor then receives None and raises
    "ValueError: expected list or ndarray".

    Inlining the value in a text() fragment sidesteps caching entirely
    because text() constructs are rebuilt from scratch on every call.
    """
    return "[" + ",".join(str(float(v)) for v in embedding) + "]"


class ResumeEmbeddingRepository:

    @staticmethod
    def fetch_top_k_chunks(
        db: Session,
        candidate_ids: list[str],
        query_embedding: list[float],
        k: int = 5,
    ) -> list[tuple[ResumeChunk, float]]:
        """
        Return the top-k most similar ResumeChunks to `query_embedding`
        for the given candidates, ranked by cosine similarity, using a
        single indexed SQL query (HNSW via pgvector `<=>` operator).

        Args:
            db:              An active SQLAlchemy session.
            candidate_ids:   Candidates to restrict the search to.
                             Must be non-empty — this method never searches
                             across the entire database.
            query_embedding: The float vector to compare against.
            k:               Maximum number of results to return.

        Returns:
            A list of (ResumeChunk, similarity_score) tuples ordered from
            most to least similar, containing at most k items.
        """
        if not candidate_ids:
            logger.warning(
                "ResumeEmbeddingRepository: called with an empty candidate_ids "
                "list — returning no chunks to avoid a full-table scan."
            )
            return []

        if not isinstance(query_embedding, (list, tuple)) or not query_embedding:
            logger.warning(
                "ResumeEmbeddingRepository: called with an invalid or empty "
                "query_embedding (got %s) — returning [].",
                type(query_embedding).__name__,
            )
            return []

        # ------------------------------------------------------------------ #
        # Build the distance expression using sqlalchemy.text().
        #
        # WHY text() INSTEAD OF ORM EXPRESSIONS?
        # ----------------------------------------
        # All SQLAlchemy expression-level approaches — literal(), bindparam,
        # cast(), func.cast() — carry cache_ok=True somewhere in their chain.
        # On a cache hit SQLAlchemy reuses the compiled statement but drops
        # the vector value from the parameter map, emitting [parameters: [{}]].
        # pgvector's bind_processor then receives None and raises
        # "ValueError: expected list or ndarray".
        #
        # sqlalchemy.text() constructs are never cached — the string is rebuilt
        # from scratch on every call — so the value is always present in the
        # query.  We inline the vector as a Postgres vector string literal
        # ('[x,y,...]::vector') directly in the text() fragment.
        # ------------------------------------------------------------------ #
        vec_str = _vec_literal(query_embedding)

        # text() produces a TextClause which does NOT support .label().
        # literal_column() produces a ColumnClause — a proper SQL column
        # expression — which supports .label() and is equally never cached.
        distance_expr = literal_column(
            f"resume_chunks.embedding <=> '{vec_str}'::vector"
        )
        similarity_expr = literal_column(
            f"1 - (resume_chunks.embedding <=> '{vec_str}'::vector)"
        ).label("similarity")

        rows = (
            db.query(ResumeChunk, similarity_expr)
            .join(Resume, ResumeChunk.resume_id == Resume.id)
            .filter(
                Resume.candidate_id.in_(candidate_ids),
                ResumeChunk.embedding.isnot(None),
            )
            .order_by(distance_expr)   # ascending distance = descending similarity
            .limit(k)
            .all()
        )

        results: list[tuple[ResumeChunk, float]] = [
            (chunk, float(similarity)) for chunk, similarity in rows
        ]

        logger.debug(
            "ResumeEmbeddingRepository: returning %d chunk(s) "
            "for %d candidate(s) (k=%d).",
            len(results),
            len(candidate_ids),
            k,
        )

        return results
