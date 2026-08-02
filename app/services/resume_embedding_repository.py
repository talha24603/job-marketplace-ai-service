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
from typing import Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import cast, func
from sqlalchemy.orm import Session

from app.models.resume import Resume
from app.models.resume_chunk import ResumeChunk, EMBEDDING_DIM

logger = logging.getLogger(__name__)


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

        if not query_embedding:
            logger.warning(
                "ResumeEmbeddingRepository: called with an empty query_embedding "
                "— returning []."
            )
            return []

        # Cast the Python list to a pgvector literal so Postgres can use
        # the HNSW index.  The `<=>` operator returns cosine *distance*
        # (0 = identical, 2 = opposite), so similarity = 1 - distance.
        vec = cast(query_embedding, Vector(EMBEDDING_DIM))
        distance_expr = ResumeChunk.embedding.op("<=>")(vec)
        similarity_expr = (1 - distance_expr).label("similarity")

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
