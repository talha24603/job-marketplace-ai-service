"""
resume_embedding_repository.py
-------------------------------
Handles all SQLAlchemy queries related to vector retrieval.
Business logic (cosine similarity ranking, Document construction)
lives in RetrievalService — not here.
"""
import logging
from typing import Optional

from sqlalchemy.orm import Session

from app.models.resume import Resume
from app.models.resume_chunk import ResumeChunk

logger = logging.getLogger(__name__)


class ResumeEmbeddingRepository:

    @staticmethod
    def fetch_chunks_for_candidates(
        db: Session,
        candidate_ids: list[str],
    ) -> list[ResumeChunk]:
        """
        Return every ResumeChunk whose parent Resume belongs to one of the
        given candidate_ids, and which has a non-null embedding stored.

        The caller (RetrievalService) is responsible for ranking by similarity.

        Args:
            db:            An active SQLAlchemy session.
            candidate_ids: The candidates to restrict the search to.
                           Must be non-empty — this method never searches
                           across the entire database.

        Returns:
            A (possibly empty) list of ResumeChunk ORM instances.
        """
        if not candidate_ids:
            logger.warning(
                "ResumeEmbeddingRepository: called with an empty candidate_ids "
                "list — returning no chunks to avoid a full-table scan."
            )
            return []

        chunks: list[ResumeChunk] = (
            db.query(ResumeChunk)
            .join(Resume, ResumeChunk.resume_id == Resume.id)
            .filter(
                Resume.candidate_id.in_(candidate_ids),
                ResumeChunk.embedding.isnot(None),
            )
            .all()
        )

        logger.debug(
            f"ResumeEmbeddingRepository: found {len(chunks)} chunk(s) "
            f"for {len(candidate_ids)} candidate(s)."
        )

        return chunks
