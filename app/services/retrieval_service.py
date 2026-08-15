"""
retrieval_service.py
---------------------
Retrieval layer for the RAG pipeline.

Responsibility:
  - Accept a recruiter query and a list of candidate IDs.
  - Embed the query using the same EmbeddingService used during indexing.
  - Delegate the ranked nearest-neighbour search to ResumeEmbeddingRepository,
    which issues a single indexed SQL query via pgvector's `<=>` operator.
  - Convert the pre-ranked results to LangChain Document objects.

This service does NOT call an LLM or generate any answer.
"""
import logging
from typing import Optional

from app.utils.document import Document
from sqlalchemy.orm import Session

from app.models.resume import Resume
from app.services.embedding_service import EmbeddingService
from app.services.resume_embedding_repository import ResumeEmbeddingRepository

logger = logging.getLogger(__name__)


class RetrievalService:
    """
    Retrieval layer: embed query → DB ANN search (pgvector) → return top-k.

    Usage example
    -------------
    from app.db.session import SessionLocal
    from app.services.retrieval_service import RetrievalService

    db = SessionLocal()
    try:
        docs = RetrievalService.retrieve(
            db=db,
            query="Python engineer with FastAPI experience",
            candidate_ids=["uuid-1", "uuid-2"],
            k=5,
        )
        for doc in docs:
            print(doc.page_content)
            print(doc.metadata)
    finally:
        db.close()
    """

    @staticmethod
    def retrieve(
        db: Session,
        query: str,
        candidate_ids: list[str],
        k: int = 5,
    ) -> list[Document]:
        """
        Return the top-k most relevant resume chunks for the given query,
        restricted to the provided candidate IDs.

        The ranking is performed entirely in Postgres via the pgvector HNSW
        index — no Python-side cosine computation.

        Args:
            db:            An active SQLAlchemy session.
            query:         The recruiter's natural-language question or search
                           term to embed and match against stored chunks.
            candidate_ids: IDs of candidates whose resumes should be searched.
                           Must be non-empty.  Passing an empty list returns []
                           immediately — the database is never queried.
            k:             Maximum number of Document objects to return.
                           Defaults to 5.

        Returns:
            A list of at most k LangChain Document objects, ordered from most
            to least similar to the query.  Returns an empty list when no
            chunks are found or candidate_ids is empty — never raises.
        """
        # ------------------------------------------------------------------ #
        # Guard: never search without a candidate scope
        # ------------------------------------------------------------------ #
        if not candidate_ids:
            logger.warning(
                "RetrievalService.retrieve: called with an empty candidate_ids "
                "list — returning [] without querying the database."
            )
            return []

        if not query or not query.strip():
            logger.warning(
                "RetrievalService.retrieve: called with an empty query — "
                "returning []."
            )
            return []

        # ------------------------------------------------------------------ #
        # Step 1 – embed the recruiter's query
        # ------------------------------------------------------------------ #
        try:
            query_embedding: list[float] = EmbeddingService.embed_single(query)
        except Exception:
            logger.exception(
                "RetrievalService.retrieve: failed to embed query. "
                "Returning empty result."
            )
            return []

        if not isinstance(query_embedding, list) or not query_embedding:
            logger.warning(
                "RetrievalService.retrieve: embed_single returned an invalid "
                "embedding (got %s) — returning [].",
                type(query_embedding).__name__,
            )
            return []

        # ------------------------------------------------------------------ #
        # Step 2 – ANN search via pgvector (single indexed SQL query)
        # ------------------------------------------------------------------ #
        ranked = ResumeEmbeddingRepository.fetch_top_k_chunks(
            db=db,
            candidate_ids=candidate_ids,
            query_embedding=query_embedding,
            k=k,
        )

        if not ranked:
            logger.info(
                "RetrievalService.retrieve: no indexed chunks found for the "
                f"provided {len(candidate_ids)} candidate(s)."
            )
            return []

        # ------------------------------------------------------------------ #
        # Step 3 – build a lookup so we can enrich metadata with candidate_id
        # ------------------------------------------------------------------ #
        resume_ids = {chunk.resume_id for chunk, _ in ranked}
        resumes = (
            db.query(Resume.id, Resume.candidate_id)
            .filter(Resume.id.in_(resume_ids))
            .all()
        )
        resume_to_candidate: dict[int, str] = {r.id: r.candidate_id for r in resumes}

        # ------------------------------------------------------------------ #
        # Step 4 – convert to LangChain Documents
        # ------------------------------------------------------------------ #
        documents: list[Document] = []

        for chunk, similarity in ranked:
            metadata: dict = dict(chunk.meta_data or {})
            metadata["resume_id"] = chunk.resume_id
            metadata["candidate_id"] = resume_to_candidate.get(chunk.resume_id)
            metadata["similarity_score"] = round(similarity, 6)

            documents.append(
                Document(
                    page_content=chunk.content,
                    metadata=metadata,
                )
            )

        logger.info(
            f"RetrievalService.retrieve: returning {len(documents)} document(s) "
            f"(query='{query[:60]}...', candidates={len(candidate_ids)}, k={k})."
        )

        return documents
