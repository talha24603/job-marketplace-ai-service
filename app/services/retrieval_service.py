"""
retrieval_service.py
---------------------
Retrieval layer for the RAG pipeline.

Responsibility:
  - Accept a recruiter query and a list of candidate IDs.
  - Embed the query using the same EmbeddingService used during indexing.
  - Fetch all candidate chunks from the database (scoped strictly to the
    provided candidate_ids — never a full-table scan).
  - Rank chunks by cosine similarity to the query embedding.
  - Return the top-k most relevant chunks as LangChain Document objects.

This service does NOT call an LLM or generate any answer.
"""
import logging
import math
from typing import Optional

from langchain_core.documents import Document
from sqlalchemy.orm import Session

from app.models.resume import Resume
from app.services.embedding_service import EmbeddingService
from app.services.resume_embedding_repository import ResumeEmbeddingRepository

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Compute the cosine similarity between two float vectors.

    Returns a value in [-1, 1].  Returns 0.0 if either vector has zero norm
    to avoid division-by-zero errors on degenerate embeddings.
    """
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# RetrievalService
# ---------------------------------------------------------------------------

class RetrievalService:
    """
    Retrieval layer: embed query → fetch candidate chunks → rank → return top-k.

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

        # ------------------------------------------------------------------ #
        # Step 2 – fetch candidate chunks from the database
        # ------------------------------------------------------------------ #
        chunks = ResumeEmbeddingRepository.fetch_chunks_for_candidates(
            db=db,
            candidate_ids=candidate_ids,
        )

        if not chunks:
            logger.info(
                "RetrievalService.retrieve: no indexed chunks found for the "
                f"provided {len(candidate_ids)} candidate(s)."
            )
            return []

        # ------------------------------------------------------------------ #
        # Step 3 – rank by cosine similarity in Python
        #          (embeddings are stored as JSON arrays, not pgvector VECTOR
        #           columns, so ranking is done in-process)
        # ------------------------------------------------------------------ #
        scored: list[tuple[float, object]] = []

        for chunk in chunks:
            chunk_embedding = chunk.embedding  # list[float] from JSON column

            if not isinstance(chunk_embedding, list) or not chunk_embedding:
                # Skip chunks whose embedding is missing or malformed
                continue

            score = _cosine_similarity(query_embedding, chunk_embedding)
            scored.append((score, chunk))

        if not scored:
            logger.info(
                "RetrievalService.retrieve: all fetched chunks had invalid "
                "embeddings — returning []."
            )
            return []

        # Sort descending by similarity, then take the top-k
        scored.sort(key=lambda pair: pair[0], reverse=True)
        top_k = scored[:k]

        # ------------------------------------------------------------------ #
        # Step 4 – build a lookup so we can enrich metadata with candidate_id
        # ------------------------------------------------------------------ #
        # Fetch the resume → candidate mapping for the chunks we're returning
        resume_ids = {chunk.resume_id for _, chunk in top_k}
        resumes = (
            db.query(Resume.id, Resume.candidate_id)
            .filter(Resume.id.in_(resume_ids))
            .all()
        )
        resume_to_candidate: dict[int, str] = {r.id: r.candidate_id for r in resumes}

        # ------------------------------------------------------------------ #
        # Step 5 – convert to LangChain Documents
        # ------------------------------------------------------------------ #
        documents: list[Document] = []

        for score, chunk in top_k:
            # Start from the metadata stored during indexing, then enrich it
            metadata: dict = dict(chunk.meta_data or {})
            metadata["resume_id"] = chunk.resume_id
            metadata["candidate_id"] = resume_to_candidate.get(chunk.resume_id)
            metadata["similarity_score"] = round(score, 6)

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
