"""
api/retrieval.py
-----------------
POST /api/retrieve

Accepts a recruiter's natural-language query and a list of candidate IDs,
runs vector similarity search via RetrievalService, and returns the most
relevant resume chunks as ranked Document objects.

This endpoint does NOT call an LLM — it only performs retrieval.
"""
import logging

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.retrieval import RetrievalRequest, RetrievalResponse, RetrievedChunk
from app.services.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/retrieve",
    response_model=RetrievalResponse,
    summary="Retrieve relevant resume chunks for a recruiter query",
    description=(
        "Embeds the recruiter's query, searches the vector store scoped to "
        "the provided candidate IDs, and returns the top-k most similar "
        "resume chunks. The LLM is **not** called here — this is pure retrieval."
    ),
    tags=["Retrieval"],
)
def retrieve_chunks(
    body: RetrievalRequest,
    db: Session = Depends(get_db),
) -> RetrievalResponse:
    """
    **Request body**

    - `query` – recruiter's natural-language question (required, non-empty)
    - `candidate_ids` – list of candidate UUIDs to search (required, non-empty)
    - `k` – how many chunks to return, default 5, max 50

    **Response**

    - `query` – echoed back for traceability
    - `total` – number of chunks returned
    - `chunks` – ranked list of resume chunks with content + metadata
    """
    logger.info(
        f"POST /api/retrieve | query='{body.query[:80]}' | "
        f"candidates={len(body.candidate_ids)} | k={body.k}"
    )

    try:
        documents = RetrievalService.retrieve(
            db=db,
            query=body.query,
            candidate_ids=body.candidate_ids,
            k=body.k,
        )
    except Exception:
        logger.exception("POST /api/retrieve: unexpected error during retrieval.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during retrieval. Please try again.",
        )

    chunks = [
        RetrievedChunk(
            content=doc.page_content,
            metadata=doc.metadata,
        )
        for doc in documents
    ]

    return RetrievalResponse(
        query=body.query,
        total=len(chunks),
        chunks=chunks,
    )
