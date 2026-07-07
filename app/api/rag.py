"""
api/rag.py
-----------
POST /rag/query

Accepts a recruiter question + candidate IDs, runs the full RAG pipeline
(retrieval + Groq generation), and returns the answer with source references.
"""
import logging

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.rag import RAGRequest, RAGResponse, SourceReference
from app.services.recruiter_rag_service import RecruiterRAGService

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/query",
    response_model=RAGResponse,
    summary="Ask a recruiter question about selected applicants",
    description=(
        "Retrieves the most relevant resume chunks for the provided candidate IDs, "
        "builds a grounded prompt, and sends it to Groq. "
        "Returns the LLM answer together with the source chunks it was based on."
    ),
    tags=["RAG"],
)
def rag_query(
    body: RAGRequest,
    db: Session = Depends(get_db),
) -> RAGResponse:
    """
    **Request body**

    - `question` – recruiter's natural-language question (required)
    - `candidate_ids` – list of candidate UUIDs to search (required, non-empty)
    - `k` – number of chunks to retrieve before sending to the LLM (default 5)

    **Response**

    - `answer` – LLM-generated answer grounded in the retrieved resume chunks
    - `sources` – deduplicated list of `{candidate_id, section}` references
    """
    logger.info(
        f"POST /rag/query | question='{body.question[:80]}' | "
        f"candidates={len(body.candidate_ids)} | k={body.k}"
    )

    result = RecruiterRAGService.answer_question(
        db=db,
        question=body.question,
        candidate_ids=body.candidate_ids,
        k=body.k,
    )

    sources = [
        SourceReference(
            candidate_id=s.get("candidate_id"),
            section=s.get("section"),
        )
        for s in result.get("sources", [])
    ]

    return RAGResponse(
        answer=result["answer"],
        sources=sources,
    )
