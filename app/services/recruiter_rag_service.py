"""
recruiter_rag_service.py
-------------------------
Single-turn RAG pipeline for recruiter queries.

Pipeline:
    1. Call RetrievalService  →  list[Document] (plain Python dataclass)
    2. Early-exit if nothing was retrieved
    3. Build context string from document page_content
    4. Build system + user prompt
    5. Call Groq via the module-level client (same pattern as GroqLLMService)
    6. Return answer + source references

Design notes
------------
* No LangGraph, no chains, no agents — plain Python.
* The Groq client is reused (same singleton as llm_service.py) to avoid
  creating a second connection pool.
* The method signature is kept minimal so conversation memory, streaming,
  reranking, or hybrid search can be layered on later without restructuring.
"""
import logging

from app.utils.document import Document
from sqlalchemy.orm import Session
from groq import Groq

from app.core.config import settings
from app.services.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)

# Reuse a single Groq client for the whole process lifetime.
_groq_client = Groq(api_key=settings.GROQ_API_KEY)

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are an AI recruitment assistant.

Answer ONLY using the provided resume context.

Do not hallucinate.

If the answer cannot be found in the provided context, reply with:
"I couldn't find enough information in the applicants' resumes."

Be concise but informative."""


def _build_user_prompt(question: str, documents: list[Document]) -> str:
    """
    Concatenate retrieved chunks into a numbered context block,
    then append the recruiter's question.
    """
    context_parts = []
    for i, doc in enumerate(documents, start=1):
        candidate_id = doc.metadata.get("candidate_id", "unknown")
        section = doc.metadata.get("section", "unknown")
        context_parts.append(
            f"[Chunk {i} | candidate: {candidate_id} | section: {section}]\n"
            f"{doc.page_content}"
        )

    context_block = "\n\n".join(context_parts)

    return (
        f"Context:\n\n"
        f"{context_block}\n\n"
        f"Question:\n\n"
        f"{question}"
    )


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class RecruiterRAGService:
    """
    Orchestrates the full single-turn RAG pipeline.

    Future extension points (without breaking this interface):
    - Conversation memory  : pass a `history: list[dict]` kwarg and prepend
                             to the messages list before the Groq call.
    - Streaming            : expose an `answer_question_stream()` variant
                             that uses `stream=True` on the Groq call.
    - Reranking            : insert a reranker step between retrieval and
                             prompt building.
    - Hybrid search        : swap/extend RetrievalService with a hybrid
                             retriever without touching this class.
    - LangGraph            : wrap `answer_question` as a node in a graph.
    """

    @staticmethod
    def answer_question(
        db: Session,
        question: str,
        candidate_ids: list[str],
        k: int = 5,
    ) -> dict:
        """
        Run the full RAG pipeline and return the answer plus source references.

        Args:
            db:            Active SQLAlchemy session (passed in from the API
                           layer — this service does not own session lifecycle).
            question:      The recruiter's natural-language question.
            candidate_ids: Candidates whose resumes are in scope.
            k:             Maximum chunks to retrieve.

        Returns:
            {
                "answer":  str,
                "sources": [{"candidate_id": str, "section": str}, ...]
            }

        Never raises — all exceptions are caught and surfaced as error answers.
        """
        # ------------------------------------------------------------------ #
        # Step 1 – Retrieve relevant chunks
        # ------------------------------------------------------------------ #
        try:
            documents: list[Document] = RetrievalService.retrieve(
                db=db,
                query=question,
                candidate_ids=candidate_ids,
                k=k,
            )
        except Exception:
            logger.exception("RecruiterRAGService: retrieval failed.")
            return {
                "answer": "An error occurred while searching the resumes. Please try again.",
                "sources": [],
            }

        # ------------------------------------------------------------------ #
        # Step 2 – Early-exit if no chunks found (skip LLM call)
        # ------------------------------------------------------------------ #
        if not documents:
            logger.info(
                "RecruiterRAGService: no chunks retrieved for "
                f"{len(candidate_ids)} candidate(s) — skipping LLM."
            )
            return {
                "answer": "No relevant information was found for the selected applicants.",
                "sources": [],
            }

        # ------------------------------------------------------------------ #
        # Step 3 – Build prompt
        # ------------------------------------------------------------------ #
        user_prompt = _build_user_prompt(question, documents)

        logger.debug(
            f"RecruiterRAGService: sending {len(documents)} chunk(s) to Groq "
            f"(question='{question[:60]}...')."
        )

        # ------------------------------------------------------------------ #
        # Step 4 – Call Groq
        # ------------------------------------------------------------------ #
        try:
            response = _groq_client.chat.completions.create(
                model=settings.GROQ_MODEL,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=0.2,
            )
            answer = response.choices[0].message.content or ""
        except Exception:
            logger.exception("RecruiterRAGService: Groq call failed.")
            return {
                "answer": "An error occurred while generating the answer. Please try again.",
                "sources": [],
            }

        # ------------------------------------------------------------------ #
        # Step 5 – Build source references from chunk metadata
        # ------------------------------------------------------------------ #
        sources = _extract_sources(documents)

        logger.info(
            f"RecruiterRAGService: answer generated "
            f"({len(documents)} chunks, {len(sources)} sources)."
        )

        return {
            "answer": answer.strip(),
            "sources": sources,
        }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_sources(documents: list[Document]) -> list[dict]:
    """
    Deduplicate and format source references from document metadata.

    Two chunks from the same candidate + section are collapsed into one
    reference to keep the response concise.
    """
    seen: set[tuple] = set()
    sources: list[dict] = []

    for doc in documents:
        candidate_id = doc.metadata.get("candidate_id")
        section = doc.metadata.get("section")
        key = (candidate_id, section)

        if key not in seen:
            seen.add(key)
            sources.append({
                "candidate_id": candidate_id,
                "section": section,
            })

    return sources
