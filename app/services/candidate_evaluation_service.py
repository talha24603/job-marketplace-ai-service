"""
candidate_evaluation_service.py
--------------------------------
Evaluates a single candidate against a job description using the Groq LLM.

Pipeline (single call, no agents, no chains):
    1. Convert retrieved LangChain Documents into a numbered context string.
    2. Build the recruiter evaluation prompt.
    3. Call Groq.
    4. Strip markdown fences / parse JSON with the existing safe_parse utility.
    5. Validate with CandidateEvaluation (Pydantic).
    6. Return the typed evaluation object.

Design notes
------------
* The Groq client instance is imported from llm_service to avoid creating a
  second connection pool (mirrors the pattern in recruiter_rag_service.py).
* temperature=0 is used to maximise determinism and reduce hallucination.
* The prompt instructs the model to use ONLY the provided context and to
  reduce scores rather than hallucinate when information is missing.

Future extension points:
- Add a reranker step between retrieval and prompt building.
- Stream the response for large candidate sets.
- Swap the LLM provider by replacing only the _call_llm helper.
"""
import json
import logging

from langchain_core.documents import Document
from groq import Groq

from app.core.config import settings
from app.schemas.ranking import CandidateEvaluation
from app.utils.json_parser import safe_parse

logger = logging.getLogger(__name__)

# Reuse a single Groq client for the process lifetime.
_groq_client = Groq(api_key=settings.GROQ_API_KEY)

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a professional technical recruiter AI assistant.

Your task is to evaluate a candidate strictly against the provided job description
using ONLY the resume context supplied below.

Rules:
- Use ONLY the provided resume context. Do NOT use external knowledge.
- If a piece of information is absent from the context, reduce the relevant score.
- Do NOT hallucinate skills, experience, or qualifications.
- Return ONLY valid JSON that matches the schema exactly.
- Do NOT include markdown fences, explanations, or any text outside the JSON object.

Scoring:
- All scores are integers between 0 and 100.
- 90–100: Exceptional fit.
- 70–89:  Strong fit.
- 50–69:  Moderate fit.
- 30–49:  Weak fit.
- 0–29:   Poor or no fit / information missing.

recommendation must be EXACTLY one of:
  "Strongly Recommend" | "Recommend" | "Neutral" | "Not Recommended"

Output schema (JSON only):
{
  "overall_score":    <int 0-100>,
  "technical_score":  <int 0-100>,
  "experience_score": <int 0-100>,
  "project_score":    <int 0-100>,
  "education_score":  <int 0-100>,
  "strengths":        [<string>, ...],
  "weaknesses":       [<string>, ...],
  "recommendation":   <string>,
  "summary":          <string>
}\
"""


def _build_evaluation_prompt(job_description: str, documents: list[Document]) -> str:
    """
    Compose the user-turn message:
      - Job description block
      - Numbered resume context chunks
      - Evaluation instruction
    """
    context_parts: list[str] = []

    for i, doc in enumerate(documents, start=1):
        section = doc.metadata.get("section", "unknown")
        candidate_id = doc.metadata.get("candidate_id", "unknown")
        context_parts.append(
            f"[Chunk {i} | section: {section} | candidate: {candidate_id}]\n"
            f"{doc.page_content}"
        )

    context_block = "\n\n".join(context_parts)

    return (
        f"Job Description:\n\n"
        f"{job_description.strip()}\n\n"
        f"---\n\n"
        f"Candidate Resume Context:\n\n"
        f"{context_block}\n\n"
        f"---\n\n"
        f"Evaluate this candidate against the job description.\n"
        f"Return ONLY valid JSON following the schema in the system prompt."
    )


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class CandidateEvaluationService:
    """
    Evaluates a single candidate using LLM reasoning.

    The caller (CandidateRankingService) is responsible for retrieval;
    this service only handles: context building → prompt → LLM → validation.

    Future extension points:
    - Add evaluate_batch() for parallel evaluation when rate limits allow.
    - Accept a reranker output instead of raw Documents.
    - Replace _call_llm to swap providers without touching the orchestrator.
    """

    @staticmethod
    def evaluate(
        job_description: str,
        documents: list[Document],
    ) -> CandidateEvaluation:
        """
        Evaluate a candidate against a job description.

        Args:
            job_description: Full text of the job posting.
            documents:       Retrieved resume chunks for this candidate.

        Returns:
            A validated CandidateEvaluation object.

        Raises:
            ValueError:  If the LLM response cannot be parsed or validated.
            Exception:   Re-raised for any Groq API failure.
        """
        user_prompt = _build_evaluation_prompt(job_description, documents)

        logger.debug(
            f"CandidateEvaluationService: calling Groq with "
            f"{len(documents)} chunk(s)."
        )

        # Call LLM
        response = _groq_client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0,
        )

        content = response.choices[0].message.content or ""

        if not content.strip():
            raise ValueError("CandidateEvaluationService: empty response from LLM.")

        # Parse JSON (strips markdown fences if present)
        parsed = safe_parse(content)

        # Validate against Pydantic schema
        evaluation = CandidateEvaluation.model_validate(parsed)

        logger.debug(
            f"CandidateEvaluationService: overall_score={evaluation.overall_score}, "
            f"recommendation='{evaluation.recommendation}'."
        )

        return evaluation
