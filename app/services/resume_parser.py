from pydantic import ValidationError

from app.services.llm_service import GroqLLMService
from app.schemas.resume import ResumeParsedOutput
from app.services.skill_normalizing_service import SkillNormalizer


class ResumeParserService:

    @staticmethod
    def parse_resume(
        resume_text: str
    ) -> ResumeParsedOutput:

        raw_data = GroqLLMService.parse_resume(
            resume_text
        )

        # LLM returns skills as [{"name": "Python"}, ...].
        # Extract name strings, normalize them, then put them back as dicts.
        raw_skills = raw_data.get("skills", [])
        skill_names = [
            s["name"] if isinstance(s, dict) else s
            for s in raw_skills
        ]
        normalized_names = SkillNormalizer.normalize(skill_names)
        raw_data["skills"] = [{"name": name} for name in normalized_names]

        try:
            return ResumeParsedOutput.model_validate(
                raw_data
            )

        except ValidationError as e:
            raise ValueError(
                f"Resume validation failed: {e}"
            )