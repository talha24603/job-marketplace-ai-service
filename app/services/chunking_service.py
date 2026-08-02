from app.utils.document import Document
from app.schemas.resume import ResumeParsedOutput

# Separator priority for recursive splitting (mirrors LangChain's default).
_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
_CHUNK_SIZE = 800
_CHUNK_OVERLAP = 150


def _split_text(text: str) -> list[str]:
    """
    Recursively split `text` into chunks of at most `_CHUNK_SIZE` characters,
    with `_CHUNK_OVERLAP` characters of overlap between adjacent chunks.

    Tries each separator in `_SEPARATORS` in order; falls back to the next
    separator when the current one produces pieces that are still too large.
    """
    def _split(txt: str, separators: list[str]) -> list[str]:
        sep = separators[0]
        rest = separators[1:]

        parts = txt.split(sep) if sep else list(txt)
        chunks: list[str] = []
        current = ""

        for part in parts:
            piece = (current + sep + part) if current else part
            if len(piece) <= _CHUNK_SIZE:
                current = piece
            else:
                if current:
                    chunks.append(current)
                # If the part itself is too large and we have more separators, recurse.
                if len(part) > _CHUNK_SIZE and rest:
                    chunks.extend(_split(part, rest))
                    current = ""
                else:
                    current = part

        if current:
            chunks.append(current)

        return chunks

    raw = _split(text, _SEPARATORS)

    # Apply overlap: each chunk starts with the tail of the previous one.
    if len(raw) <= 1 or _CHUNK_OVERLAP == 0:
        return raw

    overlapped: list[str] = [raw[0]]
    for chunk in raw[1:]:
        tail = overlapped[-1][-_CHUNK_OVERLAP:]
        overlapped.append(tail + chunk if tail else chunk)

    return overlapped


class ChunkingService:

    def __init__(self):
        pass  # no external splitter needed

    def _split_if_needed(
        self,
        text: str,
        metadata: dict
    ) -> list[Document]:

        if not text.strip():
            return []

        # Small enough → keep as one chunk
        if len(text) <= 800:
            return [
                Document(
                    page_content=text,
                    metadata=metadata
                )
            ]

        # Too large → split it
        chunks = _split_text(text)

        return [
            Document(
                page_content=chunk,
                metadata=metadata
            )
            for chunk in chunks
        ]

    def chunk_resume(
        self,
        resume: ResumeParsedOutput
    ) -> list[Document]:

        documents = []

        # --------------------
        # Summary
        # --------------------
        if resume.summary:
            documents.extend(
                self._split_if_needed(
                    resume.summary,
                    {
                        "section": "summary"
                    }
                )
            )

        # --------------------
        # Skills
        # --------------------
        if resume.skills:
            skills_text = "\n".join(
                skill.name
                for skill in resume.skills
            )

            documents.extend(
                self._split_if_needed(
                    skills_text,
                    {
                        "section": "skills"
                    }
                )
            )

        # --------------------
        # Experience
        # --------------------
        for index, exp in enumerate(resume.experience):

            text = f"""
Company: {exp.company}

Role: {exp.job_title}

Duration: {exp.start_date} - {exp.end_date}

Description:
{exp.description}
"""

            documents.extend(
                self._split_if_needed(
                    text,
                    {
                        "section": "experience",
                        "company": exp.company,
                        "role": exp.job_title,
                        "index": index
                    }
                )
            )

        # --------------------
        # Projects
        # --------------------
        for index, project in enumerate(resume.projects):

            text = f"""
Project: {project.name}

Description:
{project.description}

Technologies:
{", ".join(project.technologies)}
"""

            documents.extend(
                self._split_if_needed(
                    text,
                    {
                        "section": "project",
                        "project": project.name,
                        "index": index
                    }
                )
            )

        # --------------------
        # Education
        # --------------------
        for index, edu in enumerate(resume.education):

            text = f"""
Institution: {edu.institution}

Degree: {edu.degree}

Field: {edu.field_of_study}

Start: {edu.start_date}

End: {edu.end_date}
"""

            documents.extend(
                self._split_if_needed(
                    text,
                    {
                        "section": "education",
                        "institution": edu.institution,
                        "index": index
                    }
                )
            )

        return documents