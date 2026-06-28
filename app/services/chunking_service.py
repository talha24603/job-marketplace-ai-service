from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.schemas.resume import ResumeParsedOutput


class ChunkingService:

    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ]
        )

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
        chunks = self.text_splitter.split_text(text)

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