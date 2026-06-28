import uuid
from sqlalchemy.orm import Session

from app.models.employee_profile import EmployeeProfile
from app.models.resume import Resume, IndexingStatus
from app.models.candidate_skill import CandidateSkill
from app.models.education import Education
from app.models.experience import Experience
from app.models.resume_chunk import ResumeChunk


class ResumeRepository:

    @staticmethod
    def delete_candidate_resume_data(db: Session, candidate_id: str) -> None:
        """Delete all previous resume-related data for a candidate before a re-upload."""
        # Find all resume IDs for this candidate
        resume_ids = [
            r.id for r in db.query(Resume.id).filter(Resume.candidate_id == candidate_id).all()
        ]

        if resume_ids:
            # Delete resume chunks (also covered by CASCADE, but explicit is safer)
            db.query(ResumeChunk).filter(ResumeChunk.resume_id.in_(resume_ids)).delete(synchronize_session=False)
            # Delete the resumes themselves
            db.query(Resume).filter(Resume.id.in_(resume_ids)).delete(synchronize_session=False)

        # Delete parsed skills, education, and experience linked to this candidate
        db.query(CandidateSkill).filter(CandidateSkill.candidate_id == candidate_id).delete(synchronize_session=False)
        db.query(Education).filter(Education.candidate_id == candidate_id).delete(synchronize_session=False)
        db.query(Experience).filter(Experience.candidate_id == candidate_id).delete(synchronize_session=False)

        db.flush()

    @staticmethod
    def save_resume(
        db: Session,
        candidate_id: str,
        parsed_resume,
        raw_text: str
    ) -> Resume:
        # Ensure EmployeeProfile exists to satisfy foreign key constraints.
        # We query by both primary key id and userId column.
        employee = db.query(EmployeeProfile).filter(
            (EmployeeProfile.id == candidate_id) | (EmployeeProfile.userId == candidate_id)
        ).first()

        # Delete all previous resume data for this candidate before saving the new upload
        resolved_candidate_id_for_delete = employee.id if employee else None
        if resolved_candidate_id_for_delete:
            ResumeRepository.delete_candidate_resume_data(db, resolved_candidate_id_for_delete)

        if not employee:
            resolved_id = str(uuid.uuid4())
            name = getattr(parsed_resume, 'name', None) or "Unknown Candidate"
            email = getattr(parsed_resume, 'email', None) or "unknown@example.com"
            phone = getattr(parsed_resume, 'phone', None)

            # Form a basic skills string if possible, or leave it empty
            skills_list = getattr(parsed_resume, 'skills', [])
            if skills_list and hasattr(skills_list[0], 'name'):
                skills_str = ", ".join(s.name for s in skills_list) if skills_list else None
            else:
                skills_str = ", ".join(skills_list) if skills_list else None

            # Form a basic education string if possible
            edu_str = None
            if getattr(parsed_resume, 'education', None) and len(parsed_resume.education) > 0:
                edu_str = parsed_resume.education[0].degree or parsed_resume.education[0].institution

            employee = EmployeeProfile(
                id=resolved_id,
                name=name,
                email=email,
                phone=phone,
                skills=skills_str,
                education=edu_str,
                userId=candidate_id
            )
            db.add(employee)
            db.flush()
        else:
            resolved_id = employee.id

        resume = Resume(
            candidate_id=resolved_id,
            raw_text=raw_text,
            parsed_data=parsed_resume.model_dump(),
            indexing_status=IndexingStatus.PENDING,
            is_active=True
        )

        db.add(resume)
        db.flush()

        # Skills
        for skill in parsed_resume.skills:
            skill_name = skill.name if hasattr(skill, 'name') else skill
            db.add(
                CandidateSkill(
                    candidate_id=resolved_id,
                    skill=skill_name
                )
            )

        # Education
        for edu in parsed_resume.education:
            db.add(
                Education(
                    candidate_id=resolved_id,
                    degree=edu.degree,
                    institution=edu.institution
                )
            )

        # Experience
        for exp in parsed_resume.experience:
            db.add(
                Experience(
                    candidate_id=resolved_id,
                    company=exp.company,
                    position=exp.job_title,
                    description=exp.description
                )
            )

        db.commit()
        db.refresh(resume)

        return resume

    @staticmethod
    def get_resume_by_id(db: Session, resume_id: int) -> Resume | None:
        return db.query(Resume).filter(Resume.id == resume_id).first()

    @staticmethod
    def update_resume_status(db: Session, resume_id: int, status: str) -> None:
        db.query(Resume).filter(Resume.id == resume_id).update(
            {"indexing_status": status}
        )
        db.commit()

    @staticmethod
    def save_resume_chunks(
        db: Session,
        resume_id: int,
        chunks: list,
        embeddings: list[list[float]] | None = None,
    ) -> None:
        # Delete existing chunks for this resume to avoid duplicates if re-indexed
        db.query(ResumeChunk).filter(ResumeChunk.resume_id == resume_id).delete()

        # Add new chunks, attaching the embedding vector when available
        for i, chunk in enumerate(chunks):
            embedding_vector = embeddings[i] if embeddings and i < len(embeddings) else None
            db.add(
                ResumeChunk(
                    resume_id=resume_id,
                    content=chunk.page_content,
                    meta_data=chunk.metadata,
                    embedding=embedding_vector,
                )
            )
        db.commit()
