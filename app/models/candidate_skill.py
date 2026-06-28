# models/candidate_skill.py

from sqlalchemy import (
    Column,
    Integer,
    String,
    ForeignKey
)

from app.db.base import Base


class CandidateSkill(Base):
    __tablename__ = "candidate_skills"

    id = Column(Integer, primary_key=True)

    candidate_id = Column(
        String(255),
        ForeignKey("EmployeeProfile.id")
    )

    skill = Column(
        String(255),
        nullable=False
    ) 