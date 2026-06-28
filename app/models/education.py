# models/education.py

from sqlalchemy import (
    Column,
    Integer,
    String,
    ForeignKey
)

from app.db.base import Base


class Education(Base):
    __tablename__ = "education"

    id = Column(Integer, primary_key=True)

    candidate_id = Column(
        String(255),
        ForeignKey("EmployeeProfile.id")
    )

    degree = Column(String(255))
    institution = Column(String(255))