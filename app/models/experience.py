# models/experience.py

from sqlalchemy import (
    Column,
    Integer,
    String,
    Text,
    ForeignKey
)

from app.db.base import Base


class Experience(Base):
    __tablename__ = "experiences"

    id = Column(Integer, primary_key=True)

    candidate_id = Column(
        String(255),
        ForeignKey("EmployeeProfile.id"),
        nullable=False
    )

    company = Column(String(255))
    position = Column(String(255))
    description = Column(Text)
