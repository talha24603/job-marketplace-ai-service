# models/employee_profile.py

from sqlalchemy import Column, String, Text

from app.db.base import Base


class EmployeeProfile(Base):
    __tablename__ = "EmployeeProfile"

    id = Column(String(255), primary_key=True)
    name = Column(Text, nullable=False)
    email = Column(Text, nullable=False)
    phone = Column(Text, nullable=True)
    skills = Column(Text, nullable=True)
    education = Column(Text, nullable=True)
    linkedin = Column(Text, nullable=True)
    github = Column(Text, nullable=True)
    profilePicUrl = Column(Text, nullable=True)
    resumeUrl = Column(Text, nullable=True)
    userId = Column(Text, nullable=False)

