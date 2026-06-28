from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.db.session import engine
from app.db.base import Base
from app.api.resume import router as resume_router

# Import all models to ensure they are registered on Base.metadata before creation
from app.models.employee_profile import EmployeeProfile
from app.models.resume import Resume
from app.models.candidate_skill import CandidateSkill
from app.models.education import Education
from app.models.experience import Experience
from app.models.resume_chunk import ResumeChunk

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create tables if they do not exist
    Base.metadata.create_all(bind=engine)
    yield

app = FastAPI(lifespan=lifespan)

app.include_router(
    resume_router,
    prefix="/api"
)