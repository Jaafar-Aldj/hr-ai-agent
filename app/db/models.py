from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship
from app.db.database import Base


def utc_now():
    return datetime.now(timezone.utc)


class Job(Base):
    __tablename__ = "jobs"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(150), nullable=False)
    department = Column(String(100), nullable=False)
    location = Column(String(100), default="Remote")
    description = Column(Text, nullable=False)
    requirements = Column(Text, nullable=False)
    status = Column(String(30), default="open")  # open, closed
    created_at = Column(DateTime, default=utc_now)

    applications = relationship("Application", back_populates="job", cascade="all, delete-orphan")


class Candidate(Base):
    __tablename__ = "candidates"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(150), nullable=False)
    email = Column(String(150), unique=True, nullable=False, index=True)
    phone = Column(String(50), nullable=True)
    years_of_experience = Column(Integer, default=0)
    current_role = Column(String(150), nullable=True)
    resume_filename = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=utc_now)

    applications = relationship("Application", back_populates="candidate", cascade="all, delete-orphan")


class Application(Base):
    __tablename__ = "applications"

    id = Column(Integer, primary_key=True, index=True)
    job_id = Column(Integer, ForeignKey("jobs.id"), nullable=False)
    candidate_id = Column(Integer, ForeignKey("candidates.id"), nullable=False)
    status = Column(String(40), default="applied")  # applied, screening, interview_scheduled, rejected, hired
    notes = Column(Text, nullable=True)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now)

    job = relationship("Job", back_populates="applications")
    candidate = relationship("Candidate", back_populates="applications")
    interviews = relationship("Interview", back_populates="application", cascade="all, delete-orphan")


class Interview(Base):
    __tablename__ = "interviews"

    id = Column(Integer, primary_key=True, index=True)
    application_id = Column(Integer, ForeignKey("applications.id"), nullable=False)
    scheduled_at = Column(DateTime, nullable=False)
    interviewer_name = Column(String(150), nullable=False)
    mode = Column(String(50), default="Online")  # Online, Onsite
    status = Column(String(30), default="scheduled")  # scheduled, completed, cancelled
    feedback = Column(Text, nullable=True)

    application = relationship("Application", back_populates="interviews")