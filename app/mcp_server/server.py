import asyncio
import os
import sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TQDM_DISABLE", "1")

from datetime import datetime
import json
import logging
from typing import Any, Dict, List, Optional
from pathlib import Path

from mcp.server.fastmcp import FastMCP

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.rag.ingest import get_vectorstore
from contextlib import redirect_stdout
# Warm up embeddings model once at startup so tool calls are instant
with redirect_stdout(sys.stderr):
    get_vectorstore()



from app.db.database import SessionLocal
from app.db.models import Job, Candidate, Application, Interview
from app.rag.retriever import build_candidate_job_match_context

logging.basicConfig(
    level=logging.INFO,
    format="[SERVER] %(asctime)s | %(levelname)s | %(message)s",
)


# Create an MCP server
mcp = FastMCP(
    name="HR_AGENT",
    host="127.0.0.1",  # HTTP transports stay local
    port=8050,  # used for SSE and Streamable HTTP
    stateless_http=True,
)

@mcp.tool()
def list_open_jobs():
    """
    List all open jobs in the system.
    """
    db = SessionLocal()
    try:
        jobs = db.query(Job).filter(Job.status == "open").all()
        return [
            {
                "id": job.id,
                "title": job.title,
                "department": job.department,
                "location": job.location,
                "requirements": job.requirements,
                "status": job.status,
            }
            for job in jobs
        ]
    finally:
        db.close()
    
@mcp.tool()
def search_candidates(
    job_id: Optional[int] = None,
    min_experience: int = 0,
    application_status: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Search candidates by minimum years of experience, optional job_id, and optional application status, including their applications."""
    db = SessionLocal()
    try:
        query = db.query(Candidate).filter(Candidate.years_of_experience >= min_experience)

        if job_id is not None or application_status is not None:
            query = query.join(Application, Candidate.id == Application.candidate_id)
            if job_id is not None:
                query = query.filter(Application.job_id == job_id)
            if application_status is not None:
                query = query.filter(Application.status == application_status)

        candidates = query.distinct().all()
        results = []
        for candidate in candidates:
            apps = [
                {
                    "application_id": app.id,
                    "job_id": app.job_id,
                    "status": app.status,
                    "notes": app.notes,
                }
                for app in candidate.applications
                if job_id is None or app.job_id == job_id
            ]
            results.append(
                {
                    "id": candidate.id,
                    "full_name": candidate.full_name,
                    "email": candidate.email,
                    "years_of_experience": candidate.years_of_experience,
                    "current_role": candidate.current_role,
                    "resume_filename": candidate.resume_filename,
                    "applications": apps,
                }
            )
        return results
    finally:
        db.close()

@mcp.tool()
async def evaluate_candidate_for_job(candidate_id: int, job_id: int) -> str:
    """Retrieve job requirements, candidate profile, and relevant resume chunks via RAG to evaluate fit."""
    
    try:
        with redirect_stdout(sys.stderr):
            result = await asyncio.to_thread(
                build_candidate_job_match_context,
                candidate_id=candidate_id,
                job_id=job_id,
            )
        return json.dumps(result, ensure_ascii=False)
    finally:
        pass
@mcp.tool()
def update_application_status(
    application_id: int,
    new_status: str,
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    """Update the status and optional review notes of a job application."""
    allowed_statuses = {"applied", "screening", "interview_scheduled", "rejected", "hired"}
    if new_status not in allowed_statuses:
        return {
            "error": f"Invalid status '{new_status}'. Allowed values: {sorted(allowed_statuses)}"
        }

    db = SessionLocal()
    try:
        application = db.query(Application).filter(Application.id == application_id).first()
        if not application:
            return {"error": f"Application with ID {application_id} not found."}

        application.status = new_status
        if notes:
            existing = f"{application.notes}\n" if application.notes else ""
            application.notes = f"{existing}{notes}".strip()

        db.commit()
        db.refresh(application)
        return {
            "application_id": application.id,
            "candidate_id": application.candidate_id,
            "job_id": application.job_id,
            "new_status": application.status,
            "notes": application.notes,
        }
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@mcp.tool()
def schedule_interview(
    application_id: int,
    scheduled_at_iso: str,
    interviewer_name: str,
    mode: str = "Online",
) -> Dict[str, Any]:
    """Schedule an interview for an application using an ISO-8601 datetime string and mark application as interview_scheduled."""
    try:
        scheduled_dt = datetime.fromisoformat(scheduled_at_iso)
    except ValueError:
        return {
            "error": "Invalid scheduled_at_iso format. Use ISO-8601 such as '2026-12-15T14:00:00'."
        }

    db = SessionLocal()
    try:
        application = db.query(Application).filter(Application.id == application_id).first()
        if not application:
            return {"error": f"Application with ID {application_id} not found."}

        interview = Interview(
            application_id=application.id,
            scheduled_at=scheduled_dt,
            interviewer_name=interviewer_name,
            mode=mode,
            status="scheduled",
        )
        application.status = "interview_scheduled"

        db.add(interview)
        db.commit()
        db.refresh(interview)

        return {
            "interview_id": interview.id,
            "application_id": application.id,
            "scheduled_at": interview.scheduled_at.isoformat(),
            "interviewer_name": interview.interviewer_name,
            "mode": interview.mode,
            "application_status": application.status,
        }
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@mcp.tool()
def draft_candidate_email(candidate_id: int, purpose: str, details: str) -> Dict[str, Any]:
    """Draft a clear, polite email to a candidate without sending it externally."""
    db = SessionLocal()
    try:
        candidate = db.query(Candidate).filter(Candidate.id == candidate_id).first()
        if not candidate:
            return {"error": f"Candidate with ID {candidate_id} not found."}

        subject = f"HR Update - {purpose.title()}"
        body = (
            f"Dear {candidate.full_name},\n\n"
            f"Regarding {purpose}: {details}\n\n"
            f"Best regards,\nHR Team"
        )
        return {
            "candidate_id": candidate.id,
            "to": candidate.email,
            "subject": subject,
            "body": body,
            "status": "draft_only",
        }
    finally:
        db.close()

@mcp.tool()
def list_interviews(
    application_id: Optional[int] = None,
    candidate_id: Optional[int] = None,
    status: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """List scheduled/completed/cancelled interviews with candidate and job details."""
    db = SessionLocal()
    try:
        query = (
            db.query(Interview, Application, Candidate, Job)
            .join(Application, Interview.application_id == Application.id)
            .join(Candidate, Application.candidate_id == Candidate.id)
            .join(Job, Application.job_id == Job.id)
        )

        if application_id is not None:
            query = query.filter(Interview.application_id == application_id)
        if candidate_id is not None:
            query = query.filter(Candidate.id == candidate_id)
        if status is not None:
            query = query.filter(Interview.status == status)

        rows = query.order_by(Interview.scheduled_at.asc()).all()
        return [
            {
                "interview_id": interview.id,
                "application_id": app.id,
                "candidate_id": candidate.id,
                "candidate_name": candidate.full_name,
                "job_id": job.id,
                "job_title": job.title,
                "interviewer_name": interview.interviewer_name,
                "scheduled_at": interview.scheduled_at.isoformat(),
                "mode": interview.mode,
                "status": interview.status,
                "feedback": interview.feedback,
            }
            for interview, app, candidate, job in rows
        ]
    finally:
        db.close()

# Run the server
if __name__ == "__main__":
    transport = sys.argv[1] if len(sys.argv) > 1 else "stdio"
    if transport == "stdio":
        print("Running server with stdio transport", file=sys.stderr)
        mcp.run(transport="stdio")
    elif transport == "sse":
        print("Running server with SSE transport")
        mcp.run(transport="sse")
    elif transport == "streamable-http":
        print("Running server with Streamable HTTP transport")
        mcp.run(transport="streamable-http")
    else:
        raise ValueError(f"Unknown transport: {transport}")