from datetime import datetime, timezone
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.database import Base
from app.db.models import Application, Candidate, Interview, Job
from app.mcp_server import server as mcp_server


@pytest.fixture
def temp_db_session(monkeypatch, tmp_path):
    db_path = tmp_path / "test_hr.db"
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    monkeypatch.setattr(mcp_server, "SessionLocal", TestingSessionLocal)

    db = TestingSessionLocal()
    try:
        open_job = Job(
            title="Backend & AI Engineer",
            department="Engineering",
            location="Remote",
            description="Build AI agents and APIs",
            requirements="Python, SQL, RAG",
            status="open",
        )
        closed_job = Job(
            title="Legacy DBA",
            department="IT",
            location="Onsite",
            description="Maintain old DB",
            requirements="Oracle",
            status="closed",
        )
        db.add_all([open_job, closed_job])
        db.flush()

        cand1 = Candidate(
            full_name="Layla Hassan",
            email="layla@example.com",
            years_of_experience=3,
            current_role="Backend Developer",
            resume_filename="layla.pdf",
        )
        cand2 = Candidate(
            full_name="Omar Al-Khatib",
            email="omar@example.com",
            years_of_experience=1,
            current_role="Junior ML Engineer",
            resume_filename="omar.pdf",
        )
        db.add_all([cand1, cand2])
        db.flush()

        app1 = Application(
            job_id=open_job.id,
            candidate_id=cand1.id,
            status="screening",
            notes="Initial note",
        )
        app2 = Application(
            job_id=open_job.id,
            candidate_id=cand2.id,
            status="applied",
            notes="Junior applicant",
        )
        db.add_all([app1, app2])
        db.flush()

        interview1 = Interview(
            application_id=app1.id,
            scheduled_at=datetime(2026, 12, 26, 19, 0, tzinfo=timezone.utc),
            interviewer_name="Tariq Mansour",
            mode="Online",
            status="scheduled",
        )
        db.add(interview1)
        db.commit()

        yield {
            "session_factory": TestingSessionLocal,
            "open_job_id": open_job.id,
            "closed_job_id": closed_job.id,
            "cand1_id": cand1.id,
            "cand2_id": cand2.id,
            "app1_id": app1.id,
            "app2_id": app2.id,
            "interview1_id": interview1.id,
        }
    finally:
        db.close()
        engine.dispose()


def test_list_open_jobs_excludes_closed(temp_db_session):
    jobs = mcp_server.list_open_jobs()
    assert len(jobs) == 1
    assert jobs[0]["id"] == temp_db_session["open_job_id"]
    assert jobs[0]["status"] == "open"


def test_search_candidates_filters(temp_db_session):
    job_id = temp_db_session["open_job_id"]

    experienced = mcp_server.search_candidates(job_id=job_id, min_experience=2)
    assert len(experienced) == 1
    assert experienced[0]["full_name"] == "Layla Hassan"

    screening = mcp_server.search_candidates(job_id=job_id, application_status="screening")
    assert len(screening) == 1
    assert screening[0]["id"] == temp_db_session["cand1_id"]


def test_list_interviews_with_filters(temp_db_session):
    interviews = mcp_server.list_interviews(candidate_id=temp_db_session["cand1_id"])
    assert len(interviews) == 1
    assert interviews[0]["candidate_name"] == "Layla Hassan"
    assert interviews[0]["job_title"] == "Backend & AI Engineer"
    assert interviews[0]["interviewer_name"] == "Tariq Mansour"


def test_update_application_status_success_and_validation(temp_db_session):
    app_id = temp_db_session["app2_id"]

    updated = mcp_server.update_application_status(
        application_id=app_id,
        new_status="rejected",
        notes="Missing required backend depth",
    )
    assert updated["new_status"] == "rejected"
    assert "Missing required backend depth" in updated["notes"]

    invalid = mcp_server.update_application_status(
        application_id=app_id,
        new_status="not_a_real_status",
    )
    assert "error" in invalid


def test_schedule_interview_updates_app_status(temp_db_session):
    app_id = temp_db_session["app2_id"]

    res = mcp_server.schedule_interview(
        application_id=app_id,
        scheduled_at_iso="2026-12-28T15:30:00",
        interviewer_name="Adnan Al-Ward",
        mode="Online",
    )
    assert res["application_id"] == app_id
    assert res["application_status"] == "interview_scheduled"
    assert res["interviewer_name"] == "Adnan Al-Ward"


def test_draft_candidate_email_is_draft_only(temp_db_session):
    draft = mcp_server.draft_candidate_email(
        candidate_id=temp_db_session["cand1_id"],
        purpose="interview invitation",
        details="Scheduled for Dec 26 at 19:00 UTC.",
    )
    assert draft["status"] == "draft_only"
    assert draft["to"] == "layla@example.com"