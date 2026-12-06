from datetime import datetime, timedelta, timezone
from app.db.database import Base, SessionLocal, engine
from app.db.models import Application, Candidate, Interview, Job


def seed_data():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()

    try:
        if db.query(Job).count() > 0:
            print("Database already seeded.")
            return

        job1 = Job(
            title="Backend & AI Engineer",
            department="Engineering",
            location="Hybrid",
            description="Build AI agents, RAG pipelines, and backend APIs for internal tools.",
            requirements="Python, FastAPI, SQL, LLM APIs, RAG, Git",
            status="open",
        )
        job2 = Job(
            title="Data & ML Engineer",
            department="Data",
            location="Remote",
            description="Design data pipelines, evaluate ML/LLM models, and maintain vector indices.",
            requirements="Python, SQL, Embeddings, Evaluation metrics, Docker",
            status="open",
        )
        db.add_all([job1, job2])
        db.flush()

        cand1 = Candidate(
            full_name="Layla Hassan",
            email="layla.hassan@example.com",
            phone="+963-900-111222",
            years_of_experience=3,
            current_role="Python Backend Developer",
            resume_filename="layla_hassan_cv.pdf",
        )
        cand2 = Candidate(
            full_name="Omar Al-Khatib",
            email="omar.khatib@example.com",
            phone="+963-900-333444",
            years_of_experience=1,
            current_role="Junior ML Engineer",
            resume_filename="omar_khatib_cv.pdf",
        )
        db.add_all([cand1, cand2])
        db.flush()

        app1 = Application(
            job_id=job1.id,
            candidate_id=cand1.id,
            status="screening",
            notes="Strong Python and SQL background; reviewing RAG experience.",
        )
        app2 = Application(
            job_id=job2.id,
            candidate_id=cand2.id,
            status="applied",
            notes="Fresh graduate with ML projects.",
        )
        db.add_all([app1, app2])
        db.flush()

        interview1 = Interview(
            application_id=app1.id,
            scheduled_at=datetime.now(timezone.utc) + timedelta(days=2),
            interviewer_name="Tariq Mansour",
            mode="Online",
            status="scheduled",
        )
        db.add(interview1)

        db.commit()
        print("Seeded HR database successfully.")
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    seed_data()