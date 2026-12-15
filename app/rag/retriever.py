import logging
from typing import Any, Dict, List, Optional
from app.db.database import SessionLocal
from app.db.models import Candidate, Job
from app.rag.ingest import get_vectorstore


def search_resumes(
    query: str,
    top_k: int = 4,
    candidate_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    vectorstore = get_vectorstore()
    search_filter = {"candidate_id": candidate_id} if candidate_id is not None else None

    results = vectorstore.similarity_search_with_relevance_scores(
        query=query,
        k=top_k,
        filter=search_filter,
    )
    logging.info(f"Semantic search for query '{query}' returned {len(results)} results.")

    formatted = []
    for doc, score in results:
        formatted.append(
            {
                "candidate_id": doc.metadata.get("candidate_id"),
                "candidate_name": doc.metadata.get("candidate_name"),
                "filename": doc.metadata.get("filename"),
                "relevance_score": round(float(score), 4),
                "content": doc.page_content,
            }
        )
    return formatted


def build_candidate_job_match_context(candidate_id: int, job_id: int) -> Dict[str, Any]:
    db = SessionLocal()
    try:
        logging.info(f"Building candidate-job match context for candidate {candidate_id} and job {job_id}")
        candidate = db.query(Candidate).filter(Candidate.id == candidate_id).first()
        job = db.query(Job).filter(Job.id == job_id).first()

        if not candidate:
            logging.warning(f"Candidate with ID {candidate_id} not found.")
            return {"error": f"Candidate with ID {candidate_id} not found."}
        if not job:
            logging.warning(f"Job with ID {job_id} not found.")
            return {"error": f"Job with ID {job_id} not found."}

        search_query = f"{job.title}. {job.description}. Requirements: {job.requirements}"
        matched_chunks = search_resumes(query=search_query, top_k=5, candidate_id=candidate_id)
        logging.info(f"Retrieved {len(matched_chunks)} resume chunks for candidate {candidate_id} and job {job_id}")

        return {
            "job": {
                "id": job.id,
                "title": job.title,
                "department": job.department,
                "description": job.description,
                "requirements": job.requirements,
            },
            "candidate": {
                "id": candidate.id,
                "full_name": candidate.full_name,
                "email": candidate.email,
                "years_of_experience": candidate.years_of_experience,
                "current_role": candidate.current_role,
            },
            "retrieved_resume_evidence": matched_chunks,
        }
    finally:
        db.close()


if __name__ == "__main__":
    # اختبار سريع للبحث والمقارنة
    print("--- Semantic Search: FastAPI and SQL ---")
    hits = search_resumes("FastAPI and SQL optimization", top_k=2)
    for h in hits:
        print(f"[{h['candidate_name']} | score={h['relevance_score']}]: {h['content'][:100]}...")

    print("\n--- Candidate vs Job Context (Candidate 1 vs Job 1) ---")
    ctx = build_candidate_job_match_context(candidate_id=1, job_id=1)
    print(f"Job: {ctx['job']['title']} | Candidate: {ctx['candidate']['full_name']}")
    print(f"Evidence chunks retrieved: {len(ctx['retrieved_resume_evidence'])}")