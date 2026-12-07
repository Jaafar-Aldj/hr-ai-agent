from fpdf import FPDF
from app.config import RESUMES_DIR

SAMPLE_CVS = {
    "layla_hassan_cv.pdf": """Layla Hassan
Email: layla.hassan@example.com | Role: Python Backend Developer | Experience: 3 Years

SUMMARY
Backend Engineer specializing in Python, FastAPI, PostgreSQL, and building production REST APIs.

TECHNICAL SKILLS
- Languages: Python, SQL, Bash
- Frameworks: FastAPI, Django, SQLAlchemy
- Databases: PostgreSQL, SQLite, Redis
- AI & Tools: Basic LangChain, Vector Search concepts, Git, Docker

EXPERIENCE
Backend Developer | TechFlow Solutions (2023 - Present)
- Designed and deployed scalable FastAPI microservices handling 50k daily requests.
- Optimized SQL queries and database indexing, reducing API latency by 35%.
- Built an internal document Q&A prototype using embeddings and cosine similarity.

EDUCATION
B.Sc. in Informatics Engineering
""",
    "omar_khatib_cv.pdf": """Omar Al-Khatib
Email: omar.khatib@example.com | Role: Junior ML Engineer | Experience: 1 Year

SUMMARY
Informatics Engineering graduate with strong academic and practical background in Machine Learning, Deep Learning, and NLP evaluation.

TECHNICAL SKILLS
- Languages: Python, SQL, C++
- ML/DL: PyTorch, Scikit-Learn, HuggingFace Transformers, Embeddings
- Evaluation & MLOps: Model Evaluation Metrics (F1, MRR, NDCG), Docker, Git

EXPERIENCE
Junior ML Engineer | DataPulse Labs (2025 - Present)
- Built text classification and semantic search pipelines using sentence-transformers.
- Created automated evaluation benchmarks for retrieval precision and hallucination detection.
- Familiar with SQL data extraction, though limited production backend API experience.

EDUCATION
B.Sc. in Informatics Engineering
""",
}


def generate_sample_pdfs():
    for filename, content in SAMPLE_CVS.items():
        filepath = RESUMES_DIR / filename
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        for line in content.strip().split("\n"):
            pdf.cell(0, 7, text=line, new_x="LMARGIN", new_y="NEXT")
        pdf.output(str(filepath))
        print(f"Generated: {filepath}")


if __name__ == "__main__":
    generate_sample_pdfs()