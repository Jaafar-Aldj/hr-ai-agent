from functools import lru_cache
from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from app.config import CHROMA_DIR, EMBEDDING_MODEL, RESUMES_DIR
from app.db.database import SessionLocal
from app.db.models import Candidate

COLLECTION_NAME = "candidate_resumes"


@lru_cache(maxsize=1)
def get_embedding_function() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"local_files_only": True},
    )


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
        persist_directory=str(CHROMA_DIR),
    )


def extract_text_from_pdf(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


def ingest_all_resumes() -> int:
    db = SessionLocal()
    vectorstore = get_vectorstore()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    total_chunks = 0
    try:
        candidates = db.query(Candidate).filter(Candidate.resume_filename.isnot(None)).all()
        for candidate in candidates:
            pdf_path = RESUMES_DIR / candidate.resume_filename
            if not pdf_path.exists():
                print(f"[WARNING] Missing resume file for {candidate.full_name}: {pdf_path}")
                continue

            raw_text = extract_text_from_pdf(pdf_path)
            if not raw_text:
                print(f"[WARNING] Empty text extracted from {pdf_path}")
                continue

            # حذف المقاطع السابقة لنفس المرشح لمنع التكرار عند إعادة الفهرسة
            vectorstore.delete(where={"candidate_id": candidate.id})

            chunks = splitter.split_text(raw_text)
            metadatas = [
                {
                    "candidate_id": candidate.id,
                    "candidate_name": candidate.full_name,
                    "filename": candidate.resume_filename,
                    "chunk_index": idx,
                }
                for idx in range(len(chunks))
            ]
            ids = [f"cand_{candidate.id}_chunk_{idx}" for idx in range(len(chunks))]

            vectorstore.add_texts(texts=chunks, metadatas=metadatas, ids=ids)
            total_chunks += len(chunks)
            print(f"Indexed {len(chunks)} chunks for {candidate.full_name} (ID={candidate.id})")

        return total_chunks
    finally:
        db.close()

def ingest_candidate_resume(candidate_id: int) -> int:
    """Extract text from a single candidate's PDF resume and index its chunks in ChromaDB."""
    db = SessionLocal()
    vectorstore = get_vectorstore()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    try:
        candidate = db.query(Candidate).filter(Candidate.id == candidate_id).first()
        if not candidate or not candidate.resume_filename:
            return 0

        pdf_path = RESUMES_DIR / candidate.resume_filename
        if not pdf_path.exists():
            return 0

        raw_text = extract_text_from_pdf(pdf_path)
        if not raw_text:
            return 0

        vectorstore.delete(where={"candidate_id": candidate.id})

        chunks = splitter.split_text(raw_text)
        metadatas = [
            {
                "candidate_id": candidate.id,
                "candidate_name": candidate.full_name,
                "filename": candidate.resume_filename,
                "chunk_index": idx,
            }
            for idx in range(len(chunks))
        ]
        ids = [f"cand_{candidate.id}_chunk_{idx}" for idx in range(len(chunks))]

        vectorstore.add_texts(texts=chunks, metadatas=metadatas, ids=ids)
        return len(chunks)
    finally:
        db.close()


if __name__ == "__main__":
    count = ingest_all_resumes()
    print(f"Total indexed chunks: {count}")