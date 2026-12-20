# 🧑‍💼 HR AI Agent (MCP + RAG + HITL)

A production-oriented HR AI Assistant built with **Model Context Protocol (MCP)**, **Retrieval-Augmented Generation (RAG)**, **SQLite**, and a **Streamlit** web interface featuring **Human-in-the-Loop (HITL)** approval guardrails.

## ✨ Key Features
- **Decoupled MCP Architecture:** Separates tool execution (`server.py` over `stdio`) from LLM orchestration (`client.py` + `orchestrator.py`).
- **Evidence-Driven Candidate Evaluation (RAG):** Indexes PDF resumes into **ChromaDB** using HuggingFace embeddings (`sentence-transformers/all-MiniLM-L6-v2`) and retrieves matching chunks to evaluate candidates strictly against job requirements.
- **Human-in-the-Loop (HITL) Guardrails:** Sensitive state-changing tools (`update_application_status`, `schedule_interview`) pause execution and display an enriched visual approval card in Streamlit before committing any changes to SQLite.
- **Interactive Web Interface:** Chat with the agent, approve/reject sensitive actions, and inspect live SQLite tables (`Jobs`, `Candidates`, `Applications`, `Interviews`) side-by-side.
- **Arabic & English Support:** Handles natural conversations and structured tables seamlessly in both languages.

## 🏗️ Architecture

```text
Streamlit UI (app/ui/streamlit_app.py)
   │  (Dedicated background asyncio thread + HITL Event handoff)
   ▼
MCP Client & Orchestrator (client.py / orchestrator.py)
   │  (OpenAI-compatible AsyncOpenAI -> Groq API)
   ▼
MCP Server over stdio (app/mcp_server/server.py)
   ├── SQLite / SQLAlchemy (Jobs, Candidates, Applications, Interviews)
   └── ChromaDB + Sentence Transformers (Resume RAG Pipeline)
```

## 🛠️ Available MCP Tools
| Tool | Description | HITL Required |
|---|---|---|
| `list_open_jobs` | Lists all currently open job positions | No |
| `search_candidates` | Filters candidates by experience, job ID, or application status | No |
| `evaluate_candidate_for_job` | Retrieves job details and relevant resume chunks via RAG | No |
| `draft_candidate_email` | Drafts a candidate email (draft only, never sent externally) | No |
| `update_application_status` | Updates application status and review notes | **Yes** |
| `schedule_interview` | Schedules an interview (ISO-8601) and updates status | **Yes** |
| `list_interviews` | Lists scheduled interviews with candidate, job, and timing details | No |

## 🚀 Getting Started

### 1. Clone & Setup Environment
```bash
git clone https://github.com/Jaafar-Aldj/hr-ai-agent.git
cd HR_Agent
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your API key:
```bash
cp .env.example .env
```

### 3. Seed Database & Ingest Sample Resumes
```bash
python -m app.db.seed
python -m app.rag.sample_resume
python -m app.rag.ingest
```

### 4. Run the Application
- **MCP Inspector (for debugging tools):**
```bash
mcp dev app/mcp_server/server.py
```

- **Web Interface (Streamlit — spawns MCP server over stdio automatically):**
```bash
streamlit run app/ui/streamlit_app.py
```

- **CLI Mode (spawns MCP server over stdio automatically):**
```bash
python app/mcp_server/client.py
```

## 📌 Notes
- Resume embeddings are loaded with `local_files_only=True` in `app/rag/ingest.py`. Make sure the embedding model is downloaded locally once before running offline.