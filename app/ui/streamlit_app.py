import asyncio
import re
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.db.database import SessionLocal
from app.db.models import Application, Candidate, Interview, Job
from app.mcp_server.client import MCPGroqClient
from app.config import RESUMES_DIR
from app.rag.ingest import ingest_candidate_resume

st.set_page_config(
    page_title="HR AI Agent | MCP + RAG",
    page_icon="🧑‍💼",
    layout="wide",
)


# ---------------------------------------------------------------------------
# 1. مدير جلسة MCP وخيط Async الخلفي + تنسيق HITL
# ---------------------------------------------------------------------------
class StreamlitAgentBridge:
    """Runs MCPGroqClient inside a dedicated background event loop with HITL handoff."""

    def __init__(self) -> None:
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.thread: Optional[threading.Thread] = None
        self.client: Optional[MCPGroqClient] = None
        self.ready_event = threading.Event()
        self.startup_error: Optional[BaseException] = None

        # حالة انتظار موافقة المستخدم (HITL)
        self.lock = threading.Lock()
        self.pending_approval: Optional[Dict[str, Any]] = None
        self._approval_event: Optional[asyncio.Event] = None
        self._approval_decision: bool = False

    def start(self, server_script: str = "server.py") -> None:
        if self.thread and self.thread.is_alive():
            return

        self.ready_event.clear()
        self.startup_error = None

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self.loop = loop

            async def _boot() -> None:
                client = MCPGroqClient()
                await client.connect_to_server(server_script)
                return client

            try:
                self.client = loop.run_until_complete(_boot())
                self.ready_event.set()
                loop.run_forever()
            except BaseException as exc:
                self.startup_error = exc
                self.ready_event.set()
            finally:
                if self.client is not None:
                    try:
                        loop.run_until_complete(self.client.cleanup())
                    except Exception:
                        pass
                loop.close()

        self.thread = threading.Thread(target=_runner, name="mcp-async-worker", daemon=True)
        self.thread.start()
        self.ready_event.wait(timeout=60)
        if self.startup_error:
            raise RuntimeError(f"Failed to initialize MCP client: {self.startup_error}") from self.startup_error
        if not self.ready_event.is_set() or self.loop is None or self.client is None:
            raise TimeoutError("Timed out while connecting to MCP server.")

    async def _hitl_callback(self, tool_name: str, tool_args: Dict[str, Any]) -> bool:
        assert self.loop is not None
        event = asyncio.Event()
        with self.lock:
            self._approval_event = event
            self._approval_decision = False
            self.pending_approval = {
                "tool_name": tool_name,
                "tool_args": tool_args,
            }
        await event.wait()
        with self.lock:
            decision = self._approval_decision
            self._approval_event = None
            self.pending_approval = None
        return decision

    def resolve_approval(self, approved: bool) -> None:
        if not self.loop:
            return
        with self.lock:
            self._approval_decision = approved
            ev = self._approval_event
        if ev is not None:
            self.loop.call_soon_threadsafe(ev.set)

    def get_pending_approval(self) -> Optional[Dict[str, Any]]:
        with self.lock:
            return dict(self.pending_approval) if self.pending_approval else None

    def submit_query(self, query: str, chat_history: list[Dict[str, Any]]) -> str:
        if not self.loop or not self.client:
            raise RuntimeError("Agent bridge is not started.")

        future = asyncio.run_coroutine_threadsafe(
            self.client.process_query(
                query=query,
                chat_history=chat_history,
                confirm_callback=self._hitl_callback,
            ),
            self.loop,
        )

        # انتظار النتيجة أو توقفها لطلب موافقة HITL في الواجهة
        while not future.done():
            if self.get_pending_approval() is not None:
                return ""
            try:
                return future.result(timeout=0.15)
            except TimeoutError:
                continue

        return future.result()

    def await_pending_future_completion(self, future: Any) -> str:
        while not future.done():
            if self.get_pending_approval() is not None:
                return ""
            try:
                return future.result(timeout=0.15)
            except TimeoutError:
                continue
        return future.result()


def init_session() -> StreamlitAgentBridge:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "active_future" not in st.session_state:
        st.session_state.active_future = None
    if "bridge" not in st.session_state:
        bridge = StreamlitAgentBridge()
        with st.spinner("Connecting to MCP server and loading RAG embeddings..."):
            bridge.start("server.py")
        st.session_state.bridge = bridge
    return st.session_state.bridge


# ---------------------------------------------------------------------------
# 2. قراءة بيانات SQLite للعرض الحي
# ---------------------------------------------------------------------------
def load_database_tables() -> Dict[str, pd.DataFrame]:
    db = SessionLocal()
    try:
        jobs = [
            {
                "ID": j.id,
                "Title": j.title,
                "Department": j.department,
                "Location": j.location,
                "Requirements": j.requirements,
                "Status": j.status,
            }
            for j in db.query(Job).all()
        ]
        candidates = [
            {
                "ID": c.id,
                "Name": c.full_name,
                "Role": c.current_role,
                "Exp (Yrs)": c.years_of_experience,
                "Email": c.email,
                "Resume": c.resume_filename,
            }
            for c in db.query(Candidate).all()
        ]
        applications = [
            {
                "App ID": a.id,
                "Candidate ID": a.candidate_id,
                "Job ID": a.job_id,
                "Status": a.status,
                "Notes": a.notes or "",
            }
            for a in db.query(Application).all()
        ]
        interviews = [
            {
                "Interview ID": i.id,
                "App ID": i.application_id,
                "Interviewer": i.interviewer_name,
                "Scheduled At": i.scheduled_at.strftime("%Y-%m-%d %H:%M"),
                "Mode": i.mode,
                "Status": i.status,
            }
            for i in db.query(Interview).all()
        ]
        return {
            "jobs": pd.DataFrame(jobs),
            "candidates": pd.DataFrame(candidates),
            "applications": pd.DataFrame(applications),
            "interviews": pd.DataFrame(interviews),
        }
    finally:
        db.close()

def build_approval_context(tool_name: str, tool_args: Dict[str, Any]) -> Dict[str, Any]:
    """Enrich pending HITL tool arguments with human-readable records from SQLite."""
    db = SessionLocal()
    try:
        app_id = tool_args.get("application_id")
        application = db.query(Application).filter(Application.id == app_id).first() if app_id is not None else None
        candidate = (
            db.query(Candidate).filter(Candidate.id == application.candidate_id).first()
            if application
            else None
        )
        job = db.query(Job).filter(Job.id == application.job_id).first() if application else None
        interviews = (
            db.query(Interview).filter(Interview.application_id == application.id).all()
            if application
            else []
        )

        return {
            "application": application,
            "candidate": candidate,
            "job": job,
            "interviews": interviews,
        }
    finally:
        db.close()


def render_hitl_card(bridge: StreamlitAgentBridge, pending: Dict[str, Any]) -> None:
    tool_name = pending["tool_name"]
    args = pending["tool_args"]
    ctx = build_approval_context(tool_name, args)

    candidate = ctx["candidate"]
    job = ctx["job"]
    application = ctx["application"]
    interviews = ctx["interviews"]

    with st.container(border=True):
        st.warning(f"⚠️ **تأكيد بشري مطلوب قبل التنفيذ** — الإجراء: `{tool_name}`")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**المرشح:** {candidate.full_name if candidate else 'غير محدد'}")
            st.markdown(f"**الوظيفة:** {job.title if job else 'غير محددة'} (Job ID: {job.id if job else '-'})")
            st.markdown(f"**رقم الطلب:** `{args.get('application_id', '-')}`")
        with c2:
            if tool_name == "update_application_status":
                prev_status = application.status if application else "غير معروف"
                new_status = args.get("new_status", "-")
                notes = args.get("notes") or "لا توجد ملاحظات إضافية"
                st.markdown(f"**الحالة الحالية:** `{prev_status}`")
                st.markdown(f"**الحالة الجديدة:** `{new_status}`")
                st.markdown(f"**الملاحظات:** {notes}")
            elif tool_name == "schedule_interview":
                st.markdown(f"**المقابل:** {args.get('interviewer_name', '-')}")
                st.markdown(f"**الموعد:** `{args.get('scheduled_at_iso', '-')}`")
                st.markdown(f"**الطريقة:** {args.get('mode', 'Online')}")

        if interviews:
            interview_lines = [
                f"- مقابلة #{iv.id} مع **{iv.interviewer_name}** بتاريخ `{iv.scheduled_at.strftime('%Y-%m-%d %H:%M')}` ({iv.status})"
                for iv in interviews
            ]
            st.info("**مقابلات مرتبطة بهذا الطلب في النظام:**\n" + "\n".join(interview_lines))

        with st.expander("عرض المعاملات الخام (JSON)"):
            st.json(args)

        col_approve, col_reject = st.columns(2)
        with col_approve:
            if st.button("✅ Approve & Execute", type="primary", use_container_width=True):
                bridge.resolve_approval(True)
                if st.session_state.active_future is not None:
                    reply = bridge.await_pending_future_completion(st.session_state.active_future)
                    if st.session_state.active_future.done():
                        st.session_state.active_future = None
                        st.session_state.messages.append({"role": "assistant", "content": reply})
                st.rerun()
        with col_reject:
            if st.button("❌ Reject Action", use_container_width=True):
                bridge.resolve_approval(False)
                if st.session_state.active_future is not None:
                    reply = bridge.await_pending_future_completion(st.session_state.active_future)
                    if st.session_state.active_future.done():
                        st.session_state.active_future = None
                        st.session_state.messages.append({"role": "assistant", "content": reply})
                st.rerun()

def _safe_pdf_filename(full_name: str, original_name: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", full_name.strip().lower()).strip("_") or "candidate"
    orig_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(original_name).stem.lower()).strip("_")
    return f"{stem}_{orig_stem or 'cv'}.pdf"


def upload_candidate_resume_flow(
    full_name: str,
    email: str,
    phone: str,
    years_exp: int,
    current_role: str,
    job_id: int,
    notes: str,
    uploaded_pdf: Any,
) -> tuple[bool, str]:
    db = SessionLocal()
    try:
        candidate = db.query(Candidate).filter(Candidate.email == email.strip().lower()).first()
        filename = _safe_pdf_filename(full_name, uploaded_pdf.name)
        target_path = RESUMES_DIR / filename
        target_path.write_bytes(uploaded_pdf.getbuffer())

        if candidate is None:
            candidate = Candidate(
                full_name=full_name.strip(),
                email=email.strip().lower(),
                phone=phone.strip() or None,
                years_of_experience=years_exp,
                current_role=current_role.strip() or None,
                resume_filename=filename,
            )
            db.add(candidate)
            db.flush()
        else:
            candidate.full_name = full_name.strip()
            candidate.phone = phone.strip() or candidate.phone
            candidate.years_of_experience = years_exp
            candidate.current_role = current_role.strip() or candidate.current_role
            candidate.resume_filename = filename

        existing_app = (
            db.query(Application)
            .filter(Application.candidate_id == candidate.id, Application.job_id == job_id)
            .first()
        )
        if existing_app is None:
            app_row = Application(
                job_id=job_id,
                candidate_id=candidate.id,
                status="applied",
                notes=notes.strip() or "Uploaded via Streamlit resume intake.",
            )
            db.add(app_row)
        elif notes.strip():
            existing_app.notes = f"{existing_app.notes}\n{notes.strip()}".strip() if existing_app.notes else notes.strip()

        db.commit()
        db.refresh(candidate)

        chunks_count = ingest_candidate_resume(candidate.id)
        return True, f"تم حفظ السيرة وفهرسة {chunks_count} مقطعاً للمرشح {candidate.full_name} (ID={candidate.id})."
    except Exception as exc:
        db.rollback()
        return False, f"تعذر رفع أو فهرسة السيرة الذاتية: {exc}"
    finally:
        db.close()

# ---------------------------------------------------------------------------
# 3. واجهة المستخدم الرئيسية
# ---------------------------------------------------------------------------
bridge = init_session()

st.title("🧑‍💼 HR AI Agent")
st.caption("MCP Architecture • ChromaDB RAG Evaluation • SQLite • Human-in-the-Loop Guardrails")

chat_col, db_col = st.columns([1.35, 1.0], gap="large")

with chat_col:
    st.subheader("💬 HR Assistant Chat")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # إذا كان هناك استعلام جاري استكماله بعد موافقة/رفض سابق
    if st.session_state.active_future is not None:
        fut = st.session_state.active_future
        if fut.done():
            st.session_state.active_future = None
            reply = fut.result()
            st.session_state.messages.append({"role": "assistant", "content": reply})
            st.rerun()

    pending = bridge.get_pending_approval()
    if pending:
        with st.container(border=True):
            render_hitl_card(bridge, pending)

    prompt = st.chat_input(
        "Ask about candidates, evaluate resumes, or schedule interviews...",
        disabled=pending is not None,
    )
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        assert bridge.loop is not None and bridge.client is not None
        fut = asyncio.run_coroutine_threadsafe(
            bridge.client.process_query(
                query=prompt,
                chat_history=st.session_state.chat_history,
                confirm_callback=bridge._hitl_callback,
            ),
            bridge.loop,
        )
        st.session_state.active_future = fut
        reply = bridge.await_pending_future_completion(fut)
        if fut.done():
            st.session_state.active_future = None
            st.session_state.messages.append({"role": "assistant", "content": reply})
        st.rerun()
    

with db_col:
    st.subheader("🗄️ Live HR Database (SQLite)")
    tables = load_database_tables()

    tab_apps, tab_interviews, tab_cands, tab_jobs = st.tabs(
        ["Applications", "Interviews", "Candidates", "Open Jobs"]
    )
    with tab_apps:
        st.dataframe(tables["applications"], use_container_width=True, hide_index=True)
    with tab_interviews:
        st.dataframe(tables["interviews"], use_container_width=True, hide_index=True)
    with tab_cands:
        st.dataframe(tables["candidates"], use_container_width=True, hide_index=True)
    with tab_jobs:
        st.dataframe(tables["jobs"], use_container_width=True, hide_index=True)
    with st.expander("📄 Upload Candidate Resume (PDF -> RAG)", expanded=False):
        db = SessionLocal()
        try:
            open_jobs = db.query(Job).filter(Job.status == "open").all()
            job_options = {f"{j.title} (ID {j.id})": j.id for j in open_jobs}
        finally:
            db.close()

        with st.form("upload_resume_form", clear_on_submit=True):
            full_name = st.text_input("Full Name")
            email = st.text_input("Email")
            phone = st.text_input("Phone (optional)")
            c_exp, c_role = st.columns(2)
            with c_exp:
                years_exp = st.number_input("Years of Experience", min_value=0, max_value=40, value=1)
            with c_role:
                current_role = st.text_input("Current Role")

            selected_job_label = st.selectbox("Target Job", options=list(job_options.keys()) or ["No open jobs"])
            notes = st.text_area("Initial Notes (optional)", height=70)
            uploaded_pdf = st.file_uploader("Resume PDF", type=["pdf"])

            submitted = st.form_submit_button("Save & Index Resume", type="primary", use_container_width=True)
            if submitted:
                if not full_name.strip() or not email.strip() or uploaded_pdf is None or not job_options:
                    st.error("يرجى إدخال الاسم والبريد الإلكتروني واختيار وظيفة مفتوحة وملف PDF.")
                else:
                    ok, msg = upload_candidate_resume_flow(
                        full_name=full_name,
                        email=email,
                        phone=phone,
                        years_exp=int(years_exp),
                        current_role=current_role,
                        job_id=job_options[selected_job_label],
                        notes=notes,
                        uploaded_pdf=uploaded_pdf,
                    )
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)