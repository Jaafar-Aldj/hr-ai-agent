import asyncio
import queue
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
            st.warning(f"⚠️ **Human-in-the-Loop Approval Required:** `{pending['tool_name']}`")
            st.json(pending["tool_args"])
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