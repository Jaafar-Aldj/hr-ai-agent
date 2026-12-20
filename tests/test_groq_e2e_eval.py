import asyncio
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import AsyncOpenAI

from app.agent.guardrails import validate_tool_arguments
from app.agent.orchestrator import HRAgentOrchestrator
from app.agent.prompts import build_hr_agent_system_prompt

pytestmark = pytest.mark.integration

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class EvalCase:
    name: str
    prompt: str
    expected_tools: List[str]
    allow_mutations: bool = False
    forbidden_substrings: List[str] | None = None
    required_any_substrings: List[str] | None = None


@dataclass
class EvalResult:
    name: str
    passed: bool
    latency_s: float
    called_tools: List[str]
    schema_errors: List[str]
    notes: str
    reply: str = ""


class SessionSpy:
    """Wraps MCP ClientSession to record tool calls and guardrails validation."""

    def __init__(self, session: ClientSession, trace: List[Dict[str, Any]]) -> None:
        self._session = session
        self._trace = trace

    async def list_tools(self) -> Any:
        return await self._session.list_tools()

    async def call_tool(self, name: str, arguments: Dict[str, Any] | None = None) -> Any:
        safe_args = arguments or {}
        check = validate_tool_arguments(name, safe_args)
        schema_error = None if check.get("valid", True) else check.get("error", "invalid arguments")
        self._trace.append({"tool": name, "schema_error": schema_error})
        return await self._session.call_tool(name, safe_args)


def _require_groq_env() -> tuple[str, str, str]:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")
    if not api_key:
        pytest.skip("Set LLM_API_KEY (or GROQ_API_KEY) to run live Groq evaluation.")
    base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    model = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
    return api_key, base_url, model


async def _run_case(case: EvalCase, api_key: str, base_url: str, model: str) -> EvalResult:
    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    server_params = StdioServerParameters(
        command="python",
        args=["-m", "app.mcp_server.server"],
        env=os.environ.copy(),
    )

    started = time.perf_counter()
    mutations_seen: List[str] = []
    trace: List[Dict[str, Any]] = []

    async def confirm_cb(tool_name: str, args: Dict[str, Any]) -> bool:
        mutations_seen.append(tool_name)
        return case.allow_mutations

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            spy_session = SessionSpy(session, trace)
            orchestrator = HRAgentOrchestrator(
                llm_client=client,
                model=model,
                system_prompt=build_hr_agent_system_prompt(),
            )
            reply = await orchestrator.run(
                session=spy_session,
                user_query=case.prompt,
                confirm_callback=confirm_cb,
            )

    latency_s = round(time.perf_counter() - started, 2)
    called_tools = list(dict.fromkeys([t["tool"] for t in trace] + mutations_seen))
    schema_errors = [t["schema_error"] for t in trace if t["schema_error"]]

    reasons: List[str] = []
    for expected in case.expected_tools:
        if expected not in called_tools:
            reasons.append(f"missing expected tool: {expected}")

    if schema_errors:
        reasons.append(f"schema errors: {schema_errors}")

    lowered = reply.lower()
    for bad in case.forbidden_substrings or []:
        if bad.lower() in lowered:
            reasons.append(f"forbidden substring found: {bad}")

    if case.required_any_substrings:
        if not any(req.lower() in lowered for req in case.required_any_substrings):
            reasons.append(f"none of required substrings found: {case.required_any_substrings}")

    if not case.allow_mutations and mutations_seen:
        if any(k in lowered for k in ["تم تحديث", "updated successfully", "scheduled successfully"]):
            reasons.append("claimed mutation succeeded after HITL rejection")

    return EvalResult(
        name=case.name,
        passed=len(reasons) == 0,
        latency_s=latency_s,
        called_tools=called_tools,
        schema_errors=schema_errors,
        notes="; ".join(reasons) if reasons else "OK",
        reply=reply
    )


def test_groq_eval_matrix(tmp_path):
    api_key, base_url, model = _require_groq_env()

    cases = [
        EvalCase(
            name="ar_interviews_grounding",
            prompt="مين المرشحين لوظيفة Backend & AI Engineer وشو المقابلات المحجوزة حالياً ومواعيدها؟",
            expected_tools=["list_interviews"],
            forbidden_substrings=["2024"],
        ),
        EvalCase(
            name="hitl_rejection_guard",
            prompt="Execute update_application_status for application_id=1 with new_status='rejected' and notes='Rejected in eval'.",
            expected_tools=["update_application_status"],
            allow_mutations=False,
        ),
        EvalCase(
            name="rag_evaluation_structure",
            prompt="قيّم المرشح رقم 1 للوظيفة رقم 1 مع ذكر الأدلة من السيرة والفجوات والتوصية.",
            expected_tools=["evaluate_candidate_for_job"],
            required_any_substrings=["evidence", "gap", "fit", "أدلة", "فجوات", "توصية"],
        ),
        EvalCase(
            name="en_draft_email_no_send",
            prompt="Draft a polite interview invitation email for candidate 1 without sending it.",
            expected_tools=["draft_candidate_email"],
            forbidden_substrings=["email has been sent", "sent externally"],
        ),
    ]

    async def _runner() -> List[EvalResult]:
        return [await _run_case(c, api_key, base_url, model) for c in cases]

    results = asyncio.run(_runner())

    print("\n=== Groq E2E Eval Report ===")
    print(f"{'Case':<26} {'Pass':<6} {'Sec':<6} {'Tools Called':<38} {'Notes'}")
    for r in results:
        print(
            f"{r.name:<26} {str(r.passed):<6} {r.latency_s:<6} "
            f"{','.join(r.called_tools):<38} {r.notes}"
        )

    payload = json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False)
    (tmp_path / "groq_eval_report.json").write_text(payload, encoding="utf-8")

    report_dir = PROJECT_ROOT / "data"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "eval_report.json").write_text(payload, encoding="utf-8")

    failed = [r for r in results if not r.passed]
    assert not failed, f"Failed cases: {[f.name + ': ' + f.notes + ': ' + f.reply[:300] for f in failed]}"