import asyncio
import json
from types import SimpleNamespace
from typing import Any, Dict, List

from app.agent.orchestrator import HRAgentOrchestrator


class FakeTool:
    def __init__(self, name: str, description: str, schema: Dict[str, Any]) -> None:
        self.name = name
        self.description = description
        self.inputSchema = schema


class FakeMCPClientSession:
    def __init__(self, tools: List[FakeTool]) -> None:
        self._tools = tools
        self.called_tools: List[tuple[str, Dict[str, Any]]] = []

    async def list_tools(self) -> Any:
        return SimpleNamespace(tools=self._tools)

    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        self.called_tools.append((name, arguments))
        payload = {"status": "ok", "tool": name, "arguments": arguments}
        return SimpleNamespace(
            content=[SimpleNamespace(text=json.dumps(payload))],
            model_dump=lambda: payload,
        )


class FakeCompletions:
    def __init__(self, scripted_responses: List[Any]) -> None:
        self._responses = list(scripted_responses)
        self.calls: List[Dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        msg = self._responses.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class FakeAsyncOpenAI:
    def __init__(self, scripted_responses: List[Any]) -> None:
        self.chat = SimpleNamespace(completions=FakeCompletions(scripted_responses))


def _make_tool_call(call_id: str, name: str, arguments: str) -> Any:
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _sample_tools() -> List[FakeTool]:
    return [
        FakeTool(
            "update_application_status",
            "Update application status",
            {
                "type": "object",
                "properties": {
                    "application_id": {"type": "integer"},
                    "new_status": {"type": "string"},
                },
                "required": ["application_id", "new_status"],
            },
        ),
        FakeTool(
            "list_open_jobs",
            "List open jobs",
            {"type": "object", "properties": {}},
        ),
    ]


def test_orchestrator_hitl_rejection_skips_tool_execution():
    tool_call = _make_tool_call(
        "call_1",
        "update_application_status",
        json.dumps({"application_id": 1, "new_status": "rejected"}),
    )
    llm = FakeAsyncOpenAI(
        [
            SimpleNamespace(content=None, tool_calls=[tool_call]),
            SimpleNamespace(content="Understood, no changes were made.", tool_calls=None),
        ]
    )
    session = FakeMCPClientSession(_sample_tools())
    orchestrator = HRAgentOrchestrator(llm_client=llm, model="fake-model")

    async def reject_callback(tool_name: str, args: Dict[str, Any]) -> bool:
        assert tool_name == "update_application_status"
        assert args["application_id"] == 1
        return False

    reply = asyncio.run(
        orchestrator.run(
            session=session,
            user_query="Reject application 1",
            confirm_callback=reject_callback,
        )
    )

    assert reply == "Understood, no changes were made."
    assert session.called_tools == []

    second_call_messages = llm.chat.completions.calls[1]["messages"]
    tool_msg = [m for m in second_call_messages if m.get("role") == "tool"][0]
    assert "cancelled_by_user" in tool_msg["content"]


def test_orchestrator_hitl_approval_executes_tool():
    tool_call = _make_tool_call(
        "call_2",
        "update_application_status",
        json.dumps({"application_id": 1, "new_status": "screening"}),
    )
    llm = FakeAsyncOpenAI(
        [
            SimpleNamespace(content=None, tool_calls=[tool_call]),
            SimpleNamespace(content="Application status updated.", tool_calls=None),
        ]
    )
    session = FakeMCPClientSession(_sample_tools())
    orchestrator = HRAgentOrchestrator(llm_client=llm, model="fake-model")

    async def approve_callback(tool_name: str, args: Dict[str, Any]) -> bool:
        return True

    reply = asyncio.run(
        orchestrator.run(
            session=session,
            user_query="Move application 1 to screening",
            confirm_callback=approve_callback,
        )
    )

    assert reply == "Application status updated."
    assert len(session.called_tools) == 1
    assert session.called_tools[0][0] == "update_application_status"


def test_orchestrator_handles_invalid_json_arguments():
    tool_call = _make_tool_call("call_3", "list_open_jobs", "{bad json")
    llm = FakeAsyncOpenAI(
        [
            SimpleNamespace(content=None, tool_calls=[tool_call]),
            SimpleNamespace(content="Could not parse tool arguments.", tool_calls=None),
        ]
    )
    session = FakeMCPClientSession(_sample_tools())
    orchestrator = HRAgentOrchestrator(llm_client=llm, model="fake-model")

    reply = asyncio.run(orchestrator.run(session=session, user_query="List jobs"))

    assert reply == "Could not parse tool arguments."
    assert session.called_tools == []
    second_call_messages = llm.chat.completions.calls[1]["messages"]
    tool_msg = [m for m in second_call_messages if m.get("role") == "tool"][0]
    assert "Invalid JSON arguments" in tool_msg["content"]


def test_orchestrator_respects_max_steps():
    tool_call = _make_tool_call("call_loop", "list_open_jobs", "{}")
    llm = FakeAsyncOpenAI(
        [
            SimpleNamespace(content=None, tool_calls=[tool_call]),
            SimpleNamespace(content=None, tool_calls=[tool_call]),
        ]
    )
    session = FakeMCPClientSession(_sample_tools())
    orchestrator = HRAgentOrchestrator(llm_client=llm, model="fake-model", max_steps=2)

    reply = asyncio.run(orchestrator.run(session=session, user_query="Loop"))

    assert "maximum reasoning/tool steps" in reply
    assert len(session.called_tools) == 2