import pytest

from app.agent.guardrails import (
    ALLOWED_APPLICATION_STATUSES,
    SENSITIVE_TOOLS,
    build_confirmation_prompt,
    is_sensitive_tool,
    validate_tool_arguments,
)


class TestSensitiveTools:
    def test_sensitive_tools_identified(self):
        for tool in SENSITIVE_TOOLS:
            assert is_sensitive_tool(tool) is True

    def test_read_only_tools_not_sensitive(self):
        for tool in ["list_open_jobs", "search_candidates", "list_interviews", "draft_candidate_email"]:
            assert is_sensitive_tool(tool) is False


class TestValidateToolArguments:
    @pytest.mark.parametrize("status", sorted(ALLOWED_APPLICATION_STATUSES))
    def test_valid_application_statuses(self, status):
        result = validate_tool_arguments(
            "update_application_status",
            {"application_id": 1, "new_status": status},
        )
        assert result == {"valid": True}

    def test_invalid_application_status(self):
        result = validate_tool_arguments(
            "update_application_status",
            {"application_id": 1, "new_status": "unknown_status"},
        )
        assert result["valid"] is False
        assert "Invalid application status" in result["error"]

    def test_valid_schedule_interview_iso(self):
        result = validate_tool_arguments(
            "schedule_interview",
            {
                "application_id": 1,
                "scheduled_at_iso": "2026-12-26T19:00:00",
                "interviewer_name": "Tariq Mansour",
            },
        )
        assert result == {"valid": True}

    def test_invalid_schedule_interview_iso(self):
        result = validate_tool_arguments(
            "schedule_interview",
            {
                "application_id": 1,
                "scheduled_at_iso": "26/12/2026 7pm",
                "interviewer_name": "Tariq Mansour",
            },
        )
        assert result["valid"] is False
        assert "Invalid 'scheduled_at_iso' format" in result["error"]


def test_build_confirmation_prompt_contains_details():
    prompt = build_confirmation_prompt(
        "update_application_status",
        {"application_id": 1, "new_status": "rejected"},
    )
    assert "update_application_status" in prompt
    assert "application_id: 1" in prompt
    assert "new_status: rejected" in prompt 