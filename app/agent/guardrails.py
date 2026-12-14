from datetime import datetime
from typing import Any, Dict, Set

SENSITIVE_TOOLS: Set[str] = {
    "update_application_status",
    "schedule_interview",
}

ALLOWED_APPLICATION_STATUSES: Set[str] = {
    "applied",
    "screening",
    "interview_scheduled",
    "rejected",
    "hired",
}


def is_sensitive_tool(tool_name: str) -> bool:
    """Return True if the tool modifies system state or schedules an interview."""
    return tool_name in SENSITIVE_TOOLS


def validate_tool_arguments(tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Perform light pre-execution validation before asking for confirmation or running."""
    if tool_name == "update_application_status":
        status = arguments.get("new_status")
        if status not in ALLOWED_APPLICATION_STATUSES:
            return {
                "valid": False,
                "error": (
                    f"Invalid application status '{status}'. "
                    f"Allowed values: {sorted(ALLOWED_APPLICATION_STATUSES)}"
                ),
            }

    if tool_name == "schedule_interview":
        scheduled_at = arguments.get("scheduled_at_iso", "")
        try:
            datetime.fromisoformat(str(scheduled_at))
        except ValueError:
            return {
                "valid": False,
                "error": (
                    "Invalid 'scheduled_at_iso' format. "
                    "Use ISO-8601 format such as '2026-12-20T10:00:00'."
                ),
            }

    return {"valid": True}


def build_confirmation_prompt(tool_name: str, arguments: Dict[str, Any]) -> str:
    """Build a clear human-readable confirmation message for sensitive actions."""
    formatted_args = "\n".join(f"  - {k}: {v}" for k, v in arguments.items())
    return (
        f"Approval required before executing sensitive action '{tool_name}':\n"
        f"{formatted_args}\n"
        "Do you confirm executing this action? (yes/no)"
    )