import json
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional

from mcp import ClientSession
from openai import AsyncOpenAI

from app.agent.guardrails import (
    build_confirmation_prompt,
    is_sensitive_tool,
    validate_tool_arguments,
)
from app.agent.prompts import HR_AGENT_SYSTEM_PROMPT

ConfirmationCallback = Callable[[str, Dict[str, Any]], Awaitable[bool]]


class HRAgentOrchestrator:
    """Runs a multi-step tool loop against an active MCP ClientSession."""

    def __init__(
        self,
        llm_client: AsyncOpenAI,
        model: str,
        max_steps: int = 8,
        system_prompt: str = HR_AGENT_SYSTEM_PROMPT,
    ) -> None:
        self.llm_client = llm_client
        self.model = model
        self.max_steps = max_steps
        self.system_prompt = system_prompt

    @staticmethod
    def _serialize_assistant_message(assistant_message: Any) -> Dict[str, Any]:
        """Serialize assistant message with only Groq/OpenAI-compatible fields."""
        payload: Dict[str, Any] = {
            "role": "assistant",
            "content": assistant_message.content,
        }
        if assistant_message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in assistant_message.tool_calls
            ]
        return payload

    async def get_openai_tools(self, session: ClientSession) -> List[Dict[str, Any]]:
        """Fetch MCP tools and convert them to OpenAI/Groq function tool schemas."""
        tools_result = await session.list_tools()
        logging.info(f"Retrieved {len(tools_result.tools)} tools from MCP server.")
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.inputSchema,
                },
            }
            for tool in tools_result.tools
        ]

    @staticmethod
    def _extract_tool_output_text(call_result: Any) -> str:
        """Extract text blocks cleanly from an MCP CallToolResult."""
        texts: List[str] = []
        for item in getattr(call_result, "content", []) or []:
            text = getattr(item, "text", None)
            if text is not None:
                texts.append(str(text))
        if texts:
            return "\n".join(texts)
        return json.dumps(call_result.model_dump(), ensure_ascii=False)

    async def run(
        self,
        session: ClientSession,
        user_query: str,
        chat_history: Optional[List[Dict[str, Any]]] = None,
        confirm_callback: Optional[ConfirmationCallback] = None,
    ) -> str:
        """Execute multi-step tool loop for a user query and return the final answer."""
        tools = await self.get_openai_tools(session)

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt}
        ]
        if chat_history:
            messages.extend(chat_history)
        messages.append({"role": "user", "content": user_query})
        logging.info(f"Processing user query: {user_query}")

        for _step in range(self.max_steps):
            response = await self.llm_client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
            logging.info(f"Received LLM response: {response.choices[0].message}")
            logging.info(f"[Agent Step {_step + 1}/{self.max_steps}] Calling LLM...")
            assistant_message = response.choices[0].message
            messages.append(self._serialize_assistant_message(assistant_message))

            tool_calls = assistant_message.tool_calls or []
            if not tool_calls:
                logging.info(f"[Agent Step {_step + 1}] Final response ready.")
                return assistant_message.content or ""

            for tool_call in tool_calls:
                tool_name = tool_call.function.name
                logging.info(f"  -> Executing tool: {tool_name}({tool_call.function.arguments})")
                try:
                    arguments = json.loads(tool_call.function.arguments or "{}")
                except json.JSONDecodeError as exc:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps(
                                {"error": f"Invalid JSON arguments: {exc}"}
                            ),
                        }
                    )
                    continue

                validation = validate_tool_arguments(tool_name, arguments)
                if not validation.get("valid", False):
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps({"error": validation.get("error")}),
                        }
                    )
                    continue

                if is_sensitive_tool(tool_name):
                    approved = False
                    if confirm_callback is not None:
                        approved = await confirm_callback(tool_name, arguments)
                    if not approved:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": json.dumps(
                                    {
                                        "status": "cancelled_by_user",
                                        "message": (
                                            "Action was not approved by the user. "
                                            "Do not retry unless the user explicitly approves."
                                        ),
                                        "prompt_shown": build_confirmation_prompt(
                                            tool_name, arguments
                                        ),
                                    }
                                ),
                            }
                        )
                        continue

                call_result = await session.call_tool(tool_name, arguments=arguments)
                tool_output = self._extract_tool_output_text(call_result)

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": tool_output,
                    }
                )

        return (
            "Reached maximum reasoning/tool steps without a final answer. "
            "Please refine your request or break it into smaller steps."
        )