import asyncio
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, Dict, Optional

import nest_asyncio
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import AsyncOpenAI

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.agent.guardrails import build_confirmation_prompt
from app.agent.orchestrator import HRAgentOrchestrator

SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()

nest_asyncio.apply()
load_dotenv()


async def cli_confirm_callback(tool_name: str, arguments: Dict[str, Any]) -> bool:
    """Prompt the user in CLI before executing sensitive HR tools."""
    prompt_text = build_confirmation_prompt(tool_name, arguments)
    answer = await asyncio.to_thread(input, f"\n{prompt_text}\n> ")
    return answer.strip().lower() in {"y", "yes", "نعم"}


class MCPGroqClient:
    """MCP stdio client paired with HRAgentOrchestrator."""

    def __init__(
        self,
        model: Optional[str] = None,
        max_steps: int = 8,
    ) -> None:
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()
        self.llm_client = AsyncOpenAI(
            base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
            api_key=os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY"),
            timeout=60,
        )
        self.model = model or os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
        self.orchestrator = HRAgentOrchestrator(
            llm_client=self.llm_client,
            model=self.model,
            max_steps=max_steps,
        )

    async def connect_to_server(self, server_script_path: str = "server.py") -> None:
        """Connect to the MCP server over stdio."""
        server_params = StdioServerParameters(
            command=sys.executable,
            args=[str(SCRIPT_DIR / server_script_path)],
        )

        stdio_transport = await self.exit_stack.enter_async_context(
            stdio_client(server_params)
        )
        read_stream, write_stream = stdio_transport
        self.session = await self.exit_stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await self.session.initialize()

        tools_result = await self.session.list_tools()
        print("\nConnected to server with tools:")
        for tool in tools_result.tools:
            print(f"  - {tool.name}: {tool.description}")

    async def process_query(self, query: str) -> str:
        """Delegate multi-step orchestration to HRAgentOrchestrator."""
        if self.session is None:
            raise RuntimeError("MCP session is not connected. Call connect_to_server() first.")
        return await self.orchestrator.run(
            session=self.session,
            user_query=query,
            confirm_callback=cli_confirm_callback,
        )

    async def cleanup(self) -> None:
        """Close MCP session and LLM client cleanly."""
        try:
            await self.exit_stack.aclose()
        finally:
            await self.llm_client.close()


async def main() -> None:
    """Run a sample multi-step HR query."""
    client = MCPGroqClient()
    try:
        await client.connect_to_server("server.py")
        query = (
            "How many open jobs are there in the system, "
            "and how many candidates have more than 5 years of experience?"
        )
        print(f"\nQuery: {query}")
        response = await client.process_query(query)
        print(f"\nResponse:\n{response}")
    finally:
        await client.cleanup()


if __name__ == "__main__":
    asyncio.run(main())