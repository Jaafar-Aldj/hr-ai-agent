import asyncio
import logging
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import AsyncOpenAI

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.agent.guardrails import build_confirmation_prompt
from app.agent.orchestrator import ConfirmationCallback, HRAgentOrchestrator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()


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
        logging.info("Connecting to MCP server using stdio...")
        server_params = StdioServerParameters(
            command=sys.executable,
            args=[str(SCRIPT_DIR / server_script_path)],
        )

        logging.info("Initializing stdio transport...")
        stdio_transport = await self.exit_stack.enter_async_context(
            stdio_client(server_params)
        )
        read_stream, write_stream = stdio_transport
        self.session = await self.exit_stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await asyncio.wait_for(self.session.initialize(), timeout=30)
    
        tools_result = await self.session.list_tools()
        logging.info("\nConnected to server with tools:")
        for tool in tools_result.tools:
            logging.info(f"  - {tool.name}: {tool.description}")

    async def process_query(
        self,
        query: str,
        chat_history: Optional[List[Dict[str, Any]]] = None,
        confirm_callback: Optional[ConfirmationCallback] = None,
    ) -> str:
        """Process a user query using the HR Agent orchestrator and MCP tools."""
        if not self.session or not self.orchestrator:
            raise RuntimeError("MCP session is not initialized. Call connect_to_server() first.")
        
        active_callback = confirm_callback or cli_confirm_callback

        response = await self.orchestrator.run(
            user_query=query,
            chat_history=chat_history,
            session=self.session,
            confirm_callback=active_callback
        )

        if chat_history is not None:
            chat_history.append({"role": "user", "content": query})
            chat_history.append({"role": "assistant", "content": response})

        return response

    async def cleanup(self) -> None:
        """Close MCP session and LLM client cleanly."""
        try:
            await self.exit_stack.aclose()
        finally:
            await self.llm_client.close()


async def main() -> None:
    """Run an interactive HR Agent CLI session with persistent chat history."""
    client = MCPGroqClient()
    chat_history: List[Dict[str, Any]] = []
    try:
        await client.connect_to_server("server.py")
        print("\nHR Agent ready! Type 'exit' or 'quit' to stop.\n")

        while True:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                print("Goodbye!")
                break

            response = await client.process_query(user_input, chat_history=chat_history)
            print(f"\nAgent:\n{response}\n")
    finally:
        await client.cleanup()


if __name__ == "__main__":
    asyncio.run(main())