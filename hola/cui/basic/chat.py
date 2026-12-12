"""
A minimal asynchronous chat CUI built on `BaseClient` against
OpenAI-compatible endpoints. Supports optional system prompts,
API keys, tool selection, and a thinking-mode toggle.
"""

from . import ChatHarness, Console
from .ainput import CYAN, RESET
from .harness import confirm_create_session
from hola.client import BaseClient, ClientConfig
from hola.logger import get_logger, set_log_level
from hola.ollama import OllamaClient
from hola.session import Session, session_exists
from hola.tools.types import ToolDefinition


DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "gemma4"
DEFAULT_PROMPT = f"{CYAN}you>{RESET} "
DEFAULT_SESSION = "hola-cli"


async def run_chat(
        host: str, model: str, system: str | None = None,
        api_key: str | None = None, show_thinking: bool = True,
        tools: list[ToolDefinition] | None = None,
        use_ollama: bool = False, use_xml: bool = False,
        global_config: bool = False, log_level: str | None = None,
        session_id: str = DEFAULT_SESSION,
    ) -> None:
    """Run the chat harness until input ends."""
    portable = not global_config
    get_logger(portable=portable)
    if log_level:
        set_log_level(log_level)

    if not session_exists(session_id, portable):
        if not await confirm_create_session(session_id):
            print(f"Session '{session_id}' not found; aborting.")
            return

    config = ClientConfig(
        base_url=host, timeout=300.0, api_key=api_key,
    )
    client = OllamaClient(host, 120.0, config) if use_ollama else BaseClient(config)
    console = Console(DEFAULT_PROMPT)
    harness = ChatHarness(
        client, model, console, system, show_thinking, max_tool_calls=999,
        tools=tools, session=Session(session_id, portable),
        use_xml=use_xml,
    )
    try:
        await harness.run()
    finally:
        console.close()
        await client.close()
