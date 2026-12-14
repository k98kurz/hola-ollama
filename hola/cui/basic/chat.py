"""
A minimal asynchronous chat CUI built on `BaseClient` against
OpenAI-compatible endpoints. Supports optional system prompts,
API keys, tool selection, and a thinking-mode toggle.
"""

from . import ChatHarness, Console
from .ainput import CYAN, RESET
from .commands import confirm_create_session, resolve_target
from hola.client import BaseClient, ClientConfig
from hola.logger import get_logger, set_log_level
from hola.ollama import OllamaClient
from hola.permissions import Permission
from hola.session import Session, create_session, session_exists
from hola.tools.types import ToolDefinition


DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "gemma4"
DEFAULT_PROMPT = f"{CYAN}you>{RESET} "


async def run_chat(
        host: str, model: str, system: str | None = None,
        api_key: str | None = None, show_thinking: bool = True,
        tools: list[ToolDefinition] | None = None,
        use_ollama: bool = False, use_xml: bool = False,
        global_config: bool = False, log_level: str | None = None,
        session_id: str | None = None,
        permissions: list[tuple[str, Permission]] | None = None,
    ) -> None:
    """Run the chat harness until input ends. A new session is
        created when `session_id` is `None`.
    """
    portable = not global_config
    get_logger(portable=portable)
    if log_level:
        set_log_level(log_level)

    if session_id is None:
        session = create_session(portable=portable)
    else:
        if not session_exists(session_id, portable):
            if not await confirm_create_session(session_id):
                print(f"Session '{session_id}' not found; aborting.")
                return
        session = Session(session_id, portable)
    print(f"session: {session.session_id}")
    if permissions:
        for path, permission in permissions:
            target = resolve_target(path, session.cwd)
            session.set_permission(str(target), permission)
            print(f"granted {permission.value} on {target}")

    config = ClientConfig(
        base_url=host, timeout=300.0, api_key=api_key,
    )
    client = OllamaClient(host, 120.0, config) if use_ollama else BaseClient(config)
    console = Console(DEFAULT_PROMPT)
    harness = ChatHarness(
        client, model, console, system, show_thinking, max_tool_calls=999,
        tools=tools, session=session,
        use_xml=use_xml,
    )
    try:
        await harness.run()
    finally:
        console.close()
        await client.close()
