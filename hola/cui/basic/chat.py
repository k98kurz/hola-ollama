"""
A minimal asynchronous chat CUI built on `BaseClient` against
OpenAI-compatible endpoints. Supports optional system prompts,
API keys, tool selection, and a thinking-mode toggle.
"""

from . import AGENT_PHASE, ChatHarness, Console
from .ainput import CYAN, RESET
from .commands import (
    confirm_create_session, resolve_target, write_default_model
)
from hola.client import BaseClient, ClientConfig
from hola.errors import value_assert
from hola.logger import get_logger, set_log_level
from hola.ollama import OllamaClient
from hola.permissions import PERM_HOOK_MODES, Permission
from hola.session import Session, create_session, session_exists
from hola.tools.types import ToolDefinition


DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "gemma4"
DEFAULT_PROMPT = f"{CYAN}you>{RESET} "


async def run_chat(
        host: str, model: str | None = None, system: str | None = None,
        api_key: str | None = None, show_thinking: bool | None = None,
        tools: list[ToolDefinition] | None = None,
        use_ollama: bool = False, use_xml: bool = False,
        global_config: bool = False, log_level: str | None = None,
        session_id: str | None = None,
        permissions: list[tuple[str, Permission]] | None = None,
        max_context: int | None = None, *,
        effort: str | None = None, perm_hook: str | None = None,
    ) -> None:
    """Run the chat harness until input ends. A new session is
        created when `session_id` is `None`. `model` selects the
        active model: when given it is written into the session's
        `models.DEFAULT` config, overwriting any stored value on
        resume; when omitted the stored model is kept, falling back
        to `DEFAULT_MODEL`. `system` sets the phase system prompt:
        when given it is written into the session's
        `phase_instructions` config, overwriting any stored value
        on resume; when omitted the stored prompt is kept.
        `max_context`, when given, is written into the session's
        context configuration, including when resuming an existing
        session. `effort`, when given, is written into the
        session's `harness` configuration, including when resuming
        an existing session; when omitted the stored effort is
        kept. `perm_hook`, when given, is written into the
        session's `harness` configuration, including when resuming
        an existing session; when omitted the stored value is
        kept. `show_thinking`, when given, overrides the stored
        `show_thinking` value; when omitted the stored value is
        kept, defaulting to showing thinking.
    """
    value_assert(
        max_context is None or max_context > 0,
        f"max_context must be positive, got {max_context}",
    )
    value_assert(
        effort is None or effort.strip() != "",
        f"effort must be non-empty when given, got {effort!r}",
    )
    value_assert(
        perm_hook is None or perm_hook in PERM_HOOK_MODES,
        f"perm_hook must be one of {PERM_HOOK_MODES}, got {perm_hook!r}",
    )
    portable = not global_config
    get_logger(portable=portable)
    if log_level:
        set_log_level(log_level)

    max_context_config = (
        {AGENT_PHASE: max_context} if max_context is not None else None
    )
    if session_id is None:
        session = create_session(portable=portable)
    else:
        existed = session_exists(session_id, portable)
        if not existed and not await confirm_create_session(session_id):
            print(f"Session '{session_id}' not found; aborting.")
            return
        session = Session(session_id, portable)
    effective = write_default_model(
        session, model if model is not None else DEFAULT_MODEL,
        overwrite=model is not None,
    )
    if max_context_config is not None:
        config = session.config
        config['max_context'] = {
            **config.get('max_context', {}), **max_context_config,
        }
        session.config = config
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
        client, effective, console, system, show_thinking, max_tool_calls=999,
        tools=tools, session=session,
        use_xml=use_xml, effort=effort, perm_hook=perm_hook,
    )
    try:
        await harness.run()
    finally:
        console.close()
        await client.close()
