"""
A minimal asynchronous chat CUI built on `BaseClient` against
OpenAI-compatible endpoints. Supports optional system prompts,
API keys, tool selection, and a thinking-mode toggle.
"""

from . import AGENT_PHASE, ChatHarness, Console
from .ainput import CYAN, RESET, SilentConsole
from .commands import confirm_create_session, resolve_target
from hola.client import BaseClient, ClientConfig
from hola.config import AppConfig, apply_to_session, resolve_api_key
from hola.errors import value_assert
from hola.helpers import render_tool_call
from hola.logger import get_logger, set_log_level
from hola.ollama import OllamaClient
from hola.permissions import PERM_HOOK_MODES, Permission
from hola.runner import write_default_model
from hola.session import Session, create_session, session_exists
from hola.tools.types import ToolDefinition
from hola.types import Message, Role
import sys


DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "gemma4"
DEFAULT_PROMPT = f"{CYAN}you>{RESET} "


async def _setup_harness(
        host: str | None, model: str | None, system: str | None,
        api_key: str | None, show_thinking: bool | None,
        tools: list[ToolDefinition] | None, use_ollama: bool,
        use_xml: bool, global_config: bool, log_level: str | None,
        session_id: str | None,
        permissions: list[tuple[str, Permission]] | None,
        max_context: int | None, effort: str | None, perm_hook: str | None,
        compaction_ratio: float | None, compaction_target: int | None,
        config: AppConfig | None, *, interactive: bool, console: Console,
    ) -> tuple[ChatHarness, BaseClient] | None:
    """Build the client and harness for a chat turn, resolving the
        session and writing configuration. Returns `(harness,
        client)`, or `None` when an interactive session prompt is
        declined. `interactive` gates the banner, permission notices,
        and the create-session prompt.
    """
    value_assert(
        max_context is None or max_context > 0,
        f"max_context must be positive, got {max_context}",
    )
    value_assert(
        compaction_ratio is None or 0 < compaction_ratio <= 1,
        f"compaction_ratio must be positive and <= 1, got {compaction_ratio}",
    )
    value_assert(
        compaction_target is None or compaction_target > 0,
        f"compaction_target must be positive, got {compaction_target}",
    )
    value_assert(
        effort is None or effort.strip() != "",
        f"effort must be non-empty when given, got {effort!r}",
    )
    value_assert(
        perm_hook is None or perm_hook in PERM_HOOK_MODES,
        f"perm_hook must be one of {PERM_HOOK_MODES}, got {perm_hook!r}",
    )
    if config is not None:
        host = host or config.client.host
        api_key = resolve_api_key(config.client, api_key)
        use_ollama = use_ollama or bool(config.client.ollama)
        if not global_config and config.session.global_config:
            global_config = True
        if log_level is None:
            log_level = config.session.log_level
        agent = config.phases.get(AGENT_PHASE)
        if agent is not None and agent.use_xml:
            use_xml = True
    host = host or DEFAULT_HOST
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
        if interactive:
            existed = session_exists(session_id, portable)
            if not existed and not await confirm_create_session(session_id):
                print(f"Session '{session_id}' not found; aborting.")
                return None
        session = Session(session_id, portable)
    if config is not None:
        apply_to_session(session, config)
    effective = write_default_model(
        session, model if model is not None else DEFAULT_MODEL,
        overwrite=model is not None,
    )
    if max_context_config is not None:
        session_config = session.config
        session_config['max_context'] = {
            **session_config.get('max_context', {}), **max_context_config,
        }
        session.config = session_config
    if compaction_ratio is not None or compaction_target is not None:
        session_config = session.config
        if compaction_ratio is not None:
            session_config['context_compaction_ratio'] = compaction_ratio
        if compaction_target is not None:
            session_config['context_compaction_target'] = {
                **session_config.get('context_compaction_target', {}),
                AGENT_PHASE: compaction_target,
            }
        session.config = session_config
    if interactive:
        print(f"session: {session.session_id}")
    if permissions:
        for path, permission in permissions:
            target = resolve_target(path, session.cwd)
            session.set_permission(str(target), permission)
            if interactive:
                print(f"granted {permission.value} on {target}")

    client_kwargs = {'base_url': host, 'timeout': 300.0, 'api_key': api_key}
    if config is not None:
        if config.client.timeout is not None:
            client_kwargs['timeout'] = config.client.timeout
        if config.client.max_retries is not None:
            client_kwargs['max_retries'] = config.client.max_retries
        if config.client.retry_delay is not None:
            client_kwargs['retry_delay'] = config.client.retry_delay
    client_config = ClientConfig(**client_kwargs)
    client = (
        OllamaClient(host, 120.0, client_config) if use_ollama
        else BaseClient(client_config)
    )
    max_tool_calls = 999
    if config is not None:
        agent = config.phases.get(AGENT_PHASE)
        if agent is not None and agent.max_tool_calls is not None:
            max_tool_calls = agent.max_tool_calls
    harness = ChatHarness(
        client, effective, console, system, show_thinking,
        max_tool_calls=max_tool_calls,
        tools=tools, session=session,
        use_xml=use_xml, effort=effort, perm_hook=perm_hook,
    )
    return harness, client


def _report_turn(
        messages: list[Message], show_thinking: bool, verbose: bool
    ) -> None:
    """Write a completed turn to the output streams in message
        order: assistant content to stdout, and thinking and tool
        calls to stderr, plus tool results when verbose.
    """
    for m in messages:
        if m.role is Role.ASSISTANT:
            if show_thinking and m.thinking:
                print(f"<thought>\n{m.thinking}\n</thought>", file=sys.stderr)
            if m.content:
                print(m.content)
                sys.stdout.flush()
            for tc in m.tool_calls or []:
                print(render_tool_call(tc), file=sys.stderr)
        elif m.role is Role.TOOL and verbose:
            print(
                f"<tool tool_name={m.tool_name} callid={m.call_id}>"
                f"{m.content}</tool>",
                file=sys.stderr,
            )


async def run_chat(
        host: str | None = None, model: str | None = None,
        system: str | None = None, api_key: str | None = None,
        show_thinking: bool | None = None,
        tools: list[ToolDefinition] | None = None,
        use_ollama: bool = False, use_xml: bool = False,
        global_config: bool = False, log_level: str | None = None,
        session_id: str | None = None,
        permissions: list[tuple[str, Permission]] | None = None,
        max_context: int | None = None, *,
        effort: str | None = None, perm_hook: str | None = None,
        compaction_ratio: float | None = None,
        compaction_target: int | None = None,
        config: AppConfig | None = None,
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
        session. `compaction_ratio` and `compaction_target`, when
        given, are written into the session's compaction
        configuration the same way; `compaction_target` overrides
        `compaction_ratio` for the agent phase. `effort`, when
        given, is written into the
        session's `harness` configuration, including when resuming
        an existing session; when omitted the stored effort is
        kept. `perm_hook`, when given, is written into the
        session's `harness` configuration, including when resuming
        an existing session; when omitted the stored value is
        kept. `show_thinking`, when given, overrides the stored
        `show_thinking` value; when omitted the stored value is
        kept, defaulting to showing thinking.
    """
    console = Console(DEFAULT_PROMPT)
    result = await _setup_harness(
        host, model, system, api_key, show_thinking, tools,
        use_ollama, use_xml, global_config, log_level, session_id,
        permissions, max_context, effort, perm_hook, compaction_ratio,
        compaction_target, config, interactive=True, console=console,
    )
    if result is None:
        return
    harness, client = result
    try:
        await harness.run()
    finally:
        console.close()
        await client.close()


async def run_oneshot(
        prompt: str, host: str | None = None, model: str | None = None,
        system: str | None = None, api_key: str | None = None,
        show_thinking: bool | None = None,
        tools: list[ToolDefinition] | None = None,
        use_ollama: bool = False, use_xml: bool = False,
        global_config: bool = False, log_level: str | None = None,
        session_id: str | None = None,
        permissions: list[tuple[str, Permission]] | None = None,
        max_context: int | None = None, *,
        effort: str | None = None, perm_hook: str | None = None,
        compaction_ratio: float | None = None,
        compaction_target: int | None = None,
        config: AppConfig | None = None, verbose: bool = False,
    ) -> int:
    """Run one prompt through the harness non-interactively and
        return a process exit code. Assistant content goes to stdout
        in message order; thinking and tool calls go to stderr, tool
        results only when verbose is on; an error yields a non-zero
        code after the turn's output is reported. No session banner
        is printed.
    """
    console = SilentConsole()
    result = await _setup_harness(
        host, model, system, api_key, show_thinking, tools,
        use_ollama, use_xml, global_config, log_level, session_id,
        permissions, max_context, effort, perm_hook, compaction_ratio,
        compaction_target, config, interactive=False, console=console,
    )
    if result is None:
        return 2
    harness, client = result
    if verbose:
        harness.verbose = True
    since = max((m.sequence for m in harness.history), default=0)
    try:
        error = await harness.run_once(prompt)
    finally:
        console.close()
        await client.close()
    messages = [
        m for m in harness.session.get_history(
            harness.phase, only_since_last_compaction=False
        ) if m.sequence > since and not m.is_compaction
    ]
    _report_turn(messages, harness.show_thinking, harness.verbose)
    if error is not None:
        print(f"[error] {error}", file=sys.stderr)
        return 1
    return 0
