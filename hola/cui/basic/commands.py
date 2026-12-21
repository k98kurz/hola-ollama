"""
Built-in slash command definitions for the basic chat harness,
plus the small parsing helpers they rely on.
"""

from logging import getLevelName
from pathlib import Path
from typing import TYPE_CHECKING
from hola.context import calculate_context_size
from hola.helpers import render_tool_result
from hola.logger import get_log_level, set_log_level
from hola.permissions import Permission
from hola.session import (
    DEFAULT_MAX_CONTEXT, Session, autocompact, check_context_threshold,
    create_session, delete_session, get_target, get_threshold,
    list_sessions_with_names, session_exists
)
from hola.session.exceptions import SessionNotFoundError
from hola.tools.core import execute_tool_call
from hola.tools.types import ToolCall, ToolCallFunction
from hola.types import Message, RollbackEntry, Role, SessionProtocol
import asyncio
import json

if TYPE_CHECKING:
    from .harness import ChatHarness


async def confirm_create_session(session_id: str) -> bool:
    """Prompt the user on stdin to create a missing session. Returns
        True unless the answer is `n` or `no`; EOF is treated as a
        refusal.
    """
    try:
        answer = await asyncio.to_thread(
            input, f"Session \"{session_id}\" not found. Create it? [Y/n]: "
        )
    except EOFError:
        return False
    return answer.strip().lower() not in ("n", "no")


def parse_mode(mode: str) -> int | None:
    """Parse an `rwx` letter combination or a single octal digit into
        a permission value. Returns `None` when invalid.
    """
    if not mode:
        return None
    if len(mode) == 1 and mode in "01234567":
        return int(mode)
    value = 0
    for char in mode:
        if char == "r":
            value |= 4
        elif char == "w":
            value |= 2
        elif char == "x":
            value |= 1
        else:
            return None
    return value


def resolve_target(path: str, cwd: str) -> Path:
    """Resolve a path argument against `cwd` when it is relative."""
    path_obj = Path(path)
    if not path_obj.is_absolute():
        path_obj = Path(cwd) / path_obj
    return path_obj


def strip_quotes(path: str) -> str:
    """Remove one matched pair of surrounding quotes, if present.
        Unbalanced or interior quotes are left alone.
    """
    if len(path) >= 2 and path[0] == path[-1] and path[0] in ('"', "'"):
        return path[1:-1]
    return path


def write_default_model(
        session: SessionProtocol, model: str, *, overwrite: bool = False
    ) -> str:
    """Write `model` as `models.DEFAULT` in the session config and
        persist it. An existing default is kept unless `overwrite`
        is set. Returns the resulting default model name.
    """
    config = session.config
    models = config.get('models', {})
    if overwrite or not models.get('DEFAULT'):
        models['DEFAULT'] = model
    config['models'] = models
    session.config = config
    return models['DEFAULT']


def configure_new_session(
        session: Session, model: str,
        max_context: dict[str, int] | None = None,
        phase_instructions: dict[str, str] | None = None,
        harness: dict[str, object] | None = None
    ) -> None:
    """Write `models.DEFAULT` into a freshly created session's config
        so that compaction resolves the harness model, and seed
        `max_context`, `phase_instructions`, and `harness` when
        provided. Sessions loaded from the database keep their
        existing config untouched.
    """
    write_default_model(session, model)
    if max_context is not None:
        config = session.config
        config['max_context'] = dict(max_context)
        session.config = config
    if phase_instructions is not None:
        config = session.config
        config['phase_instructions'] = dict(phase_instructions)
        session.config = config
    if harness is not None:
        config = session.config
        config['harness'] = dict(harness)
        session.config = config


def _param_schema_type(v: dict) -> str:
    if 'type' in v:
        return v['type']
    if 'anyOf' in v:
        return 'anyOf'
    if 'items' in v:
        return 'array'
    if 'properties' in v:
        return 'object'
    return 'any'


async def refuse_if_busy(harness: "ChatHarness") -> bool:
    """Write the busy refusal and return True when the worker is
        mid-turn; otherwise do nothing and return False.
    """
    if not harness._processing:
        return False
    await harness.console.write_line("cannot while the agent is running")
    return True


def _carry_max_context(harness: "ChatHarness") -> dict[str, int] | None:
    """Return the current session's `max_context` config so a
        replacement session inherits it.
    """
    return harness.session.config.get('max_context') or None


def _carry_phase_instructions(harness: "ChatHarness") -> dict[str, str] | None:
    """Return the current session's `phase_instructions` config so a
        replacement session inherits it.
    """
    return harness.session.config.get('phase_instructions') or None


def _carry_harness_config(harness: "ChatHarness") -> dict[str, object] | None:
    """Return the current session's `harness` config so a
        replacement session inherits it.
    """
    return harness.session.config.get('harness') or None


def _capture_marks(
        session: SessionProtocol, messages: list[Message]
    ) -> dict[str, list[str]]:
    """For each compaction message among `messages`, read the IDs
        of the rows it has marked as compacted. Read-only; the
        caller buffers the result before clearing the marks so a
        rollforward can restore the exact set instead of
        re-deriving it from sequences.
    """
    marks = {}
    for m in messages:
        if m.is_compaction:
            marks[m.id] = session.get_compacted_marks(m.id)
    return marks


async def _show_context_config(harness: "ChatHarness") -> None:
    """Write the effective context configuration for the harness
        phase along with the current context size.
    """
    session = harness.session
    phase = harness.phase
    max_context = session.config.get('max_context', {}).get(phase)
    threshold = get_threshold(session, phase)
    target = get_target(session, phase)
    size = calculate_context_size(session.get_history(phase))
    if max_context is None:
        max_line = f'max_context: {DEFAULT_MAX_CONTEXT} (default)'
    else:
        max_line = f'max_context: {max_context}'
    over = ''
    if check_context_threshold(session, phase):
        over = ' (over threshold)'
    for line in [
        f'phase: {phase}',
        max_line,
        f'threshold: {threshold:g}',
        f'target: {target:g}',
        f'context: {size} tokens{over}',
    ]:
        await harness.console.write_line(line)


def register_slash_commands(harness: "ChatHarness") -> None:
    """Register the built-in slash commands on `harness`."""
    @harness.slash("quit", "quit the harness")
    def quit(_: str):
        return True

    @harness.slash(
        "cancel", "cancel the agent turn, background tool calls, "
        "or both: /cancel [all|turn|tool]"
    )
    async def cancel(text: str):
        parts = text.split()
        scope = parts[1] if len(parts) > 1 else "all"
        if len(parts) > 2 or scope not in ("all", "turn", "tool"):
            await harness.console.write_line(
                "usage: /cancel [all|turn|tool]"
            )
            return
        if scope in ("all", "turn"):
            harness._worker_task.cancel()
            harness._worker_task = asyncio.create_task(harness._worker())
        if scope in ("all", "tool"):
            for task in harness._bg_tasks:
                task.cancel()
        if scope == "all":
            harness.resolve_pending_approval("deny")
            harness._pending_approval = None

    @harness.slash("allow", "approve a pending permission request")
    async def allow(text: str):
        parts = text.split()
        if len(parts) > 2 or (len(parts) == 2 and parts[1] != "once"):
            await harness.console.write_line("usage: /allow [once]")
            return
        decision = "allow_once" if len(parts) == 2 else "allow"
        if not harness.resolve_pending_approval(decision):
            await harness.console.write_line(
                "no pending permission request"
            )

    @harness.slash("deny", "deny a pending permission request")
    async def deny(text: str):
        if len(text.split()) > 1:
            await harness.console.write_line("usage: /deny")
            return
        if not harness.resolve_pending_approval("deny"):
            await harness.console.write_line(
                "no pending permission request"
            )

    @harness.slash(
        "perm", "manage file permissions: /perm "
        "[list|grant <path> <mode>|rm <path>]"
    )
    async def perm(text: str):
        """Manages session file permissions. Paths may contain
            spaces verbatim; one matched pair of surrounding
            quotes is stripped. The mode must be the last
            space-separated token.
        """
        parts = text.split(maxsplit=2)
        sub = parts[1] if len(parts) > 1 else "list"
        rest = parts[2].strip() if len(parts) > 2 else ""
        if sub == "list":
            perms = harness.session.file_permissions
            if not perms:
                await harness.console.write_line(
                    "no permissions configured"
                )
            for path, modes in perms.items():
                mode = "".join(
                    letter for letter, key in (
                        ("r", "read"), ("w", "write"), ("x", "execute")
                    ) if modes[key]
                )
                await harness.console.write_line(f"  {mode or '-'} {path}")
            await harness.console.write_line(
                "defaults: temp rwx, cwd r, elsewhere none"
            )
            return
        if sub == "grant":
            head, sep, mode = rest.rpartition(' ')
            path_str = strip_quotes(head.strip())
            if not sep or not path_str:
                await harness.console.write_line(
                    "usage: /perm grant <path> <mode>"
                )
                return
            value = parse_mode(mode)
            if value is None:
                await harness.console.write_line(
                    "invalid mode: use rwx letters or 0-7"
                )
                return
            target = resolve_target(path_str, harness.session.cwd)
            harness.session.set_permission(str(target), Permission(value))
            await harness.console.write_line(f"granted {value} on {target}")
            return
        if sub == "rm":
            path_str = strip_quotes(rest)
            if not path_str:
                await harness.console.write_line("usage: /perm rm <path>")
                return
            target = resolve_target(path_str, harness.session.cwd)
            if harness.session.remove_permission(str(target)):
                await harness.console.write_line(f"removed {target}")
            else:
                await harness.console.write_line(
                    f"no permission entry for {target}"
                )
            return
        await harness.console.write_line(
            "usage: /perm [list|grant <path> <mode>|rm <path>]"
        )

    @harness.slash(
        "settings", "show settings with `/settings [key]` or `/settings`"
    )
    async def settings(text: str):
        settings = {
            "stream": harness.stream_response,
            "thinking": harness.show_thinking,
            "verbose": harness.verbose,
            "system": harness.system,
            "effort": harness.effort,
            "stats": harness.show_stats,
        }
        parts = text.split()
        if len(parts) == 2:
            flag = parts[1]
            if flag in settings:
                await harness.console.write_line(f"{flag}: {settings[flag]}")
            return
        for k,v in settings.items():
            await harness.console.write_line(f"{k}: {v}")

    @harness.slash("stream", "toggle response streaming")
    async def toggle_streaming(_: str):
        harness.stream_response = not harness.stream_response
        await harness.console.write_line(
            "Response streaming enabled" if harness.stream_response else
            "Response streaming disabled"
        )

    @harness.slash("thinking", "toggle show thinking")
    async def toggle_thinking(_: str):
        harness.show_thinking = not harness.show_thinking
        await harness.console.write_line(
            "Thinking shown" if harness.show_thinking else "Thinking hidden"
        )

    @harness.slash("system", "change or view the system prompt")
    async def system(text: str):
        text = text[7:].strip()
        if text:
            harness.system = text
        await harness.console.write_line(f"System prompt: {harness.system}")

    @harness.slash("effort", "view or change the reasoning effort level")
    async def effort(text: str):
        text = text[7:].strip()
        if text:
            harness.effort = text
        await harness.console.write_line(f"Reasoning effort: {harness.effort}")

    @harness.slash("noeffort", "unset the reasoning effort")
    def noeffort(_: str):
        harness.effort = None

    @harness.slash("stats", "toggle show stats")
    async def stats(_: str):
        harness.show_stats = not harness.show_stats
        await harness.console.write_line(
            "Stats shown" if harness.show_stats else "Stats hidden"
        )

    @harness.slash("rollback", "rollback the message history one turn")
    async def rollback(_: str):
        if await refuse_if_busy(harness):
            return
        if not harness.history:
            await harness.console.write_line("nothing to roll back")
            return
        history = harness.history
        session = harness.session
        user_indices = [
            i for i, m in enumerate(history) if m.role is Role.USER
        ]
        if user_indices:
            rollback_to = user_indices[-1]
            removed = history[rollback_to:]
            marks = _capture_marks(session, removed)
            harness.rollback_buffer.append(RollbackEntry(removed, marks))
            session.clear_history(
                phase=harness.phase,
                after_sequence=history[rollback_to].sequence - 1,
            )
            for compaction_id in marks:
                session.clear_compacted_marks(compaction_id)
            harness.history = history[:rollback_to]
            if rollback_to:
                await harness.console.write_line("rolled back one turn")
            else:
                await harness.console.write_line(
                    "roll back cleared history"
                )
            return
        if history[0].is_compaction:
            boundary = history[0]
            removed = list(history)
            marks = _capture_marks(session, removed)
            harness.rollback_buffer.append(RollbackEntry(removed, marks))
            session.clear_history(
                phase=harness.phase,
                after_sequence=boundary.sequence - 1,
            )
            for compaction_id in marks:
                session.clear_compacted_marks(compaction_id)
            harness.history = session.get_history(harness.phase)
            restored = sum(1 for m in harness.history if not m.is_compaction)
            await harness.console.write_line(
                f"rolled back past compaction; "
                f"{restored} messages restored"
            )
            return
        removed = list(history)
        marks = _capture_marks(session, removed)
        harness.rollback_buffer.append(RollbackEntry(removed, marks))
        session.clear_history(phase=harness.phase)
        for compaction_id in marks:
            session.clear_compacted_marks(compaction_id)
        harness.history = []
        await harness.console.write_line("roll back cleared history")

    @harness.slash(
        "rollforward", "reapply the messages removed by the last rollback"
    )
    async def rollforward(_: str):
        if await refuse_if_busy(harness):
            return
        if not harness.rollback_buffer:
            await harness.console.write_line("nothing to roll forward")
            return
        entry = harness.rollback_buffer[-1]
        harness.session.restore_messages(harness.phase, entry.messages)
        for compaction_id, message_ids in entry.marks.items():
            harness.session.set_compacted_marks(
                compaction_id, message_ids
            )
        harness.rollback_buffer.pop()
        harness.history = harness.session.get_history(harness.phase)
        await harness.console.write_line(
            f"rolled forward {len(entry.messages)} messages"
        )

    @harness.slash("reprint", "reprint message history")
    async def reprint(_: str):
        await harness.reprint()

    @harness.slash("tool", "attempt a tool call")
    async def tool(text: str):
        text = text[5:].strip()
        if text:
            parts = text.split()
            name = parts[0]
            args_str = text[len(name)+1:]
            try:
                arguments = json.loads(args_str) if args_str else {}
            except json.JSONDecodeError:
                arguments = {}
                for p in parts[1:]:
                    if "=" in p:
                        k, v = p.split("=", 1)
                        arguments[k] = v
                    else:
                        arguments[f"arg{len(arguments)}"] = p
            async def run_tool():
                try:
                    tc = ToolCall(ToolCallFunction(name, arguments))
                    result = await execute_tool_call(
                        tc, harness.session, {t.name for t in harness.tools}
                    )
                except Exception as e:
                    result = e
                await harness.console.write_line(
                    render_tool_result(result)
                )

            task = asyncio.create_task(run_tool())
            harness._bg_tasks.add(task)
            task.add_done_callback(harness._bg_tasks.discard)
            return

        lines = []
        for t in harness.tools:
            params = {
                k: _param_schema_type(v)
                for k, v in t.parameters['properties'].items()
            }
            lines.append(f"{t.name}: {json.dumps(params, indent=1)}")
        await harness.console.write_line("\n".join(lines))

    @harness.slash("clear", "clear the current session's history")
    async def clear(_: str):
        if await refuse_if_busy(harness):
            return
        harness.history.clear()
        harness.rollback_buffer.clear()
        harness.session.clear_history(phase=harness.phase)
        await harness.console.write_line("Session history cleared")

    @harness.slash(
        "compact", "compact history into a summary: /compact [context]"
    )
    async def compact(text: str):
        if await refuse_if_busy(harness):
            return
        await harness.console.write_line("Compacting...")
        args = text[8:].strip()
        kwargs = {'request': args} if args else {}
        result, error = await autocompact(
            harness.session, harness.client, harness.phase,
            force=True, **kwargs
        )
        if error is not None:
            await harness.console.write_line(f"compaction error: {error}")
        if result is None:
            await harness.console.write_line("nothing to compact")
            return
        harness.history = harness.session.get_history(harness.phase)
        harness.rollback_buffer.clear()
        await harness.console.write_line("History compacted:")
        await harness.console.write_line(result.content)

    @harness.slash(
        "config", "show or set session config: /config "
        "[context [max|threshold|target {tokens}]]"
    )
    async def config(text: str):
        parts = text.split()
        group = parts[1] if len(parts) > 1 else ''
        if group and group != 'context':
            await harness.console.write_line(
                "unknown config group; available: context"
            )
            return
        if len(parts) <= 2:
            await _show_context_config(harness)
            return
        usage = "usage: /config context [max|threshold|target {tokens}]"
        knob = parts[2]
        if  (   len(parts) != 4
                or knob not in ('max', 'threshold', 'target')
            ):
            await harness.console.write_line(usage)
            return
        if await refuse_if_busy(harness):
            return
        try:
            tokens = int(parts[3])
        except ValueError:
            await harness.console.write_line("tokens must be a number")
            return
        if tokens <= 0:
            await harness.console.write_line("tokens must be positive")
            return
        config = harness.session.config
        if knob == 'max':
            max_context = dict(config.get('max_context', {}))
            max_context[harness.phase] = tokens
            config['max_context'] = max_context
        elif knob == 'threshold':
            config['context_threshold'] = tokens
        else:
            targets = dict(config.get('context_compaction_target', {}))
            targets[harness.phase] = tokens
            config['context_compaction_target'] = targets
        harness.session.config = config
        await _show_context_config(harness)

    @harness.slash("new", "start a new session")
    async def new(_: str):
        if await refuse_if_busy(harness):
            return
        portable = harness.session.portable
        sess = create_session(portable=portable)
        configure_new_session(
            sess, harness.model, _carry_max_context(harness),
            _carry_phase_instructions(harness),
            _carry_harness_config(harness)
        )
        await harness.rebind_session(sess)
        await harness.console.write_line(
            f"started new session {sess.session_id}"
        )

    @harness.slash(
        "session", "manage sessions: /session "
        "[list|name {str}|rm {id}|switch {id}]"
    )
    async def session(text: str):
        portable = harness.session.portable
        parts = text.split(maxsplit=2)
        sub = parts[1] if len(parts) > 1 else ""
        if (   sub in ("name", "rm", "switch")
                and await refuse_if_busy(harness)
            ):
            return
        if not sub:
            pairs = list_sessions_with_names(portable)
            await harness.console.write_line(
                f"current: {harness.session.session_id}"
            )
            await harness.console.write_line(f"sessions: {len(pairs)}")
            await harness.console.write_line("recent:")
            for sid, name in sorted(pairs)[-5:]:
                await harness.console.write_line(f"  {sid} {name or ''}")
            return
        if sub == "list":
            pairs = list_sessions_with_names(portable)
            if not pairs:
                await harness.console.write_line("no sessions")
                return
            for sid, name in sorted(pairs):
                await harness.console.write_line(f"  {sid} {name or ''}")
            return
        if sub == "name":
            if len(parts) == 2:
                await harness.console.write_line(
                    f"name: {harness.session.name or ''}"
                )
                return
            harness.session.name = parts[2]
            await harness.console.write_line(f"name set to {parts[2]}")
            return
        if sub == "rm":
            if len(parts) < 3:
                await harness.console.write_line("usage: /session rm {id}")
                return
            target = parts[2]
            try:
                delete_session(target, portable)
            except SessionNotFoundError:
                await harness.console.write_line(
                    f"session '{target}' not found"
                )
                return
            if target == harness.session.session_id:
                new = create_session(portable=portable)
                configure_new_session(
                    new, harness.model, _carry_max_context(harness),
                    _carry_phase_instructions(harness),
                    _carry_harness_config(harness)
                )
                await harness.rebind_session(new)
                await harness.console.write_line(
                    f"deleted {target}; started new session "
                    f"{new.session_id}"
                )
            else:
                await harness.console.write_line(f"deleted {target}")
            return
        if sub == "switch":
            if len(parts) < 3:
                await harness.console.write_line(
                    "usage: /session switch {id}"
                )
                return
            target = parts[2]
            if target == harness.session.session_id:
                await harness.console.write_line(
                    f"already on session {target}"
                )
                return
            existed = session_exists(target, portable)
            if not existed:
                if not await confirm_create_session(target):
                    return
            new = Session(target, portable=portable)
            if not existed:
                configure_new_session(
                    new, harness.model, _carry_max_context(harness),
                    _carry_phase_instructions(harness),
                    _carry_harness_config(harness)
                )
            await harness.rebind_session(new)
            await harness.console.write_line(f"switched to session {target}")
            return
        await harness.console.write_line(
            "usage: /session [list|name [str]|rm {id}|switch {id}]"
        )

    @harness.slash("block", "enter block input mode")
    async def toggle_block_input(_: str):
        return await harness._handle_block_request()

    @harness.slash("verbose", "toggle verbose output (tool call results)")
    async def toggle_verbose(_: str):
        harness.verbose = not harness.verbose
        await harness.console.write_line(
            "Verbose enabled" if harness.verbose else "Verbose disabled"
        )

    @harness.slash(
        "log", "get or set the log level: /log "
        "[debug|info|warning|error|critical]"
    )
    async def log(text: str):
        parts = text.split()
        if len(parts) == 1:
            name = getLevelName(get_log_level())
            await harness.console.write_line(f"Log level: {name}")
            return
        elif len(parts) == 2:
            try:
                set_log_level(parts[1].lower())
            except ValueError:
                pass
            else:
                await harness.console.write_line(
                    f"Log level set to {parts[1].upper()}"
                )
                return
        await harness.console.write_line(
            "Usage: /log [debug|info|warning|error|critical]"
        )

    @harness.slash("steer", "interject during tool loops")
    async def steer(text: str):
        msg = text[6:].strip()
        if msg:
            harness.rollback_buffer.clear()
            if harness.queue.empty():
                harness.queue.put_nowait(
                    Message(role=Role.USER, content=msg)
                )
            else:
                harness.queue._queue.appendleft(
                    Message(role=Role.USER, content=msg)
                )
            await harness.console.write_line(f"steered: {msg}")
        harness._steer = True

    @harness.slash("queue", "show queued prompts")
    async def show_queue(_: str):
        items = list(harness.queue._queue)
        if not items:
            await harness.console.write_line("queue is empty")
            return
        for i, msg in enumerate(items, 1):
            await harness.console.write_line(f"{i}: {msg.content}")

    @harness.slash("nvm", "remove a queued prompt and cancel steering")
    @harness.slash("nevermind", "remove a queued prompt and cancel steering")
    async def nvm(text: str):
        harness._steer = False
        items = harness.queue._queue
        if not items:
            await harness.console.write_line("queue is empty")
            return
        parts = text.split()
        if len(parts) < 2:
            removed = items.pop()
            await harness.console.write_line(
                f"removed queued prompt: {removed.content}"
            )
            return
        try:
            idx = int(parts[1])
        except ValueError:
            await harness.console.write_line("index must be a number")
            return
        if idx < 1 or idx > len(items):
            await harness.console.write_line("invalid index")
            return
        del items[idx - 1]
        await harness.console.write_line(
            f"removed queued prompt {idx}"
        )

    @harness.slash("help", "show slash command help")
    @harness.slash("?", "show slash command help")
    async def help(text: str):
        commands = {
            k: v[1] or v[0].__doc__ or v[0].__name__
            for k, v in harness.slash_commands.items()
        }
        parts = text.strip().split()
        if len(parts) == 2:
            cmd = parts[1]
            cmd = f"/{cmd}" if cmd[0] != "/" else cmd
            if cmd in commands:
                await harness.console.write_line(f"{cmd}: {commands[cmd]}")
            return
        for k,v in commands.items():
            await harness.console.write_line(f"{k}: {v}")
