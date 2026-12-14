from .ainput import (
    BlockRequest, Console, RED, MAGENTA, BLUE, GREEN, CYAN, RESET, YELLOW
)
from .response_fsm import ResponseFSM, ResponseEvent, ResponseState
from collections.abc import AsyncGenerator
from dataclasses import fields
from logging import getLevelName
from pathlib import Path
from typing import Awaitable, Callable
from hola.client import BaseClient
from hola.errors import type_assert, value_assert
from hola.helpers import render_tool_result
from hola.logger import get_log_level, log_method_calls, set_log_level
from hola.permissions import Permission
from hola.prompts.adapters import (
    tool_enabled_chat_adapter, xml_workaround_chat_adapter
)
from hola.session import (
    Session, create_session, delete_session, list_sessions_with_names,
    session_exists
)
from hola.session.exceptions import SessionNotFoundError
from hola.tools.compat import process_assistant_message
from hola.tools.core import execute_tool_call
from hola.tools.types import ToolCall, ToolCallFunction, ToolDefinition
from hola.types import (
    ChatResponse, ChatResponseChunk, Message, ResponseStats, Role, SessionProtocol
)
import asyncio
import contextlib
import json
import traceback


AGENT_PHASE = "AGENT"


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


@log_method_calls
class ChatHarness:
    """Sequential chat loop fed by an asynchronous input queue."""
    def __init__(
            self, client: BaseClient, model: str, console: Console,
            system: str = "", show_thinking: bool = False,
            tools: list[ToolDefinition] | None = None, max_tool_calls: int = 999,
            session: SessionProtocol | None = None, use_xml: bool = False,
            phase: str = AGENT_PHASE,
        ) -> None:
        """Initialize the harness. An optional `system` message is
            placed at the start of the conversation. When `session`
            is provided, history is loaded from the database under
            `phase` at startup and every message is persisted as it
            is produced.
        """
        self.client = client
        self.model = model
        self.console = console
        self.history: list[Message] = []
        self.queue: asyncio.Queue[Message] = asyncio.Queue()
        self._worker_task: asyncio.Task | None = None
        self._bg_tasks: set[asyncio.Task] = set()
        self.system = system
        self.show_thinking = show_thinking
        tools = tools or []
        type_assert(isinstance(tools, list), "tools must be list[ToolDefinition]")
        type_assert(
            all(isinstance(t, ToolDefinition) for t in tools),
            "tools must be list[ToolDefinition]"
        )
        self.tools = tools
        type_assert(isinstance(max_tool_calls, int), "max_tool_calls must be int")
        value_assert(max_tool_calls > 0, "max_tool_calls must be positive")
        self.max_tool_calls = max_tool_calls
        self.session = session
        self.phase = phase
        self._pending_approval: tuple[
            str, int, int, asyncio.Future
        ] | None = None
        if self.session is not None:
            self.session.set_permission_hook(self._permission_hook)
            self.history.extend(self.session.get_history(self.phase))
        self.use_xml = use_xml
        self.verbose = False
        self.response_fsm = ResponseFSM()
        self._register_response_hooks()
        self.stream_response = True
        self.slash_commands = {}
        self._register_slash_commands()
        self.effort = None
        self.show_stats = True
        self._steer = False
        self._processing = False

    def slash(self, command: str, description: str = ''):
        """Decorator for registering a slash command. Calls
            `register_slash_command` under the hood.
        """
        def wrap(fn: Callable):
            self.register_slash_command(command, fn, description)
            return fn
        return wrap

    def register_slash_command(
            self, command: str,
            fn: Callable[[str], bool | None | Awaitable[bool | None]],
            description: str = ''
        ) -> None:
        """Register an additional slash command. `command` is the name
            without the leading slash; `fn` receives the full command
            line text.
        """
        self.slash_commands[f"/{command}"] = (fn, description)

    def _register_slash_commands(self):
        @self.slash("quit", "quit the harness")
        def quit(_: str):
            return True

        @self.slash(
            "cancel", "cancel the agent turn, background tool calls, "
            "or both: /cancel [all|turn|tool]"
        )
        async def cancel(text: str):
            parts = text.split()
            scope = parts[1] if len(parts) > 1 else "all"
            if len(parts) > 2 or scope not in ("all", "turn", "tool"):
                await self.console.write_line(
                    "usage: /cancel [all|turn|tool]"
                )
                return
            if scope in ("all", "turn"):
                self._worker_task.cancel()
                self._worker_task = asyncio.create_task(self._worker())
            if scope in ("all", "tool"):
                for task in self._bg_tasks:
                    task.cancel()
            if scope == "all":
                self.resolve_pending_approval("deny")
                self._pending_approval = None

        @self.slash("allow", "approve a pending permission request")
        async def allow(text: str):
            parts = text.split()
            if len(parts) > 2 or (len(parts) == 2 and parts[1] != "once"):
                await self.console.write_line("usage: /allow [once]")
                return
            decision = "allow_once" if len(parts) == 2 else "allow"
            if not self.resolve_pending_approval(decision):
                await self.console.write_line(
                    "no pending permission request"
                )

        @self.slash("deny", "deny a pending permission request")
        async def deny(text: str):
            if len(text.split()) > 1:
                await self.console.write_line("usage: /deny")
                return
            if not self.resolve_pending_approval("deny"):
                await self.console.write_line(
                    "no pending permission request"
                )

        @self.slash(
            "perm", "manage file permissions: /perm "
            "[list|grant <path> <mode>|rm <path>]"
        )
        async def perm(text: str):
            """Manages session file permissions. Paths may contain
                spaces verbatim; one matched pair of surrounding
                quotes is stripped. The mode must be the last
                space-separated token.
            """
            if self.session is None:
                await self.console.write_line("no session configured")
                return
            parts = text.split(maxsplit=2)
            sub = parts[1] if len(parts) > 1 else "list"
            rest = parts[2].strip() if len(parts) > 2 else ""
            if sub == "list":
                perms = self.session.file_permissions
                if not perms:
                    await self.console.write_line(
                        "no permissions configured"
                    )
                for path, modes in perms.items():
                    mode = "".join(
                        letter for letter, key in (
                            ("r", "read"), ("w", "write"), ("x", "execute")
                        ) if modes[key]
                    )
                    await self.console.write_line(f"  {mode or '-'} {path}")
                await self.console.write_line(
                    "defaults: temp rwx, cwd r, elsewhere none"
                )
                return
            if sub == "grant":
                head, sep, mode = rest.rpartition(' ')
                path_str = strip_quotes(head.strip())
                if not sep or not path_str:
                    await self.console.write_line(
                        "usage: /perm grant <path> <mode>"
                    )
                    return
                value = parse_mode(mode)
                if value is None:
                    await self.console.write_line(
                        "invalid mode: use rwx letters or 0-7"
                    )
                    return
                target = resolve_target(path_str, self.session.cwd)
                self.session.set_permission(str(target), Permission(value))
                await self.console.write_line(f"granted {value} on {target}")
                return
            if sub == "rm":
                path_str = strip_quotes(rest)
                if not path_str:
                    await self.console.write_line("usage: /perm rm <path>")
                    return
                target = resolve_target(path_str, self.session.cwd)
                if self.session.remove_permission(str(target)):
                    await self.console.write_line(f"removed {target}")
                else:
                    await self.console.write_line(
                        f"no permission entry for {target}"
                    )
                return
            await self.console.write_line(
                "usage: /perm [list|grant <path> <mode>|rm <path>]"
            )

        @self.slash(
            "settings", "show settings with `/settings [key]` or `/settings`"
        )
        async def settings(text: str):
            settings = {
                "stream": self.stream_response,
                "thinking": self.show_thinking,
                "verbose": self.verbose,
                "system": self.system,
                "effort": self.effort,
                "stats": self.show_stats,
            }
            parts = text.split()
            if len(parts) == 2:
                flag = parts[1]
                if flag in settings:
                    await self.console.write_line(f"{flag}: {settings[flag]}")
                return
            for k,v in settings.items():
                await self.console.write_line(f"{k}: {v}")

        @self.slash("stream", "toggle response streaming")
        async def toggle_streaming(_: str):
            self.stream_response = not self.stream_response
            await self.console.write_line(
                "Response streaming enabled" if self.stream_response else
                "Response streaming disabled"
            )

        @self.slash("thinking", "toggle show thinking")
        async def toggle_thinking(_: str):
            self.show_thinking = not self.show_thinking
            await self.console.write_line(
                "Thinking shown" if self.show_thinking else "Thinking hidden"
            )

        @self.slash("system", "change or view the system prompt")
        async def system(text: str):
            text = text[7:].strip()
            if text:
                self.system = text
            await self.console.write_line(f"System prompt: {self.system}")

        @self.slash("effort", "view or change the reasoning effort level")
        async def effort(text: str):
            text = text[7:].strip()
            if text:
                self.effort = text
            await self.console.write_line(f"Reasoning effort: {self.effort}")

        @self.slash("noeffort", "unset the reasoning effort")
        def noeffort(_: str):
            self.effort = None

        @self.slash("stats", "toggle show stats")
        async def stats(_: str):
            self.show_stats = not self.show_stats
            await self.console.write_line(
                "Stats shown" if self.show_stats else "Stats hidden"
            )

        @self.slash("rollback", "rollback the message history one turn")
        async def rollback(_: str):
            if await self._refuse_if_busy():
                return
            if not self.history:
                await self.console.write_line("nothing to roll back")
                return
            user_messages = []
            for i, m in enumerate(self.history):
                if m.role is Role.USER:
                    user_messages.append(i)
            if len(user_messages) < 2:
                self.history.clear()
                if self.session is not None:
                    self.session.clear_history(phase=self.phase)
                await self.console.write_line("roll back cleared history")
                return
            rollback_to = user_messages[-1]
            if self.session is not None:
                self.session.clear_history(
                    phase=self.phase,
                    after_sequence=self.history[rollback_to].sequence - 1,
                )
            self.history = [
                m for i, m in enumerate(self.history)
                if i < rollback_to
            ]
            await self.console.write_line("rolled back one turn")

        @self.slash("reprint", "reprint message history")
        async def reprint(_: str):
            await self.reprint()

        @self.slash("tool", "attempt a tool call")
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
                            tc, self.session, {t.name for t in self.tools}
                        )
                    except Exception as e:
                        result = e
                    await self.console.write_line(
                        render_tool_result(result)
                    )

                task = asyncio.create_task(run_tool())
                self._bg_tasks.add(task)
                task.add_done_callback(self._bg_tasks.discard)
                return

            lines = []
            for t in self.tools:
                params = {
                    k: _param_schema_type(v)
                    for k, v in t.parameters['properties'].items()
                }
                lines.append(f"{t.name}: {json.dumps(params, indent=1)}")
            await self.console.write_line("\n".join(lines))

        @self.slash("clear", "clear the current session's history")
        async def clear(_: str):
            if await self._refuse_if_busy():
                return
            self.history.clear()
            if self.session is not None:
                self.session.clear_history(phase=self.phase)
            await self.console.write_line("Session history cleared")

        @self.slash("new", "start a new session")
        async def new(_: str):
            if await self._refuse_if_busy():
                return
            portable = self.session.portable if self.session else True
            sess = create_session(portable=portable)
            await self.rebind_session(sess)
            await self.console.write_line(
                f"started new session {sess.session_id}"
            )

        @self.slash(
            "session", "manage sessions: /session "
            "[list|name {str}|rm {id}|switch {id}]"
        )
        async def session(text: str):
            if self.session is None:
                await self.console.write_line("no session configured")
                return
            portable = self.session.portable
            parts = text.split(maxsplit=2)
            sub = parts[1] if len(parts) > 1 else ""
            if (   sub in ("name", "rm", "switch")
                    and await self._refuse_if_busy()
                ):
                return
            if not sub:
                pairs = list_sessions_with_names(portable)
                await self.console.write_line(
                    f"current: {self.session.session_id}"
                )
                await self.console.write_line(f"sessions: {len(pairs)}")
                await self.console.write_line("recent:")
                for sid, name in sorted(pairs)[-5:]:
                    await self.console.write_line(f"  {sid} {name or ''}")
                return
            if sub == "list":
                pairs = list_sessions_with_names(portable)
                if not pairs:
                    await self.console.write_line("no sessions")
                    return
                for sid, name in sorted(pairs):
                    await self.console.write_line(f"  {sid} {name or ''}")
                return
            if sub == "name":
                if len(parts) == 2:
                    await self.console.write_line(
                        f"name: {self.session.name or ''}"
                    )
                    return
                self.session.name = parts[2]
                await self.console.write_line(f"name set to {parts[2]}")
                return
            if sub == "rm":
                if len(parts) < 3:
                    await self.console.write_line("usage: /session rm {id}")
                    return
                target = parts[2]
                try:
                    delete_session(target, portable)
                except SessionNotFoundError:
                    await self.console.write_line(
                        f"session '{target}' not found"
                    )
                    return
                if target == self.session.session_id:
                    new = create_session(portable=portable)
                    await self.rebind_session(new)
                    await self.console.write_line(
                        f"deleted {target}; started new session "
                        f"{new.session_id}"
                    )
                else:
                    await self.console.write_line(f"deleted {target}")
                return
            if sub == "switch":
                if len(parts) < 3:
                    await self.console.write_line(
                        "usage: /session switch {id}"
                    )
                    return
                target = parts[2]
                if target == self.session.session_id:
                    await self.console.write_line(
                        f"already on session {target}"
                    )
                    return
                if not session_exists(target, portable):
                    if not await confirm_create_session(target):
                        return
                new = Session(target, portable=portable)
                await self.rebind_session(new)
                await self.console.write_line(f"switched to session {target}")
                return
            await self.console.write_line(
                "usage: /session [list|name [str]|rm {id}|switch {id}]"
            )

        @self.slash("block", "enter block input mode")
        async def toggle_block_input(_: str):
            return await self._handle_block_request()

        @self.slash("verbose", "toggle verbose output (tool call results)")
        async def toggle_verbose(_: str):
            self.verbose = not self.verbose
            await self.console.write_line(
                "Verbose enabled" if self.verbose else "Verbose disabled"
            )

        @self.slash(
            "log", "get or set the log level: /log "
            "[debug|info|warning|error|critical]"
        )
        async def log(text: str):
            parts = text.split()
            if len(parts) == 1:
                name = getLevelName(get_log_level())
                await self.console.write_line(f"Log level: {name}")
                return
            elif len(parts) == 2:
                try:
                    set_log_level(parts[1].lower())
                except ValueError:
                    pass
                else:
                    await self.console.write_line(
                        f"Log level set to {parts[1].upper()}"
                    )
                    return
            await self.console.write_line(
                "Usage: /log [debug|info|warning|error|critical]"
            )

        @self.slash("steer", "interject during tool loops")
        async def steer(text: str):
            msg = text[6:].strip()
            if msg:
                if self.queue.empty():
                    self.queue.put_nowait(
                        Message(role=Role.USER, content=msg)
                    )
                else:
                    self.queue._queue.appendleft(
                        Message(role=Role.USER, content=msg)
                    )
                await self.console.write_line(f"steered: {msg}")
            self._steer = True

        @self.slash("queue", "show queued prompts")
        async def show_queue(_: str):
            items = list(self.queue._queue)
            if not items:
                await self.console.write_line("queue is empty")
                return
            for i, msg in enumerate(items, 1):
                await self.console.write_line(f"{i}: {msg.content}")

        @self.slash("nvm", "remove a queued prompt and cancel steering")
        @self.slash("nevermind", "remove a queued prompt and cancel steering")
        async def nvm(text: str):
            self._steer = False
            items = self.queue._queue
            if not items:
                await self.console.write_line("queue is empty")
                return
            parts = text.split()
            if len(parts) < 2:
                removed = items.pop()
                await self.console.write_line(
                    f"removed queued prompt: {removed.content}"
                )
                return
            try:
                idx = int(parts[1])
            except ValueError:
                await self.console.write_line("index must be a number")
                return
            if idx < 1 or idx > len(items):
                await self.console.write_line("invalid index")
                return
            del items[idx - 1]
            await self.console.write_line(
                f"removed queued prompt {idx}"
            )

        @self.slash("help", "show slash command help")
        @self.slash("?", "show slash command help")
        async def help(text: str):
            commands = {
                k: v[1] or v[0].__doc__ or v[0].__name__
                for k, v in self.slash_commands.items()
            }
            parts = text.strip().split()
            if len(parts) == 2:
                cmd = parts[1]
                cmd = f"/{cmd}" if cmd[0] != "/" else cmd
                if cmd in commands:
                    await self.console.write_line(f"{cmd}: {commands[cmd]}")
                return
            for k,v in commands.items():
                await self.console.write_line(f"{k}: {v}")

    async def _refuse_if_busy(self) -> bool:
        """Write the busy refusal and return True when the worker is
            mid-turn; otherwise do nothing and return False.
        """
        if not self._processing:
            return False
        await self.console.write_line("cannot while the agent is running")
        return True

    async def handle_slash_command(self, text: str) -> bool | None:
        command = text.split()[0]
        if command not in self.slash_commands:
            await self.console.write_line(f"unrecognized slash command: {command}\n")
            return
        res = self.slash_commands[command][0](text)
        if asyncio.iscoroutine(res):
            res = await res
        await self.console.write_line("")
        return res

    def resolve_pending_approval(self, decision: str) -> bool:
        """Resolve a pending approval future with `decision`.
            Returns False when no request is pending.
        """
        if self._pending_approval is None:
            return False
        future = self._pending_approval[-1]
        if not future.done():
            future.set_result(decision)
        return True

    async def _permission_hook(
            self, path: str, requested: int, current: int
        ) -> tuple[bool, list[str]]:
        """Ask the user to approve missing permission bits. Writes a
            prompt, then waits for `/allow`, `/allow once`, or `/deny`.
            A plain approval persists the new bits on the session.
        """
        if self._pending_approval is not None:
            return (False, ["another permission request is pending"])
        missing = requested & ~current
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        request = (path, requested, current, future)
        self._pending_approval = request
        try:
            modes = "".join(
                letter for letter, bit in (("r", 4), ("w", 2), ("x", 1))
                if missing & bit
            )
            await self.console.write_line(
                f"Permission request: {modes} on {path} "
                f"(/allow | /allow once | /deny)"
            )
            decision = await future
        finally:
            if self._pending_approval is request:
                self._pending_approval = None
        if decision == "allow":
            self.session.set_permission(path, Permission(current | requested))
            return (True, [])
        if decision == "deny":
            return (False, ["user denied"])
        return (True, [])

    def _register_response_hooks(self) -> None:
        """Register transition hooks on the response FSM for tag and
            prefix side effects.
        """
        for transition in self.response_fsm.rules:
            if transition.on_event == ResponseEvent.WRITE_THOUGHT:
                self.response_fsm.add_transition_hook(
                    transition, self._open_thought_hook
                )
            if transition.from_state is ResponseState.THINKING:
                self.response_fsm.add_transition_hook(
                    transition, self._close_thought_hook
                )
            if transition.on_event is ResponseEvent.WRITE_CONTENT:
                self.response_fsm.add_transition_hook(
                    transition, self._write_prefix_hook
                )
            if  (   transition.on_event is ResponseEvent.CALL_TOOL
                    and transition.from_state in (
                        ResponseState.THINKING, ResponseState.WRITING_CONTENT
                    )
                ):
                self.response_fsm.add_transition_hook(
                    transition, self._call_tool_hook
                )

    async def _open_thought_hook(
            self, transition, context: dict, data: object
        ) -> None:
        if context.get("show_thinking"):
            await context["console"].write_stream(f"{GREEN}<thought>{RESET}\n")

    async def _close_thought_hook(
            self, transition, context: dict, data: object
        ) -> None:
        if context.get("show_thinking"):
            await context["console"].write_stream(f"\n{GREEN}</thought>{RESET}\n")

    async def _write_prefix_hook(
            self, transition, context: dict, data: object
        ) -> None:
        await context["console"].write_stream(f"{GREEN}assistant>{RESET} ")

    async def _call_tool_hook(
            self, transition, context: dict, data: object
        ) -> None:
        if context.get("stream_response"):
            await context["console"].write_stream("\n")

    async def submit(self, text: str) -> None:
        """Queue a user message for the worker."""
        self.queue.put_nowait(Message(role=Role.USER, content=text))
        await self.console.write_line("\n")

    async def rebind_session(self, session: SessionProtocol) -> None:
        """Switch the active session, reload the phase history from
            it, and reprint the conversation.
        """
        self.session = session
        session.set_permission_hook(self._permission_hook)
        self.resolve_pending_approval("deny")
        self._pending_approval = None
        self.history = session.get_history(self.phase)
        await self.reprint()

    async def run(self) -> None:
        """Read input until `/quit` or EOF. The worker is cancelled
            immediately when input ends. Restored database history
            is reprinted before the input loop starts.
        """
        if self.history:
            await self.reprint()
        self._worker_task = asyncio.create_task(self._worker())

        try:
            while True:
                line = await self.console.ainput()

                if line is None:
                    break

                if isinstance(line, BlockRequest):
                    if await self._handle_block_request():
                        break
                    continue

                line = line.strip()

                if len(line) and line[0] == "/":
                    if await self.handle_slash_command(line):
                        break
                    continue

                if line:
                    await self.submit(line)
        finally:
            self._worker_task.cancel()
            for task in self._bg_tasks:
                task.cancel()

            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task

            await asyncio.gather(*self._bg_tasks, return_exceptions=True)
            self._worker_task = None

    async def _handle_block_request(self) -> bool | None:
        await self.console.write_line(
            "<Block input mode active; use Ctrl-D to submit>"
        )
        block_text = await self.console.ainput_block()
        if block_text is None:
            return
        block_text = block_text.strip()
        if not block_text: return
        if block_text[0] == "/":
            return await self.handle_slash_command(block_text)
        else:
            await self.submit(block_text)

    async def _worker(self) -> None:
        """Process queued messages one at a time so that history stays
            strictly ordered, streaming assistant output.
        """
        while True:
            message = await self.queue.get()
            self._processing = True
            try:
                await self._process_message(message)
            finally:
                self._processing = False
                self.queue.task_done()

    async def _process_message(self, message: Message) -> None:
        """Process one queued user message through the chat and tool
            loop, persisting every message to the session database.
        """
        self._steer = False
        self.history.append(message)
        saved = None
        if self.session is not None:
            saved = self.session.add_message(
                self.model, self.phase, message
            )
            message.sequence = saved.sequence
        stream_response = self.stream_response

        i = 0
        while i < self.max_tool_calls:
            if self._steer and not self.queue.empty():
                self._steer = False
                break

            if self.use_xml:
                request = xml_workaround_chat_adapter(
                    phase_instructions=self.system or "",
                    messages=list(self.history),
                    tools=self.tools,
                    model_name=self.model,
                )
            else:
                request = tool_enabled_chat_adapter(
                    phase_instructions=self.system or "",
                    messages=list(self.history),
                    tools=self.tools,
                    model_name=self.model,
                )
            request.stream = stream_response
            request.options.reasoning_effort = self.effort

            try:
                response = await self.client.chat(request)

                if stream_response:
                    assistant = await self._stream_response(response)
                else:
                    assistant = await self._print_response(response)

            except asyncio.CancelledError:
                raise
            except Exception as error:
                self.history.pop()
                if saved is not None:
                    self.session.clear_history(
                        phase=self.phase,
                        after_sequence=saved.sequence - 1,
                    )
                await self.console.write_stream(
                    f"{RED}[error] {error}{RESET}\n"
                )
                if self.verbose:
                    await self.console.write_stream(
                        f"{MAGENTA}{traceback.format_exc()}{RESET}\n"
                    )
                break

            self.history.append(assistant)
            if self.session is not None:
                self.session.add_message(
                    self.model, self.phase, assistant
                )

            if not assistant.tool_calls:
                break

            for tc in assistant.tool_calls:
                i += 1
                try:
                    result = await execute_tool_call(
                        tc, self.session, {t.name for t in self.tools}
                    )
                except Exception as error:
                    result = f"Tool execution error: {error}"
                if self.verbose:
                    await self.console.write_stream(
                        f"{YELLOW}"
                        f"<tool name={tc.function.name} "
                        f"callid={tc.call_id}>\n"
                        f"{render_tool_result(result)}\n</tool>{RESET}\n"
                    )
                tool_message = Message(
                    role=Role.TOOL,
                    content=render_tool_result(result),
                    tool_name=tc.function.name,
                    call_id=tc.call_id,
                )
                self.history.append(tool_message)
                if self.session is not None:
                    saved_tool = self.session.add_message(
                        self.model, self.phase, tool_message
                    )
                    tool_message.sequence = saved_tool.sequence

        self._steer = False

        if i >= self.max_tool_calls:
            await self.console.write_line(
                "[loop]: max_tool_calls reached or exceeded"
            )

    async def _stream_response(
            self, stream: AsyncGenerator[ChatResponseChunk, None],
        ) -> Message:
        """Stream a chat response to the console, returning the
            assistant message. Thinking arrives before content; the
            first content chunk closes thinking and opens the assistant
            prefix.
        """
        await self.console.write_line("")
        show_thinking = self.show_thinking
        thinking_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        last_chunk: ChatResponseChunk | None = None
        fsm = self.response_fsm
        fsm.context["console"] = self.console
        fsm.context["stream_response"] = self.stream_response
        fsm.context["show_thinking"] = show_thinking
        fsm.reset()
        stats = ResponseStats()

        try:
            async for chunk in stream:
                thinking = chunk.message.thinking or None
                content = chunk.message.content or ""
                stats += chunk.stats

                if thinking:
                    thinking_parts.append(thinking)
                if show_thinking and thinking:
                    await fsm.input(ResponseEvent.WRITE_THOUGHT)
                    if fsm.current is ResponseState.THINKING:
                        await self.console.write_stream(thinking)

                if chunk.message.tool_calls and not self.use_xml:
                    await fsm.input(ResponseEvent.CALL_TOOL)
                    tool_calls = chunk.message.tool_calls

                    tc_lines = []
                    for tc in tool_calls:
                        tc_lines.append(
                            f"{YELLOW}<call id={tc.call_id} "
                            f"name={tc.function.name} "
                            f"args={json.dumps(tc.function.arguments)} />{RESET}"
                        )
                    if fsm.current is ResponseState.CALLING_TOOLS:
                        await self.console.write_stream("\n".join(tc_lines) + "\n")

                if content:
                    await fsm.input(ResponseEvent.WRITE_CONTENT)
                    if fsm.current is ResponseState.WRITING_CONTENT:
                        await self.console.write_stream(content)
                        content_parts.append(content)

                if chunk.done:
                    break
        except Exception as e:
            await self.console.write_stream(f"{RED}[error] {e}{RESET}\n")
            if self.verbose:
                await self.console.write_stream(
                    f"{MAGENTA}{traceback.format_exc()}{RESET}\n"
                )
        finally:
            await fsm.input(ResponseEvent.END_RESPONSE)
            await self.console.write_stream("", done=True)

        if stats.prompt_tokens and stats.prompt_duration:
            stats.prompt_tps = stats.prompt_tokens / stats.prompt_duration
        if stats.output_tokens and stats.output_duration:
            stats.output_tps = stats.output_tokens / stats.output_duration

        thinking = "".join(thinking_parts) or None
        content = "".join(content_parts)
        if self.use_xml:
            content, tool_calls = process_assistant_message(content, self.tools)
        if self.show_stats and stats:
            await self.console.write_stream(f"[stats] {stats}", done=True)

        return Message(
            role=Role.ASSISTANT,
            content=content,
            thinking=thinking,
            tool_calls=tool_calls,
            stats=stats,
        )

    async def _print_response(self, response: ChatResponse) -> Message:
        """Print a non-streaming chat response to the console, returning
            the assistant message.
        """
        thinking = response.message.thinking or None
        content = response.message.content or ""
        if self.use_xml:
            content, tool_calls = process_assistant_message(content, self.tools)
        else:
            tool_calls = response.message.tool_calls or []

        lines = [""]
        if thinking and self.show_thinking:
            lines.append(
                f"{GREEN}<thought>{RESET}\n{thinking}\n{GREEN}</thought>{RESET}")
            lines.append("")

        if content:
            lines.append(f"{GREEN}assistant>{RESET} {content}")

        for tc in tool_calls:
            lines.append(
                f"{YELLOW}<call id={tc.call_id} "
                f"name={tc.function.name} "
                f"args={json.dumps(tc.function.arguments)} />{RESET}"
            )

        stats = response.stats
        if self.show_stats:
            lines.append(f"[stats] {stats}\n")

        await self.console.write_line("\n".join(lines))

        return Message(
            role=Role.ASSISTANT,
            content=content,
            thinking=thinking,
            tool_calls=tool_calls,
            stats=stats,
        )

    async def reprint(self):
        if self.system:
            await self.console.write_line(f"{BLUE}[system]{RESET} {self.system}\n")
        for m in self.history:
            if m.role is Role.SYSTEM:
                await self.console.write_line(f"{BLUE}[system]{RESET} {m.content}\n")
            elif m.role is Role.USER:
                await self.console.write_line(f"{CYAN}[user]{RESET} {m.content}\n")
            elif m.role is Role.ASSISTANT:
                if m.thinking and self.show_thinking:
                    await self.console.write_line(
                        f"{GREEN}<thought>{RESET}\n{m.thinking}\n"
                        f"{GREEN}</thought>{RESET}\n"
                    )
                if m.content:
                    await self.console.write_line(
                        f"{GREEN}[assistant]{RESET} {m.content}\n"
                    )
                for tc in m.tool_calls or []:
                    await self.console.write_line(
                        f"{YELLOW}<call id={tc.call_id} name={tc.function.name} "
                        f"args={json.dumps(tc.function.arguments)} />{RESET}"
                    )
                if m.stats and self.show_stats:
                    await self.console.write_line(f"[stats] {m.stats}\n")
            elif m.role is Role.TOOL and self.verbose:
                await self.console.write_line(
                    f"{YELLOW}<tool tool_name={m.tool_name} "
                    f"callid={m.call_id}>{m.content}</tool>{RESET}\n"
                )
