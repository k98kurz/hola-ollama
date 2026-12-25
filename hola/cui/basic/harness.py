from .ainput import BlockRequest, Console
from .commands import register_slash_commands
from .display import DisplayPolicy
from .port import ConsolePort
from collections.abc import Awaitable, Callable
from hola.client import BaseClient
from hola.logger import log_method_calls
from hola.runner import AgentRunner, CompactJob
from hola.tools.types import ToolDefinition
from hola.types import Message, SessionProtocol
from hola.workqueue import WorkQueue
import asyncio


AGENT_PHASE = "AGENT"


@log_method_calls
class ChatHarness:
    """TTY facade over `AgentRunner`: owns the `Console`, the input
        loop, block mode, the slash-command registry, and the
        `DisplayPolicy`. All agent output flows runner -> port ->
        console; the port reads presentation policy from the
        `DisplayPolicy`, never from the runner.
    """
    def __init__(
            self, client: BaseClient, model: str, console: Console,
            system: str | None = None, show_thinking: bool | None = None,
            tools: list[ToolDefinition] | None = None,
            max_tool_calls: int = 999, *,
            session: SessionProtocol, use_xml: bool = False,
            phase: str = AGENT_PHASE, effort: str | None = None,
            perm_hook: str | None = None,
        ) -> None:
        """Initialize the harness. A `system` prompt, when given, is
            written into the session config under `phase_instructions`
            for `phase`, overwriting any stored value; when omitted
            the stored prompt is kept. History is loaded from the
            `session` database under `phase` at startup.
        """
        self.console = console
        self.display = DisplayPolicy(session, phase)
        if show_thinking is not None:
            self.display.show_thinking = show_thinking
        self.port = ConsolePort(console, self.display)
        self.slash_commands = {}
        self.runner = AgentRunner(
            client, self.port, session, phase, model,
            system=system, tools=tools,
            max_tool_calls=max_tool_calls, use_xml=use_xml,
            effort=effort, perm_hook=perm_hook,
        )
        register_slash_commands(self)

    @property
    def session(self) -> SessionProtocol:
        """The active session."""
        return self.runner.session

    @property
    def phase(self) -> str:
        """The active phase name."""
        return self.runner.phase

    @property
    def history(self) -> list[Message]:
        """The phase message history."""
        return self.runner.history

    @history.setter
    def history(self, value: list[Message]) -> None:
        self.runner.history = value

    @property
    def tools(self) -> list[ToolDefinition]:
        """The registered tool definitions."""
        return self.runner.tools

    @property
    def queue(self) -> WorkQueue[Message | CompactJob]:
        """The worker input queue."""
        return self.runner.queue

    @property
    def rollback_buffer(self) -> list[Message]:
        """The buffered rollback messages."""
        return self.runner.rollback_buffer

    async def rebind_session(self, session: SessionProtocol) -> None:
        """Switch the active session on the runner and display."""
        self.display.session = session
        await self.runner.rebind_session(session)

    async def run_once(self, text: str) -> BaseException | None:
        """Run one prompt through the worker to completion."""
        return await self.runner.run_once(text)

    async def reprint(self) -> None:
        """Replay history through the port."""
        await self.runner.reprint()

    def spawn_background(self, coro) -> asyncio.Task:
        """Run `coro` as a tracked background task."""
        return self.runner.spawn_background(coro)

    def cancel_turn(self) -> None:
        """Cancel the running worker and spawn a replacement."""
        self.runner.cancel_turn()

    def cancel_background(self) -> None:
        """Cancel all background tasks."""
        self.runner.cancel_background()

    @property
    def model(self) -> str:
        """The active model name from the session config."""
        return self.runner.model

    @property
    def system(self) -> str:
        """The system prompt for `phase`."""
        return self.runner.system

    @system.setter
    def system(self, value: str) -> None:
        self.runner.system = value

    @property
    def show_thinking(self) -> bool:
        """Whether thinking is shown."""
        return self.display.show_thinking

    @show_thinking.setter
    def show_thinking(self, value: bool) -> None:
        self.display.show_thinking = value

    @property
    def stream_response(self) -> bool:
        """Whether responses stream."""
        return self.runner.stream_response

    @stream_response.setter
    def stream_response(self, value: bool) -> None:
        self.runner.stream_response = value

    @property
    def verbose(self) -> bool:
        """Whether verbose output is shown."""
        return self.display.verbose

    @verbose.setter
    def verbose(self, value: bool) -> None:
        self.display.verbose = value

    @property
    def show_stats(self) -> bool:
        """Whether stats are shown."""
        return self.display.show_stats

    @show_stats.setter
    def show_stats(self, value: bool) -> None:
        self.display.show_stats = value

    @property
    def effort(self) -> str | None:
        """The reasoning effort level."""
        return self.runner.effort

    @effort.setter
    def effort(self, value: str | None) -> None:
        self.runner.effort = value

    @property
    def perm_hook(self) -> str:
        """How missing permission bits are handled."""
        return self.runner.perm_hook

    @perm_hook.setter
    def perm_hook(self, value: str) -> None:
        self.runner.perm_hook = value

    @property
    def processing(self) -> bool:
        """Whether the worker is mid-turn."""
        return self.runner.processing

    @processing.setter
    def processing(self, value: bool) -> None:
        self.runner.processing = value

    @property
    def steering(self) -> bool:
        """Whether a steering interjection is pending."""
        return self.runner.steering

    @steering.setter
    def steering(self, value: bool) -> None:
        self.runner.steering = value

    @property
    def has_pending_approval(self) -> bool:
        """Whether a permission request awaits a decision."""
        return self.port.pending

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

    async def handle_slash_command(self, text: str) -> bool | None:
        command = text.split()[0]
        if command not in self.slash_commands:
            await self.console.write_stream(
                f"unrecognized slash command: {command}\n" + "\n"
            )
            return
        res = self.slash_commands[command][0](text)
        if asyncio.iscoroutine(res):
            res = await res
        await self.console.write_stream("\n")
        return res

    def resolve_pending_approval(self, decision: str) -> bool:
        """Resolve a pending approval with `decision`. Returns
            False when no request is pending.
        """
        return self.port.resolve_pending(decision)

    def deny_pending(self) -> None:
        """Deny and clear any pending permission request."""
        self.resolve_pending_approval("deny")

    async def submit(self, text: str) -> None:
        """Queue a user message and echo a blank line."""
        await self.runner.submit(text)
        await self.console.write_line("\n")

    async def run(self) -> None:
        """Read input until `/quit` or EOF. The worker is cancelled
            immediately when input ends. Restored database history
            is reprinted before the input loop starts.
        """
        if self.runner.history:
            await self.reprint()
        self.runner.spawn_worker()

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
            await self.runner.shutdown_worker()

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
