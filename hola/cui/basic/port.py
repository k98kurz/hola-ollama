"""Console-backed AgentPort: renders semantic agent events as ANSI
output on a `Console`. Owns all presentation policy: which events
render is decided here from a `DisplayPolicy`, never by the runner.
"""

from .ainput import (
    BLUE, CYAN, GREEN, MAGENTA, RED, RESET, YELLOW, Console
)
from .display import DisplayPolicy
from hola.helpers import render_tool_call, render_tool_result
from hola.runner import CompactionKind, PermissionDecision
from hola.tools.types import ToolCall
from hola.types import Message, ResponseStats, Role
import asyncio


class ConsolePort:
    """Renders `AgentPort` events to a terminal `Console`, gated by a
        `DisplayPolicy`.
    """
    def __init__(self, console: Console, policy: DisplayPolicy) -> None:
        self.console = console
        self.policy = policy
        self._separator_armed = False
        self._pending_approval: tuple[str, asyncio.Future] | None = None

    @property
    def pending(self) -> bool:
        """Whether a permission request is awaiting a decision."""
        return self._pending_approval is not None

    def resolve_pending(self, decision: PermissionDecision) -> bool:
        """Resolve a pending permission request; False if none."""
        if self._pending_approval is None:
            return False
        future = self._pending_approval[-1]
        if not future.done():
            future.set_result(decision)
        return True

    async def response_start(self) -> None:
        self._separator_armed = False
        await self.console.write_line("")

    async def thought_start(self) -> None:
        if self.policy.show_thinking:
            await self.console.write_stream(f"{GREEN}<thought>{RESET}\n")

    async def assistant_thought(self, text: str) -> None:
        if self.policy.show_thinking:
            self._separator_armed = True
            await self.console.write_stream(text)

    async def thought_end(self) -> None:
        if self.policy.show_thinking:
            await self.console.write_stream(f"\n{GREEN}</thought>{RESET}\n")

    async def content_start(self) -> None:
        await self.console.write_stream(f"{GREEN}assistant>{RESET} ")

    async def assistant_content(self, text: str) -> None:
        self._separator_armed = True
        await self.console.write_stream(text)

    async def tool_call(self, call: ToolCall) -> None:
        if self._separator_armed:
            self._separator_armed = False
            await self.console.write_stream("\n")
        await self.console.write_stream(
            f"{YELLOW}{render_tool_call(call)}{RESET}\n"
        )

    async def tool_result(self, call: ToolCall, result: str) -> None:
        if not self.policy.verbose:
            return
        await self.console.write_stream(
            f"{YELLOW}<tool name={call.function.name} "
            f"callid={call.call_id}>\n"
            f"{render_tool_result(result)}\n</tool>{RESET}\n"
        )

    async def response_stats(self, stats: ResponseStats) -> None:
        if not self.policy.show_stats:
            return
        await self.console.write_stream(f"[stats] {stats}", done=True)

    async def assistant_message(self, message: Message) -> None:
        lines = [""]
        if message.thinking and self.policy.show_thinking:
            lines.append(
                f"{GREEN}<thought>{RESET}\n{message.thinking}\n"
                f"{GREEN}</thought>{RESET}")
            lines.append("")
        if message.content:
            lines.append(f"{GREEN}assistant>{RESET} {message.content}")
        for tc in message.tool_calls or []:
            lines.append(f"{YELLOW}{render_tool_call(tc)}{RESET}")
        if message.stats and self.policy.show_stats:
            lines.append(f"[stats] {message.stats}\n")
        await self.console.write_line("\n".join(lines))

    async def response_end(self) -> None:
        await self.console.write_stream("", done=True)

    async def turn_error(self, error: object, detail: str | None) -> None:
        await self.console.write_stream(f"{RED}[error] {error}{RESET}\n")
        if detail and self.policy.verbose:
            await self.console.write_stream(f"{MAGENTA}{detail}{RESET}\n")

    async def loop_limit(self, max_tool_calls: int) -> None:
        await self.console.write_line(
            "[loop]: max_tool_calls reached or exceeded"
        )

    async def compaction_start(self, kind: CompactionKind) -> None:
        text = (
            "[context] threshold reached; compacting...\n"
            if kind is CompactionKind.THRESHOLD else "Compacting...\n"
        )
        await self.console.write_stream(text)

    async def compaction_complete(
            self, kind: CompactionKind, tail: int, approx_tokens: int,
            summary: str
        ) -> None:
        noun = "message" if tail == 1 else "messages"
        stats = (
            f"{tail} {noun} tail preserved, "
            f"~{approx_tokens} tokens of context"
        )
        prefix = (
            "[context] history compacted: "
            if kind is CompactionKind.THRESHOLD else "History compacted: "
        )
        await self.console.write_stream(prefix + stats + "\n")
        if kind is CompactionKind.THRESHOLD:
            await self.console.write_stream(summary, done=True)
        else:
            await self.console.write_stream(summary + "\n")

    async def compaction_error(
            self, kind: CompactionKind, error: str | None
        ) -> None:
        if error is None:
            await self.console.write_stream("[context] compaction error\n")
        elif kind is CompactionKind.THRESHOLD:
            await self.console.write_stream(
                f"[context] compaction error: {error}\n"
            )
        else:
            await self.console.write_stream(f"compaction error: {error}\n")

    async def compaction_skipped(self, reason: str) -> None:
        await self.console.write_stream(reason + "\n")

    async def replay_history(
            self, system: str | None, messages: list[Message]
        ) -> None:
        if system:
            await self.console.write_line(f"{BLUE}[system]{RESET} {system}\n")
        for m in messages:
            if m.is_compaction:
                await self.console.write_line(
                    f"{MAGENTA}[compaction]{RESET} {m.content}\n"
                )
            elif m.role is Role.SYSTEM:
                await self.console.write_line(
                    f"{BLUE}[system]{RESET} {m.content}\n"
                )
            elif m.role is Role.USER:
                await self.console.write_line(
                    f"{CYAN}[user]{RESET} {m.content}\n"
                )
            elif m.role is Role.ASSISTANT:
                if m.thinking and self.policy.show_thinking:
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
                        f"{YELLOW}{render_tool_call(tc)}{RESET}"
                    )
                if m.stats and self.policy.show_stats:
                    await self.console.write_line(f"[stats] {m.stats}\n")
            elif m.role is Role.TOOL and self.policy.verbose:
                await self.console.write_line(
                    f"{YELLOW}<tool tool_name={m.tool_name} "
                    f"callid={m.call_id}>{m.content}</tool>{RESET}\n"
                )

    async def permission_request(
            self, path: str, modes: str
        ) -> PermissionDecision:
        if not hasattr(self.console, "ainput"):
            return "deny_no_input"
        if self._pending_approval is not None:
            return "deny_busy"
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending_approval = (path, future)
        try:
            await self.console.write_line(
                f"Permission request: {modes} on {path} "
                f"(/allow | /allow once | /deny)"
            )
            return await future
        finally:
            self._pending_approval = None
