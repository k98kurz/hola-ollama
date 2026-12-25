"""
Tests for the ConsolePort semantic agent-event renderer. Verifies the
exact console bytes produced for each AgentPort event and that the
port gates rendering on its DisplayPolicy (the runner emits everything;
the port decides what is shown).
"""

from hola.cui.basic import ainput
from hola.cui.basic.ainput import (
    BLUE, CYAN, GREEN, MAGENTA, RED, RESET, YELLOW, Console
)
from hola.cui.basic.display import DisplayPolicy
from hola.cui.basic.port import ConsolePort
from hola.helpers import render_tool_call, render_tool_result
from hola.runner import CompactionKind
from hola.session import Session
from hola.session.storage import initialize
from hola.tools.types import ToolCall, ToolCallFunction
from hola.types import Message, ResponseStats, Role
import asyncio
import io
import shutil
import time
import unittest
from pathlib import Path


def make_call(name="echo", call_id="c1", **arguments):
    return ToolCall(
        function=ToolCallFunction(name=name, arguments=arguments),
        call_id=call_id
    )


class TestConsolePort(unittest.IsolatedAsyncioTestCase):
    """Byte-exact rendering of AgentPort events through a Console."""

    def setUp(self):
        self._real_stdout = ainput.stdout
        ainput.stdout = io.StringIO()
        initialize(True)
        self.session = Session(f"test_port_{time.time_ns()}", portable=True)
        self.policy = DisplayPolicy(self.session, "AGENT")
        self.console = Console("you> ")
        self.port = ConsolePort(self.console, self.policy)

    async def asyncTearDown(self):
        ainput.stdout = self._real_stdout
        self.session.delete()
        shutil.rmtree(Path.cwd() / ".hola", ignore_errors=True)

    def capture(self):
        value = ainput.stdout.getvalue()
        ainput.stdout = io.StringIO()
        return value

    async def test_streaming_lifecycle_bytes(self):
        stats = ResponseStats(prompt_tokens=5)
        await self.port.response_start()
        await self.port.thought_start()
        await self.port.assistant_thought("think")
        await self.port.thought_end()
        await self.port.content_start()
        await self.port.assistant_content("hello")
        await self.port.response_stats(stats)
        await self.port.response_end()
        expected = (
            "\n"
            f"{GREEN}<thought>{RESET}\nthink\n{GREEN}</thought>{RESET}\n"
            f"{GREEN}assistant>{RESET} hello"
            f"[stats] {stats}\n"
            "\n"
        )
        assert self.capture() == expected, self.capture()

    async def test_tool_call_separator_only_after_content(self):
        call = make_call(text="hi")
        call2 = make_call(name="other", call_id="c2")
        rendered = f"{YELLOW}{render_tool_call(call)}{RESET}\n"
        await self.port.response_start()
        await self.port.content_start()
        await self.port.assistant_content("x")
        await self.port.tool_call(call)
        await self.port.tool_call(call2)
        assert self.capture() == (
            "\n" + f"{GREEN}assistant>{RESET} x" + "\n" + rendered
            + f"{YELLOW}{render_tool_call(call2)}{RESET}\n"
        )
        await self.port.response_start()
        await self.port.tool_call(call)
        assert self.capture() == "\n" + rendered

    async def test_tool_result_block(self):
        self.policy.verbose = True
        call = make_call(name="echo", call_id="c9", text="hi")
        await self.port.tool_result(call, "echo: hi")
        expected = (
            f"{YELLOW}<tool name=echo callid=c9>\n"
            f"{render_tool_result('echo: hi')}\n</tool>{RESET}\n"
        )
        assert self.capture() == expected, self.capture()

    async def test_assistant_message_bytes(self):
        stats = ResponseStats(prompt_tokens=1)
        call = make_call(text="hi")
        message = Message(
            role=Role.ASSISTANT, content="hello", thinking="think",
            tool_calls=[call], stats=stats
        )
        await self.port.assistant_message(message)
        expected = "\n".join([
            "",
            f"{GREEN}<thought>{RESET}\nthink\n{GREEN}</thought>{RESET}",
            "",
            f"{GREEN}assistant>{RESET} hello",
            f"{YELLOW}{render_tool_call(call)}{RESET}",
            f"[stats] {stats}\n",
        ]) + "\n"
        assert self.capture() == expected, self.capture()

    async def test_replay_history_bytes(self):
        self.policy.verbose = True
        stats = ResponseStats(prompt_tokens=2)
        call = make_call(text="hi")
        messages = [
            Message(role=Role.USER, content="q"),
            Message(role=Role.SYSTEM, content="s"),
            Message(role=Role.ASSISTANT, content="a", thinking="t",
                    tool_calls=[call], stats=stats),
            Message(role=Role.TOOL, content="res", tool_name="echo",
                    call_id="c1"),
            Message(role=Role.ASSISTANT, content="", is_compaction=True),
        ]
        await self.port.replay_history("sysprompt", messages)
        expected = (
            f"{BLUE}[system]{RESET} sysprompt\n\n"
            f"{CYAN}[user]{RESET} q\n\n"
            f"{BLUE}[system]{RESET} s\n\n"
            f"{GREEN}<thought>{RESET}\nt\n{GREEN}</thought>{RESET}\n\n"
            f"{GREEN}[assistant]{RESET} a\n\n"
            f"{YELLOW}{render_tool_call(call)}{RESET}\n"
            f"[stats] {stats}\n\n"
            f"{YELLOW}<tool tool_name=echo callid=c1>res</tool>{RESET}\n\n"
            f"{MAGENTA}[compaction]{RESET} \n\n"
        )
        assert self.capture() == expected, self.capture()

    async def test_compaction_events(self):
        await self.port.compaction_start(CompactionKind.THRESHOLD)
        await self.port.compaction_complete(CompactionKind.THRESHOLD, 1, 100, "sum")
        await self.port.compaction_start(CompactionKind.MANUAL)
        await self.port.compaction_complete(CompactionKind.MANUAL, 2, 200, "sum2")
        await self.port.compaction_error(CompactionKind.THRESHOLD, None)
        await self.port.compaction_error(CompactionKind.THRESHOLD, "bad")
        await self.port.compaction_error(CompactionKind.MANUAL, "bad")
        await self.port.compaction_skipped("compaction skipped; session changed")
        await self.port.compaction_skipped("nothing to compact")
        expected = (
            "[context] threshold reached; compacting...\n"
            "[context] history compacted: "
            "1 message tail preserved, ~100 tokens of context\n"
            "sum\n"
            "Compacting...\n"
            "History compacted: "
            "2 messages tail preserved, ~200 tokens of context\n"
            "sum2\n"
            "[context] compaction error\n"
            "[context] compaction error: bad\n"
            "compaction error: bad\n"
            "compaction skipped; session changed\n"
            "nothing to compact\n"
        )
        assert self.capture() == expected, self.capture()

    async def test_errors_and_loop_limit(self):
        self.policy.verbose = True
        await self.port.turn_error(ValueError("boom"), "trace")
        await self.port.turn_error(ValueError("boom"), None)
        await self.port.loop_limit(3)
        expected = (
            f"{RED}[error] boom{RESET}\n{MAGENTA}trace{RESET}\n"
            f"{RED}[error] boom{RESET}\n"
            "[loop]: max_tool_calls reached or exceeded\n"
        )
        assert self.capture() == expected, self.capture()

    async def test_policy_gates_thinking_stats_and_verbose(self):
        stats = ResponseStats(prompt_tokens=1)
        call = make_call(text="hi")
        self.policy.show_thinking = False
        self.policy.show_stats = False
        await self.port.thought_start()
        await self.port.assistant_thought("hidden")
        await self.port.thought_end()
        await self.port.response_stats(stats)
        await self.port.tool_result(call, "echo: hi")
        assert self.capture() == ""

        self.policy.show_thinking = True
        self.policy.show_stats = True
        self.policy.verbose = True
        await self.port.response_stats(stats)
        await self.port.tool_result(call, "echo: hi")
        out = self.capture()
        assert f"[stats] {stats}" in out and "echo: hi" in out, out

    async def test_permission_round_trip(self):
        task = asyncio.create_task(
            self.port.permission_request("/tmp/x", "rw")
        )
        await asyncio.sleep(0)
        assert self.port.pending
        assert "Permission request: rw on /tmp/x " in self.capture()
        assert self.port.resolve_pending("allow") is True
        assert await task == "allow"
        assert not self.port.pending
        assert self.port.resolve_pending("deny") is False

    async def test_auto_deny_branches(self):
        port = ConsolePort(object(), self.policy)
        assert await port.permission_request("/tmp/y", "r") == "deny_no_input"
        task = asyncio.create_task(
            self.port.permission_request("/tmp/x", "rw")
        )
        await asyncio.sleep(0)
        assert self.port.pending
        assert await self.port.permission_request("/tmp/z", "rw") == "deny_busy"
        assert self.port.pending
        self.port.resolve_pending("allow")
        assert await task == "allow"


if __name__ == "__main__":
    unittest.main()
