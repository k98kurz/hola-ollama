"""
Tests for the non-interactive `run_oneshot` entry point: it drives a
single turn (tool loop included) against the harness with a silent
console, writes assistant content to stdout, routes thinking and tool
calls to stderr (tool results only when verbose), prints no session
banner or ANSI escapes, and returns a non-zero exit code when the
turn fails.
"""

from contextlib import redirect_stderr, redirect_stdout, suppress
from hola.cui.basic import AGENT_PHASE
from hola.cui.basic.chat import run_oneshot
from hola.session import Session
from hola.session.exceptions import SessionNotFoundError
from hola.session.storage import initialize
from hola.tools import get_tool, tool
from hola.types import Message, Role
from pathlib import Path
import asyncio
import importlib.util
import io
import time
import unittest


_scripts = Path(__file__).resolve().parent.parent / 'scripts'
_spec = importlib.util.spec_from_file_location(
    'fake_server', _scripts / 'fake_server.py'
)
fake_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fake_server)

TEST_MODEL = "granite4.1:3b"
NO_TOOLS_CONTROL = "0,0,1,0"
THINKING_CONTROL = "0,2,1,0"
TOOL_CONTROL = '0,0,1,1,run_echo {"text": "hi"}'
THINKING_TOOL_CONTROL = '0,2,1,1,run_echo {"text": "hi"}'
FAILING_CONTROL = "0,0,2,0\nfail_after=1"
DEAD_HOST = "http://127.0.0.1:1"


@tool(name="run_echo", description="Echo the input text")
async def echo_tool(text: str) -> str:
    """Return the text prefixed with `echo:`."""
    return f"echo: {text}"


class TestRunOnewshot(unittest.IsolatedAsyncioTestCase):
    """End-to-end `run_oneshot` tests against the fake inference
        server. Sessions use explicit IDs and are deleted after each
        test, following the database harness tests' pattern.
    """
    @classmethod
    def setUpClass(cls):
        cls.server, cls.thread = fake_server.start_server(
            port=0, server_format="ollama"
        )
        host, port = cls.server.server_address[:2]
        cls.url = f"http://{host}:{port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        initialize(True)
        self.session_id = f"test_run_{time.time_ns()}"
        Session(self.session_id, portable=True)
        self.out = io.StringIO()
        self.err = io.StringIO()

    async def asyncTearDown(self):
        with suppress(SessionNotFoundError):
            Session(self.session_id, portable=True).delete()

    async def call_run(
            self, prompt: str, system: str = NO_TOOLS_CONTROL,
            show_thinking: bool | None = None, host: str | None = None,
            timeout: int = 10, verbose: bool = False, **kwargs
        ) -> int:
        with redirect_stdout(self.out), redirect_stderr(self.err):
            return await asyncio.wait_for(
                run_oneshot(
                    prompt, host or self.url, TEST_MODEL, system, None,
                    show_thinking, use_ollama=True, verbose=verbose,
                    session_id=self.session_id, **kwargs
                ), timeout
            )

    async def test_run_writes_content_to_stdout(self):
        code = await self.call_run("hello")
        assert code == 0, code
        out = self.out.getvalue()
        assert "content" in out, out
        assert "session:" not in out, out
        assert "\x1b" not in out, out

    async def test_run_tool_calls_to_stderr(self):
        tools = [get_tool("run_echo")]
        code = await self.call_run(
            "run the loop", system=TOOL_CONTROL, tools=tools
        )
        assert code == 0, code
        assert "run_echo" in self.err.getvalue(), self.err.getvalue()
        history = Session(self.session_id, portable=True).get_history(
            AGENT_PHASE
        )
        assert [m.role for m in history] == [
            Role.USER, Role.ASSISTANT, Role.TOOL, Role.ASSISTANT,
        ], history

    async def test_run_reports_every_assistant_message(self):
        """All assistant content reaches stdout, and thinking, tool
            calls, and verbose-gated tool results reach stderr in
            message order.
        """
        code = await self.call_run(
            "run the loop", system=THINKING_TOOL_CONTROL,
            show_thinking=True, tools=[get_tool("run_echo")],
            verbose=True,
        )
        assert code == 0, code
        out = self.out.getvalue()
        err = self.err.getvalue()
        assert out.count("content") == 2, out
        marks = [
            err.index("<thought>"), err.index("<call "),
            err.index("<tool tool_name=run_echo"),
        ]
        assert marks == sorted(marks), err

    async def test_run_hides_tool_results_without_verbose(self):
        """Tool results reach stderr only when verbose is active,
            while tool calls are always reported.
        """
        code = await self.call_run(
            "run the loop", system=THINKING_TOOL_CONTROL,
            show_thinking=True, tools=[get_tool("run_echo")],
        )
        assert code == 0, code
        err = self.err.getvalue()
        assert "<call " in err, err
        assert "<tool " not in err, err

    async def test_run_reports_turn_after_compaction(self):
        """A turn that triggers autocompaction still reports its own
            messages instead of the compacted history window.
        """
        session = Session(self.session_id, portable=True)
        for i in range(8):
            session.add_message(
                TEST_MODEL, AGENT_PHASE,
                Message(role=Role.USER, content=f"old {i} " * 200),
            )
        code = await self.call_run(
            "new prompt", max_context=1000, compaction_target=10
        )
        assert code == 0, code
        assert "content" in self.out.getvalue(), self.out.getvalue()

    async def test_run_thinking_to_stderr(self):
        code = await self.call_run(
            "think", system=THINKING_CONTROL, show_thinking=True
        )
        assert code == 0, code
        assert "thought" in self.err.getvalue(), self.err.getvalue()

    async def test_run_suppresses_thinking(self):
        code = await self.call_run(
            "think", system=THINKING_CONTROL, show_thinking=False
        )
        assert code == 0, code
        assert "thought" not in self.err.getvalue(), self.err.getvalue()

    async def test_run_failure_exits_nonzero(self):
        code = await self.call_run("hello", host=DEAD_HOST, timeout=30)
        assert code != 0, code
        assert "error" in self.err.getvalue().lower(), self.err.getvalue()

    async def test_run_reports_content_before_stream_failure(self):
        """A stream truncated mid-turn still reports the content
            collected so far before exiting non-zero.
        """
        code = await self.call_run("hello", system=FAILING_CONTROL)
        assert code != 0, code
        out = self.out.getvalue()
        assert "content" in out, out
        assert "error" in self.err.getvalue().lower(), self.err.getvalue()


if __name__ == "__main__":
    unittest.main()
