"""
Tests for the AgentRunner core loop driven through a recording
AgentPort: no Console, no ANSI, no mocks. Inference comes from the
fake server in scripts/ (or a dead URL where no chat happens).
"""

from hola.ollama.client import OllamaClient
from hola.runner import AgentRunner, CompactionKind
from hola.session import Session
from hola.session.storage import initialize
from hola.tools import get_tool, tool
from hola.tools.types import ToolCall, ToolCallFunction
from hola.types import Message, ResponseStats, Role
from pathlib import Path
import importlib.util
import shutil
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
THINKING_CONTROL = "0,1,1,0"
TOOL_CONTROL = '0,0,1,2,runner_echo {"text": "hi"}'
DEAD_URL = "http://127.0.0.1:1"


@tool(name="runner_echo", description="Echo the input text")
async def echo_tool(text: str) -> str:
    """Return the text prefixed with `echo:`."""
    return f"echo: {text}"


class RecordingPort:
    """Real AgentPort implementation recording semantic events."""

    def __init__(self, decision: str = "allow") -> None:
        self.events: list[tuple[str, tuple]] = []
        self.decision = decision

    def _rec(self, name: str, *args) -> None:
        self.events.append((name, args))

    async def response_start(self) -> None:
        self._rec("response_start")

    async def thought_start(self) -> None:
        self._rec("thought_start")

    async def assistant_thought(self, text: str) -> None:
        self._rec("assistant_thought", text)

    async def thought_end(self) -> None:
        self._rec("thought_end")

    async def content_start(self) -> None:
        self._rec("content_start")

    async def assistant_content(self, text: str) -> None:
        self._rec("assistant_content", text)

    async def tool_call(self, call: ToolCall) -> None:
        self._rec("tool_call", call.function.name, call.call_id)

    async def tool_result(self, call: ToolCall, result: str) -> None:
        self._rec("tool_result", call.function.name, result)

    async def response_stats(self, stats: ResponseStats) -> None:
        self._rec("response_stats")

    async def assistant_message(self, message: Message) -> None:
        self._rec("assistant_message", message.content)

    async def response_end(self) -> None:
        self._rec("response_end")

    async def turn_error(self, error: object, detail: str | None) -> None:
        self._rec("turn_error", str(error))

    async def loop_limit(self, max_tool_calls: int) -> None:
        self._rec("loop_limit", max_tool_calls)

    async def compaction_start(self, kind: CompactionKind) -> None:
        self._rec("compaction_start", kind)

    async def compaction_complete(
            self, kind: CompactionKind, tail: int, approx_tokens: int,
            summary: str
        ) -> None:
        self._rec("compaction_complete", kind, tail, approx_tokens)

    async def compaction_error(
            self, kind: CompactionKind, error: str | None
        ) -> None:
        self._rec("compaction_error", kind, error)

    async def compaction_skipped(self, reason: str) -> None:
        self._rec("compaction_skipped", reason)

    async def replay_history(
            self, system: str | None, messages: list[Message]
        ) -> None:
        self._rec("replay_history", len(messages))

    async def permission_request(
            self, path: str, modes: str
        ) -> str:
        self._rec("permission_request", path, modes)
        return self.decision

    def resolve_pending(self, decision: str) -> bool:
        return False

    @property
    def pending(self) -> bool:
        return False

    def names(self) -> list[str]:
        return [name for name, _ in self.events]


class TestAgentRunner(unittest.IsolatedAsyncioTestCase):
    """Semantic event sequences for the core agent loop."""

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
        self.session = Session(f"test_runner_{time.time_ns()}", portable=True)

    async def asyncTearDown(self):
        self.session.delete()
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)

    def make_runner(self, port=None, client=None, system=NO_TOOLS_CONTROL,
                    tools=None, **kwargs):
        return AgentRunner(
            client or OllamaClient(base_url=self.url), port or RecordingPort(),
            self.session, "AGENT", TEST_MODEL, system=system,
            tools=tools or [], **kwargs
        )

    async def test_basic_exchange_emits_semantic_events(self):
        port = RecordingPort()
        runner = self.make_runner(port=port)
        error = await runner.run_once("hello")
        assert error is None, error
        names = port.names()
        assert names == [
            "response_start", "content_start", "assistant_content",
            "response_end", "response_stats",
        ], names
        history = self.session.get_history("AGENT")
        assert [m.role for m in history] == [Role.USER, Role.ASSISTANT]
        assert history[0].content == "hello"
        assert history[1].content.startswith("content ")

    async def test_thinking_events_emitted(self):
        port = RecordingPort()
        runner = self.make_runner(port=port, system=THINKING_CONTROL)
        assert await runner.run_once("think") is None
        names = port.names()
        assert "thought_start" in names and "thought_end" in names, names
        assert "assistant_thought" in names, names

    async def test_tool_loop_emits_call_and_result(self):
        port = RecordingPort()
        runner = self.make_runner(
            port=port, system=TOOL_CONTROL, tools=[get_tool("runner_echo")]
        )
        assert await runner.run_once("run the loop") is None
        names = port.names()
        assert "tool_call" in names and "tool_result" in names, names
        history = self.session.get_history("AGENT")
        assert Role.TOOL in [m.role for m in history], history

    async def test_loop_limit_event(self):
        port = RecordingPort()
        runner = self.make_runner(
            port=port, system=TOOL_CONTROL,
            tools=[get_tool("runner_echo")], max_tool_calls=1
        )
        assert await runner.run_once("run the loop") is None
        assert ("loop_limit", (1,)) in port.events, port.events

    async def test_non_streaming_uses_assistant_message(self):
        port = RecordingPort()
        runner = self.make_runner(port=port)
        runner.stream_response = False
        assert await runner.run_once("hello") is None
        names = port.names()
        assert "assistant_message" in names, names
        assert "content_start" not in names, names

    async def test_permission_hook_decisions(self):
        runner = self.make_runner(client=OllamaClient(DEAD_URL))
        runner.perm_hook = "allow"
        port = runner.port
        assert await runner.permission_hook("/tmp/runner_perm_a", 2, 0) == (True, [])
        assert "permission_request" not in port.names()

        runner = self.make_runner(client=OllamaClient(DEAD_URL))
        runner.perm_hook = "ask"
        runner.port.decision = "allow"
        assert await runner.permission_hook("/tmp/runner_perm_b", 2, 0) == (True, [])
        assert self.session.resolve_permission("/tmp/runner_perm_b").value == 2

        runner = self.make_runner(client=OllamaClient(DEAD_URL))
        runner.perm_hook = "ask"
        runner.port.decision = "deny"
        assert await runner.permission_hook("/tmp/runner_perm_c", 2, 0) == (
            False, ["user denied"]
        )

        runner = self.make_runner(client=OllamaClient(DEAD_URL))
        runner.perm_hook = "ask"
        runner.port.decision = "deny_no_input"
        assert await runner.permission_hook("/tmp/runner_perm_d", 2, 0) == (
            False, ["auto-denied: no interactive console"]
        )

        runner = self.make_runner(client=OllamaClient(DEAD_URL))
        runner.perm_hook = "ask"
        runner.port.decision = "deny_busy"
        assert await runner.permission_hook("/tmp/runner_perm_e", 2, 0) == (
            False, ["auto-denied: request already pending"]
        )


if __name__ == "__main__":
    unittest.main()
