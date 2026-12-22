"""
Tests for database-backed persistence in the basic CUI harness,
driven end-to-end by the fake inference server in scripts/.
"""

from contextlib import suppress
from hola.client import BaseClient, ClientConfig
from hola.cui.basic import AGENT_PHASE, ChatHarness, Console
from hola.cui.basic import ainput
from hola.ollama.client import OllamaClient
from hola.session import Session
from hola.session.storage import initialize
from hola.tools import get_tool, tool
from hola.types import Role
from pathlib import Path
import asyncio
import importlib.util
import io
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
TOOL_CONTROL = '0,0,1,2,harness_db_echo {"text": "hi"}'
SLOW_CONTROL = "2,0,1,0"
DEAD_URL = "http://127.0.0.1:1"
BUSY_REFUSAL = "cannot while the agent is running"


@tool(name="harness_db_echo", description="Echo the input text")
async def echo_tool(text: str) -> str:
    """Return the text prefixed with `echo:`."""
    return f"echo: {text}"


class TestHarnessPersistence(unittest.IsolatedAsyncioTestCase):
    """Harness/database integration tests against a live fake
        server, using portable sessions in a scratch `.hola` dir.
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
        self.session_id = f"test_harness_{time.time_ns()}"
        self.session = Session(self.session_id, portable=True)
        self.client = OllamaClient(base_url=self.url)
        self._real_stdout = ainput.stdout
        ainput.stdout = io.StringIO()

    async def asyncTearDown(self):
        ainput.stdout = self._real_stdout
        await self.client.close()
        self.session.delete()
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)

    def make_harness(self, client=None, system=NO_TOOLS_CONTROL,
                     tools=None):
        console = Console("you> ")
        return ChatHarness(
            client or self.client, TEST_MODEL, console,
            system=system, show_thinking=False,
            tools=tools or [], session=self.session,
        )

    async def run_turns(self, harness, prompts, timeout=15):
        """Drive the harness worker with prompts, waiting for each
            message cycle to finish before submitting the next.
        """
        worker = asyncio.create_task(harness._worker())
        try:
            for prompt in prompts:
                await harness.submit(prompt)
                await asyncio.wait_for(harness.queue.join(), timeout)
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker

    async def test_persists_user_and_assistant(self):
        harness = self.make_harness()
        await self.run_turns(harness, ["hello"])

        history = self.session.get_history(AGENT_PHASE)
        assert [m.role for m in history] == [Role.USER, Role.ASSISTANT]
        assert history[0].content == "hello"
        assert history[1].content.startswith("content ")
        assert history[1].model == TEST_MODEL
        assert history[0].sequence < history[1].sequence

    async def test_persists_tool_loop(self):
        tools = [get_tool("harness_db_echo")]
        harness = self.make_harness(system=TOOL_CONTROL, tools=tools)
        await self.run_turns(harness, ["run the loop"])

        history = self.session.get_history(AGENT_PHASE)
        assert [m.role for m in history] == [
            Role.USER, Role.ASSISTANT, Role.TOOL,
            Role.ASSISTANT, Role.TOOL, Role.ASSISTANT,
        ]
        first_call = history[1]
        assert first_call.tool_calls, first_call.tool_calls
        assert first_call.tool_calls[0].function.name == "harness_db_echo"
        for m in (history[2], history[4]):
            assert m.tool_name == "harness_db_echo"
            assert m.call_id
            assert m.content == "echo: hi"

    async def test_auto_resume_loads_history(self):
        first = self.make_harness()
        await self.run_turns(first, ["hello"])

        resumed = self.make_harness()
        assert [m.role for m in resumed.history] == [
            Role.USER, Role.ASSISTANT,
        ]
        await self.run_turns(resumed, ["again"])

        history = self.session.get_history(AGENT_PHASE)
        assert [m.role for m in history] == [
            Role.USER, Role.ASSISTANT, Role.USER, Role.ASSISTANT,
        ]
        assert history[2].content == "again"

    async def test_rollback_and_clear(self):
        harness = self.make_harness()
        await self.run_turns(harness, ["one", "two"])
        assert len(self.session.get_history(AGENT_PHASE)) == 4

        await harness.handle_slash_command("/rollback")
        history = self.session.get_history(AGENT_PHASE)
        assert [m.role for m in history] == [Role.USER, Role.ASSISTANT]
        assert history[0].content == "one"
        assert len(harness.history) == 2

        await harness.handle_slash_command("/clear")
        assert harness.history == []
        assert self.session.get_history(AGENT_PHASE) == []

    async def test_error_removes_persisted_user_message(self):
        dead_config = ClientConfig(base_url=DEAD_URL, retry_delay=0.0)
        dead = OllamaClient(config=dead_config)
        harness = self.make_harness(client=dead)
        # `_stream_response` swallows stream errors and keeps a
        # partial assistant message; the cleanup branch only fires
        # for non-streaming request failures.
        harness.stream_response = False
        try:
            await self.run_turns(harness, ["hello"])
        finally:
            await dead.close()

        assert self.session.get_history(AGENT_PHASE) == []
        assert harness.history == []

    async def test_processing_flag_blocks_mid_turn(self):
        harness = self.make_harness(system=SLOW_CONTROL)
        worker = asyncio.create_task(harness._worker())
        try:
            await harness.submit("hello")
            for _ in range(300):
                if harness._processing:
                    break
                await asyncio.sleep(0.01)
            assert harness._processing

            ainput.stdout = io.StringIO()
            await harness.handle_slash_command("/clear")
            out = ainput.stdout.getvalue()
            assert BUSY_REFUSAL in out
            assert "hello" in [m.content for m in harness.history]

            await asyncio.wait_for(harness.queue.join(), 15)
            assert not harness._processing
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker

    async def test_compact_command(self):
        self.session.config = {
            'models': {'DEFAULT': TEST_MODEL},
            'context_compaction_target': {AGENT_PHASE: 1},
        }
        harness = self.make_harness()
        await self.run_turns(harness, ["hello"])

        ainput.stdout = io.StringIO()
        await harness.handle_slash_command("/compact")
        out = ainput.stdout.getvalue()
        assert "History compacted:" in out, out
        assert "content" in out, out

        full = self.session.get_history(
            AGENT_PHASE, only_since_last_compaction=False
        )
        assert full[0].content == "hello", full
        assert full[1].is_compaction, full
        assert full[1].model == TEST_MODEL, full[1].model
        assert full[0].compacted_by == full[1].id, full[0]
        # The assistant reply is inside the target and stays unmarked.
        assert full[2].compacted_by is None, full[2]
        recent = self.session.get_history(AGENT_PHASE)
        assert [m.content for m in harness.history] == [
            m.content for m in recent
        ]
        assert [m.is_compaction for m in recent] == [True, False], recent

        ainput.stdout = io.StringIO()
        await harness.handle_slash_command("/compact")
        out = ainput.stdout.getvalue()
        assert "nothing to compact" in out, out

    async def test_compact_command_with_context(self):
        self.session.config = {
            'models': {'DEFAULT': TEST_MODEL},
            'context_compaction_target': {AGENT_PHASE: 1},
        }
        harness = self.make_harness()
        await self.run_turns(harness, ["hello"])

        ainput.stdout = io.StringIO()
        await harness.handle_slash_command("/compact we work on xyz")
        out = ainput.stdout.getvalue()
        assert "History compacted:" in out, out
        assert self.session.get_history(AGENT_PHASE)[0].is_compaction

    async def test_compact_command_nothing_to_compact(self):
        self.session.config = {
            'models': {'DEFAULT': TEST_MODEL},
            'context_compaction_target': {AGENT_PHASE: 100000},
        }
        harness = self.make_harness()
        await self.run_turns(harness, ["hello"])

        ainput.stdout = io.StringIO()
        await harness.handle_slash_command("/compact")
        out = ainput.stdout.getvalue()
        assert "nothing to compact" in out, out
        history = self.session.get_history(AGENT_PHASE)
        assert [m.is_compaction for m in history] == [False, False], history


class TestHarnessAutocompact(unittest.IsolatedAsyncioTestCase):
    """The autocompact trigger fires from turn and tool-call
        boundary FSM events, driven by measured-token baselines.
        Runs against the fake server's default llama.cpp format
        via `BaseClient`.
    """
    @classmethod
    def setUpClass(cls):
        cls.server, cls.thread = fake_server.start_server(port=0)
        host, port = cls.server.server_address[:2]
        cls.url = f"http://{host}:{port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        initialize(True)
        self.session_id = f"test_autocompact_{time.time_ns()}"
        self.session = Session(self.session_id, portable=True)
        self.client = BaseClient(ClientConfig(base_url=self.url))
        self._real_stdout = ainput.stdout
        ainput.stdout = io.StringIO()

    async def asyncTearDown(self):
        ainput.stdout = self._real_stdout
        await self.client.close()
        self.session.delete()
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)

    async def test_autocompact_on_turn_boundary(self):
        # Threshold is 0.7 * 1000 = 700 measured tokens.
        self.session.config = {
            'models': {'DEFAULT': TEST_MODEL},
            'max_context': {AGENT_PHASE: 1000},
        }
        console = Console("you> ")
        harness = ChatHarness(
            self.client, TEST_MODEL, console,
            system=NO_TOOLS_CONTROL, show_thinking=False,
            tools=[], session=self.session,
        )
        worker = asyncio.create_task(harness._worker())
        try:
            # Turn 1: over threshold.
            await harness.submit("word " * 2000)
            await asyncio.wait_for(harness.queue.join(), 15)
            out = ainput.stdout.getvalue()
            assert "[context] history compacted" in out, out
            recent = self.session.get_history(AGENT_PHASE)
            assert [m.is_compaction for m in recent] == [True, False], (
                recent
            )
            full = self.session.get_history(
                AGENT_PHASE, only_since_last_compaction=False
            )
            assert full[0].compacted_by == recent[0].id, full
            assert self.session.get_token_baseline(AGENT_PHASE) == (0, 0)

            # Turn 2: no re-compaction; baseline re-anchors.
            ainput.stdout = io.StringIO()
            await harness.submit("again")
            await asyncio.wait_for(harness.queue.join(), 15)
            out = ainput.stdout.getvalue()
            assert "[context] history compacted" not in out, out
            recent = self.session.get_history(AGENT_PHASE)
            assert [m.is_compaction for m in recent] == [
                True, False, False, False
            ], recent
            base_tokens, base_sequence = self.session.get_token_baseline(
                AGENT_PHASE
            )
            assert base_tokens > 0, base_tokens
            assert base_sequence > 0, base_sequence
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker

    async def test_autocompact_at_tool_boundary(self):
        """The mid-loop compaction folds away the first assistant
            turn, resetting the fake server's stateless turn
            counter; tool calls resume on the compacted window.
        """
        self.session.config = {
            'models': {'DEFAULT': TEST_MODEL},
            'context_threshold': 640,
            'context_compaction_target': {AGENT_PHASE: 10},
        }
        tools = [get_tool("harness_db_echo")]
        console = Console("you> ")
        harness = ChatHarness(
            self.client, TEST_MODEL, console,
            system=TOOL_CONTROL, show_thinking=False,
            tools=tools, session=self.session,
        )
        worker = asyncio.create_task(harness._worker())
        try:
            # "word " * 500 estimates at 625 tokens, under 640.
            await harness.submit("word " * 500)
            await asyncio.wait_for(harness.queue.join(), 15)
            out = ainput.stdout.getvalue()
            assert "[context] history compacted" in out, out

            recent = self.session.get_history(AGENT_PHASE)
            assert [m.is_compaction for m in recent] == [
                True, False, False, False, False, False, False
            ], recent
            assert [m.role for m in recent[1:]] == [
                Role.TOOL, Role.ASSISTANT, Role.TOOL,
                Role.ASSISTANT, Role.TOOL, Role.ASSISTANT,
            ], recent
            assert recent[2].tool_calls, recent[2].tool_calls
            assert recent[4].tool_calls, recent[4].tool_calls
            assert not recent[6].tool_calls, recent[6].tool_calls
            assert recent[1].tool_name == "harness_db_echo"

            full = self.session.get_history(
                AGENT_PHASE, only_since_last_compaction=False
            )
            assert sum(m.is_compaction for m in full) == 1, full
            assert full[0].compacted_by == recent[0].id, full
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker


if __name__ == "__main__":
    unittest.main()
