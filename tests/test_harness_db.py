"""
Tests for database-backed persistence in the basic CUI harness,
driven end-to-end by the fake inference server in scripts/.
"""

from contextlib import suppress
from hola.client import BaseClient, ClientConfig
from hola.cui.basic import AGENT_PHASE, ChatHarness, Console
from hola.cui.basic import ainput
from hola.ollama.client import OllamaClient
from hola.session import Session, session_exists
from hola.session.exceptions import SessionNotFoundError
from hola.session.storage import initialize
from hola.tools import get_tool, tool
from hola.types import Message, Role
from pathlib import Path
import asyncio
import importlib.util
import io
import shutil
import sys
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
        assert "nothing new to compact" in out, out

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


class TestSessionCommands(unittest.IsolatedAsyncioTestCase):
    """Tests for the `/session` slash command suite and session
        rebinding, driven end-to-end without a live server.
    """
    def setUp(self):
        initialize(True)
        self.session_id = f"test_session_{time.time_ns()}"
        self.session = Session(self.session_id, portable=True)
        dead_config = ClientConfig(base_url=DEAD_URL, retry_delay=0.0)
        self.client = OllamaClient(config=dead_config)
        self._real_stdout = ainput.stdout
        ainput.stdout = io.StringIO()
        self._real_stdin = sys.stdin

    async def asyncTearDown(self):
        ainput.stdout = self._real_stdout
        sys.stdin = self._real_stdin
        await self.client.close()
        with suppress(SessionNotFoundError):
            self.session.delete()
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)

    def make_harness(self):
        console = Console("you> ")
        return ChatHarness(
            self.client, TEST_MODEL, console,
            system=NO_TOOLS_CONTROL, show_thinking=False,
            tools=[], session=self.session,
        )

    async def run_command(self, harness, text):
        """Run a slash command, returning captured console output."""
        ainput.stdout = io.StringIO()
        await harness.handle_slash_command(text)
        return ainput.stdout.getvalue()

    async def test_summary_and_list(self):
        extra = Session(f"extra_{time.time_ns()}", portable=True)
        extra.name = "the extra one"
        harness = self.make_harness()

        out = await self.run_command(harness, "/session")
        assert f"current: {self.session_id}" in out
        assert "sessions: 2" in out
        assert f"  {extra.session_id} the extra one" in out

        out = await self.run_command(harness, "/session list")
        assert f"  {self.session_id} " in out
        assert f"  {extra.session_id} the extra one" in out

    async def test_rm_other_and_missing(self):
        victim = Session(f"victim_{time.time_ns()}", portable=True)
        harness = self.make_harness()

        out = await self.run_command(
            harness, f"/session rm {victim.session_id}"
        )
        assert f"deleted {victim.session_id}" in out
        assert not session_exists(victim.session_id, True)
        assert harness.session.session_id == self.session_id

        out = await self.run_command(harness, "/session rm ghost")
        assert "session 'ghost' not found" in out

    async def test_rm_current_rebinds(self):
        harness = self.make_harness()
        out = await self.run_command(harness, f"/session rm {self.session_id}")
        assert not session_exists(self.session_id, True)
        new_id = harness.session.session_id
        assert new_id != self.session_id
        assert session_exists(new_id, True)
        assert "started new session" in out

    async def test_new_rebinds_and_keeps_old(self):
        harness = self.make_harness()
        self.session.add_message(
            TEST_MODEL, AGENT_PHASE, Message(role=Role.USER, content="hi")
        )
        harness.history.extend(self.session.get_history(AGENT_PHASE))

        out = await self.run_command(harness, "/new")
        new_id = harness.session.session_id
        assert new_id != self.session_id
        assert "started new session" in out
        assert harness.history == []
        assert session_exists(self.session_id, True)
        assert [
            m.content for m in self.session.get_history(AGENT_PHASE)
        ] == ["hi"]
        assert harness.model == TEST_MODEL

    async def test_name_set_and_display(self):
        harness = self.make_harness()
        out = await self.run_command(harness, "/session name")
        assert "name: " in out

        out = await self.run_command(harness, "/session name my chat")
        assert self.session.name == "my chat"
        assert "name set to my chat" in out

        out = await self.run_command(harness, "/session name")
        assert "name: my chat" in out

        out = await self.run_command(harness, "/session list")
        assert f"  {self.session_id} my chat" in out

    async def test_switch_loads_history(self):
        other = Session(f"other_{time.time_ns()}", portable=True)
        other.add_message(
            TEST_MODEL, AGENT_PHASE, Message(role=Role.USER, content="hi")
        )
        harness = self.make_harness()

        out = await self.run_command(
            harness, f"/session switch {other.session_id}"
        )
        assert harness.session.session_id == other.session_id
        assert [m.content for m in harness.history] == ["hi"]
        assert f"switched to session {other.session_id}" in out
        assert harness.model == TEST_MODEL

        out = await self.run_command(
            harness, f"/session switch {other.session_id}"
        )
        assert "already on session" in out

    async def test_switch_unknown_creates_or_refuses(self):
        harness = self.make_harness()
        real_out = sys.stdout
        try:
            sys.stdout = io.StringIO()
            sys.stdin = io.StringIO("Y\n")
            await harness.handle_slash_command("/session switch brand_new")
            assert session_exists("brand_new", True)
            assert harness.session.session_id == "brand_new"
            assert harness.model == TEST_MODEL

            sys.stdin = io.StringIO("n\n")
            await harness.handle_slash_command("/session switch refused")
            assert not session_exists("refused", True)
            assert harness.session.session_id == "brand_new"

            sys.stdin = io.StringIO("")
            await harness.handle_slash_command("/session switch eof_refused")
            assert not session_exists("eof_refused", True)
            assert harness.session.session_id == "brand_new"
        finally:
            sys.stdout = real_out

    async def test_usage_and_no_session(self):
        harness = self.make_harness()
        out = await self.run_command(harness, "/session rm")
        assert "usage: /session rm {id}" in out
        out = await self.run_command(harness, "/session switch")
        assert "usage: /session switch {id}" in out
        out = await self.run_command(harness, "/session bogus")
        assert "usage: /session [list|name [str]|rm {id}|switch {id}]" in out

    async def test_config_show_defaults(self):
        harness = self.make_harness()
        out = await self.run_command(harness, "/config")
        assert f"phase: {AGENT_PHASE}" in out, out
        assert "max_context: 4096 (default)" in out, out
        assert "threshold: 2867.2" in out, out
        assert "target: 2048" in out, out
        assert "context: 0 tokens" in out, out

    async def test_config_set_knobs(self):
        harness = self.make_harness()
        out = await self.run_command(harness, "/config context max 8192")
        assert self.session.config['max_context'][AGENT_PHASE] == 8192
        assert "max_context: 8192" in out, out
        assert "threshold: 5734.4" in out, out

        out = await self.run_command(
            harness, "/config context threshold 500"
        )
        assert self.session.config['context_threshold'] == 500
        assert "threshold: 500" in out, out

        out = await self.run_command(harness, "/config context target 100")
        targets = self.session.config['context_compaction_target']
        assert targets[AGENT_PHASE] == 100
        assert "target: 100" in out, out

    async def test_config_validation(self):
        harness = self.make_harness()
        out = await self.run_command(harness, "/config bogus")
        assert "unknown config group" in out, out
        out = await self.run_command(harness, "/config context max")
        assert "usage: /config context" in out, out
        out = await self.run_command(harness, "/config context max abc")
        assert "tokens must be a number" in out, out
        out = await self.run_command(harness, "/config context max -5")
        assert "tokens must be positive" in out, out

    async def test_config_max_carried_to_new_session(self):
        harness = self.make_harness()
        await self.run_command(harness, "/config context max 8192")
        out = await self.run_command(harness, "/new")
        assert "started new session" in out, out
        max_context = harness.session.config.get('max_context', {})
        assert max_context.get(AGENT_PHASE) == 8192, max_context


class TestSystemPromptConfig(unittest.IsolatedAsyncioTestCase):
    """The phase system prompt lives in the session config under
        `phase_instructions`: written when supplied, read back on
        resume, and carried into replacement sessions. No server
        needed.
    """
    def setUp(self):
        initialize(True)
        self.session_id = f"test_sysprompt_{time.time_ns()}"
        self.session = Session(self.session_id, portable=True)
        dead_config = ClientConfig(base_url=DEAD_URL, retry_delay=0.0)
        self.client = OllamaClient(config=dead_config)
        self._real_stdout = ainput.stdout
        ainput.stdout = io.StringIO()

    async def asyncTearDown(self):
        ainput.stdout = self._real_stdout
        await self.client.close()
        with suppress(SessionNotFoundError):
            self.session.delete()
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)

    def make_harness(self, system=None):
        console = Console("you> ")
        return ChatHarness(
            self.client, TEST_MODEL, console,
            system=system, show_thinking=False,
            tools=[], session=self.session,
        )

    async def run_command(self, harness, text):
        """Run a slash command, returning captured console output."""
        ainput.stdout = io.StringIO()
        await harness.handle_slash_command(text)
        return ainput.stdout.getvalue()

    def stored_prompt(self, session):
        """Read the stored `phase_instructions` for the agent phase."""
        instructions = session.config.get('phase_instructions', {})
        return instructions.get(AGENT_PHASE)

    async def test_written_on_construct_and_read_on_resume(self):
        harness = self.make_harness(system="be nice")
        assert self.stored_prompt(self.session) == "be nice"

        resumed = self.make_harness(system=None)
        assert resumed.system == "be nice", resumed.system
        assert self.stored_prompt(self.session) == "be nice"

    async def test_omitted_keeps_and_given_overwrites(self):
        self.make_harness(system="first")
        kept = self.make_harness(system=None)
        assert kept.system == "first", kept.system

        replaced = self.make_harness(system="second")
        assert replaced.system == "second", replaced.system
        assert self.stored_prompt(self.session) == "second"

    async def test_system_command_persists(self):
        harness = self.make_harness()
        out = await self.run_command(harness, "/system hello world")
        assert harness.system == "hello world", harness.system
        assert self.stored_prompt(self.session) == "hello world"
        assert "System prompt: hello world" in out, out

    async def test_carried_into_new_session(self):
        harness = self.make_harness(system="carry me")
        out = await self.run_command(harness, "/new")
        assert "started new session" in out, out
        assert harness.session.session_id != self.session_id
        assert harness.system == "carry me", harness.system
        assert self.stored_prompt(harness.session) == "carry me"


class TestWorkerIdleGuard(unittest.IsolatedAsyncioTestCase):
    """History/session-mutating slash commands are refused while the
        worker is mid-turn, and proceed when idle.
    """
    def setUp(self):
        initialize(True)
        self.session_id = f"test_guard_{time.time_ns()}"
        self.session = Session(self.session_id, portable=True)
        dead_config = ClientConfig(base_url=DEAD_URL, retry_delay=0.0)
        self.client = OllamaClient(config=dead_config)
        self._real_stdout = ainput.stdout
        ainput.stdout = io.StringIO()
        self._real_stdin = sys.stdin

    async def asyncTearDown(self):
        ainput.stdout = self._real_stdout
        sys.stdin = self._real_stdin
        await self.client.close()
        with suppress(SessionNotFoundError):
            self.session.delete()
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)

    def make_harness(self):
        console = Console("you> ")
        return ChatHarness(
            self.client, TEST_MODEL, console,
            system=NO_TOOLS_CONTROL, show_thinking=False,
            tools=[], session=self.session,
        )

    async def run_command(self, harness, text):
        """Run a slash command, returning captured console output."""
        ainput.stdout = io.StringIO()
        await harness.handle_slash_command(text)
        return ainput.stdout.getvalue()

    def seed(self, harness):
        """Add one user message to the session and reload it."""
        self.session.add_message(
            TEST_MODEL, AGENT_PHASE, Message(role=Role.USER, content="seed")
        )
        harness.history.extend(self.session.get_history(AGENT_PHASE))

    async def test_mutations_refused_while_busy(self):
        harness = self.make_harness()
        self.seed(harness)
        victim = Session(f"victim_{time.time_ns()}", portable=True)
        other = Session(f"other_{time.time_ns()}", portable=True)
        harness._processing = True

        for cmd in ("/clear", "/new", "/rollback", "/rollforward",
                    "/session name foo", "/config context max 8192"):
            out = await self.run_command(harness, cmd)
            assert BUSY_REFUSAL in out
            assert [m.content for m in harness.history] == ["seed"]
        assert 'max_context' not in self.session.config, self.session.config

        out = await self.run_command(
            harness, f"/session rm {victim.session_id}"
        )
        assert BUSY_REFUSAL in out
        assert session_exists(victim.session_id, True)

        out = await self.run_command(
            harness, f"/session switch {other.session_id}"
        )
        assert BUSY_REFUSAL in out
        assert harness.session.session_id == self.session_id

    async def test_readonly_allowed_while_busy(self):
        harness = self.make_harness()
        harness._processing = True

        out = await self.run_command(harness, "/session")
        assert BUSY_REFUSAL not in out
        assert f"current: {self.session_id}" in out

        out = await self.run_command(harness, "/session list")
        assert BUSY_REFUSAL not in out
        assert self.session_id in out

    async def test_mutation_allowed_when_idle(self):
        harness = self.make_harness()
        self.seed(harness)
        harness._processing = False

        out = await self.run_command(harness, "/clear")
        assert BUSY_REFUSAL not in out
        assert "Session history cleared" in out
        assert harness.history == []


class TestRollbackRollforward(unittest.IsolatedAsyncioTestCase):
    """`/rollback` buffers removed messages and can roll back past
        a compaction boundary, clearing its compaction marks;
        `/rollforward` re-applies the most recent buffer set and
        restores those marks. No server needed.
    """
    def setUp(self):
        initialize(True)
        self.session_id = f"test_rollback_{time.time_ns()}"
        self.session = Session(self.session_id, portable=True)
        dead_config = ClientConfig(base_url=DEAD_URL, retry_delay=0.0)
        self.client = OllamaClient(config=dead_config)
        self._real_stdout = ainput.stdout
        ainput.stdout = io.StringIO()

    async def asyncTearDown(self):
        ainput.stdout = self._real_stdout
        await self.client.close()
        with suppress(SessionNotFoundError):
            self.session.delete()
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)

    def make_harness(self):
        console = Console("you> ")
        return ChatHarness(
            self.client, TEST_MODEL, console,
            system=NO_TOOLS_CONTROL, show_thinking=False,
            tools=[], session=self.session,
        )

    async def run_command(self, harness, text):
        """Run a slash command, returning captured console output."""
        ainput.stdout = io.StringIO()
        await harness.handle_slash_command(text)
        return ainput.stdout.getvalue()

    def add_turn(self, index: int) -> None:
        """Append one user/assistant turn pair to the session."""
        for role, tag in ((Role.USER, "u"), (Role.ASSISTANT, "a")):
            self.session.add_message(
                TEST_MODEL, AGENT_PHASE,
                Message(role=role, content=f"{tag}{index}"),
            )

    def seed_turns(self, count: int) -> ChatHarness:
        """Seed `count` turn pairs and return a harness reloaded
            from the session.
        """
        for i in range(count):
            self.add_turn(i)
        harness = self.make_harness()
        harness.history = self.session.get_history(AGENT_PHASE)
        return harness

    def compact(self, harness) -> Message:
        """Directly compact all current phase messages; returns the
            compaction message.
        """
        history = self.session.get_history(AGENT_PHASE)
        self.session.insert_compaction(
            TEST_MODEL, AGENT_PHASE, "summary",
            [m.sequence for m in history],
        )
        harness.history = self.session.get_history(AGENT_PHASE)
        return harness.history[0]

    async def test_round_trip_preserves_ids(self):
        harness = self.seed_turns(2)
        ids_before = [m.id for m in harness.history]

        out = await self.run_command(harness, "/rollback")
        assert "rolled back one turn" in out, out
        assert [m.content for m in harness.history] == ["u0", "a0"]

        out = await self.run_command(harness, "/rollforward")
        assert "rolled forward 2 messages" in out, out
        assert [m.content for m in harness.history] == [
            "u0", "a0", "u1", "a1",
        ]
        assert harness.rollback_buffer == []
        assert [m.id for m in harness.history] == ids_before

        out = await self.run_command(harness, "/rollforward")
        assert "nothing to roll forward" in out, out

    async def test_lifo_stack(self):
        harness = self.seed_turns(2)
        await self.run_command(harness, "/rollback")
        await self.run_command(harness, "/rollback")
        assert harness.history == []

        await self.run_command(harness, "/rollforward")
        assert [m.content for m in harness.history] == ["u0", "a0"]
        await self.run_command(harness, "/rollforward")
        assert [m.content for m in harness.history] == [
            "u0", "a0", "u1", "a1",
        ]

    async def test_past_compaction_and_back(self):
        harness = self.seed_turns(2)
        compaction = self.compact(harness)
        assert [m.is_compaction for m in harness.history] == [True]

        self.add_turn(2)
        harness.history = self.session.get_history(AGENT_PHASE)

        out = await self.run_command(harness, "/rollback")
        assert "rolled back one turn" in out, out
        assert [m.is_compaction for m in harness.history] == [True]

        out = await self.run_command(harness, "/rollback")
        assert "rolled back past compaction" in out, out
        assert "4 messages restored" in out, out
        restored = self.session.get_history(AGENT_PHASE)
        assert [m.content for m in restored] == ["u0", "a0", "u1", "a1"]
        assert all(m.compacted_by is None for m in restored), restored

        await self.run_command(harness, "/rollforward")
        recent = self.session.get_history(AGENT_PHASE)
        assert [m.is_compaction for m in recent] == [True]
        full = self.session.get_history(
            AGENT_PHASE, only_since_last_compaction=False
        )
        assert [m.compacted_by for m in full[:-1]] == [compaction.id] * 4
        assert full[-1].is_compaction

        await self.run_command(harness, "/rollforward")
        full = self.session.get_history(
            AGENT_PHASE, only_since_last_compaction=False
        )
        assert [m.content for m in full] == [
            "u0", "a0", "u1", "a1", "summary", "u2", "a2",
        ]

    async def test_exact_marks_across_multiple_compactions(self):
        """Rolling back past a second compaction and forward again
            must restore each compaction's exact mark set: rows
            marked by the first compaction keep its id, rows the
            second compaction never selected stay unmarked, and the
            compaction rows themselves stay unmarked.
        """
        harness = self.seed_turns(1)
        first = self.compact(harness)
        self.add_turn(1)
        self.add_turn(2)
        window = self.session.get_history(AGENT_PHASE)
        selected = [
            m.sequence for m in window
            if m.content in ("u1", "a1", "u2")
        ]
        self.session.insert_compaction(
            TEST_MODEL, AGENT_PHASE, "summary two", selected
        )
        harness.history = self.session.get_history(AGENT_PHASE)
        assert [m.content for m in harness.history] == [
            "summary two", "a2",
        ]
        second_id = harness.history[0].id

        def marks_by_content():
            full = self.session.get_history(
                AGENT_PHASE, only_since_last_compaction=False
            )
            return {m.content: m.compacted_by for m in full}

        marks = marks_by_content()
        assert marks["u0"] == first.id, marks
        assert marks["u1"] == second_id, marks
        assert marks["a2"] is None, marks

        out = await self.run_command(harness, "/rollback")
        assert "rolled back past compaction" in out, out
        assert "3 messages restored" in out, out
        marks = marks_by_content()
        assert marks["u0"] == first.id, marks
        assert marks["u1"] is None, marks
        assert marks["a1"] is None, marks
        assert marks["u2"] is None, marks

        out = await self.run_command(harness, "/rollforward")
        assert "rolled forward 2 messages" in out, out
        assert harness.rollback_buffer == []
        assert [m.content for m in harness.history] == [
            "summary two", "a2",
        ]
        marks = marks_by_content()
        assert marks["u0"] == first.id, marks
        assert marks["a0"] == first.id, marks
        assert marks["u1"] == second_id, marks
        assert marks["a1"] == second_id, marks
        assert marks["u2"] == second_id, marks
        assert marks["a2"] is None, marks
        assert marks["summary"] is None, marks
        assert marks["summary two"] is None, marks

    async def test_buffer_cleared_by_submit_and_clear(self):
        harness = self.seed_turns(2)
        await self.run_command(harness, "/rollback")
        assert len(harness.rollback_buffer) == 1

        await harness.submit("next")
        assert harness.rollback_buffer == []

        await self.run_command(harness, "/rollback")
        assert len(harness.rollback_buffer) == 1
        await self.run_command(harness, "/clear")
        assert harness.rollback_buffer == []
        out = await self.run_command(harness, "/rollforward")
        assert "nothing to roll forward" in out, out


if __name__ == "__main__":
    unittest.main()
