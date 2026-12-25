"""
Tests for database-backed persistence in the basic CUI harness,
driven end-to-end by the fake inference server in scripts/.
"""

from contextlib import suppress
from hola.client import BaseClient, ClientConfig
from hola.context import calculate_context_size
from hola.cui.basic import AGENT_PHASE, ChatHarness, Console
from hola.cui.basic import ainput
from hola.cui.basic.commands import CompactJob
from hola.ollama.client import OllamaClient
from hola.session.compaction import (
    CONTINUED_MESSAGE_HEADER, _serialize_recent_user_messages,
    truncate_compaction_context,
)
from hola.session import Session
from hola.session.exceptions import SessionNotFoundError
from hola.session.storage import initialize
from hola.tools import get_tool, tool
from hola.types import Message, Role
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
        worker = asyncio.create_task(harness.runner._worker())
        try:
            for prompt in prompts:
                await harness.submit(prompt)
                await asyncio.wait_for(harness.queue.join(), timeout)
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker

    async def run_command_with_worker(self, harness, command, timeout=15):
        """Run a slash command against a live worker, returning the
            captured console output after the queue drains.
        """
        worker = asyncio.create_task(harness.runner._worker())
        try:
            ainput.stdout = io.StringIO()
            await harness.handle_slash_command(command)
            await asyncio.wait_for(harness.queue.join(), timeout)
            return ainput.stdout.getvalue()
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
        worker = asyncio.create_task(harness.runner._worker())
        try:
            await harness.submit("hello")
            for _ in range(300):
                if harness.processing:
                    break
                await asyncio.sleep(0.01)
            assert harness.processing

            ainput.stdout = io.StringIO()
            await harness.handle_slash_command("/clear")
            out = ainput.stdout.getvalue()
            assert BUSY_REFUSAL in out
            assert "hello" in [m.content for m in harness.history]

            await asyncio.wait_for(harness.queue.join(), 15)
            assert not harness.processing
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker

    async def test_compact_command(self):
        self.session.config = {
            'models': {'DEFAULT': TEST_MODEL},
            'context_compaction_target': {AGENT_PHASE: 16},
        }
        harness = self.make_harness()
        await self.run_turns(harness, ["hello"])

        out = await self.run_command_with_worker(harness, "/compact")
        assert "History compacted:" in out, out
        assert "content" in out, out

        full = self.session.get_history(
            AGENT_PHASE, only_since_last_compaction=False
        )
        assert full[0].content == "hello", full
        assert full[1].content == full[3].content, full
        assert full[2].is_compaction, full
        assert full[2].model == TEST_MODEL, full[2].model
        assert full[0].compacted_by == full[2].id, full[0]
        assert full[1].compacted_by == full[2].id, full[1]
        # The appended assistant tail row stays unmarked.
        assert full[3].compacted_by is None, full[3]
        recent = self.session.get_history(AGENT_PHASE)
        assert [m.content for m in harness.history] == [
            m.content for m in recent
        ]
        assert [m.is_compaction for m in recent] == [True, False], recent
        expected = calculate_context_size(recent)
        assert "1 message tail preserved" in out, out
        assert f"~{expected} tokens of context" in out, out

        out = await self.run_command_with_worker(harness, "/compact")
        assert "nothing to compact" in out, out

    async def test_compact_command_with_context(self):
        self.session.config = {
            'models': {'DEFAULT': TEST_MODEL},
            'context_compaction_target': {AGENT_PHASE: 5},
        }
        harness = self.make_harness()
        await self.run_turns(harness, ["hello"])

        out = await self.run_command_with_worker(
            harness, "/compact we work on xyz"
        )
        assert "History compacted:" in out, out
        assert "tail preserved" in out, out
        assert "tokens of context" in out, out
        assert self.session.get_history(AGENT_PHASE)[0].is_compaction

    async def test_compact_command_nothing_to_compact(self):
        self.session.config = {
            'models': {'DEFAULT': TEST_MODEL},
            'context_compaction_target': {AGENT_PHASE: 100000},
        }
        harness = self.make_harness()
        await self.run_turns(harness, ["hello"])

        out = await self.run_command_with_worker(harness, "/compact")
        assert "nothing to compact" in out, out
        history = self.session.get_history(AGENT_PHASE)
        assert [m.is_compaction for m in history] == [False, False], history

    async def test_compact_ordering_runs_after_queued_prompt(self):
        """A compaction job queued behind a prompt runs after the
            turn appends its messages, not before.
        """
        self.session.config = {
            'models': {'DEFAULT': TEST_MODEL},
            'context_compaction_target': {AGENT_PHASE: 16},
        }
        harness = self.make_harness()
        worker = asyncio.create_task(harness.runner._worker())
        try:
            ainput.stdout = io.StringIO()
            await harness.submit("hello")
            await harness.handle_slash_command("/compact")
            await asyncio.wait_for(harness.queue.join(), 15)
            out = ainput.stdout.getvalue()
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker
        assert "History compacted:" in out, out
        full = self.session.get_history(
            AGENT_PHASE, only_since_last_compaction=False
        )
        compactions = [m for m in full if m.is_compaction]
        assert len(compactions) == 1, full
        assert compactions[0].sequence > full[1].sequence, full

    async def test_compact_queues_while_busy(self):
        """/compact enqueues instead of refusing while the worker
            is mid-turn, and the job runs once the turn ends.
        """
        self.session.config = {
            'models': {'DEFAULT': TEST_MODEL},
            'context_compaction_target': {AGENT_PHASE: 16},
        }
        harness = self.make_harness(system=SLOW_CONTROL)
        worker = asyncio.create_task(harness.runner._worker())
        try:
            await harness.submit("hello")
            for _ in range(300):
                if harness.processing:
                    break
                await asyncio.sleep(0.01)
            assert harness.processing
            ainput.stdout = io.StringIO()
            await harness.handle_slash_command("/compact")
            out = ainput.stdout.getvalue()
            assert "compaction queued" in out, out
            assert BUSY_REFUSAL not in out, out
            await asyncio.wait_for(harness.queue.join(), 30)
            out = ainput.stdout.getvalue()
            assert "History compacted:" in out, out
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker

    async def test_compact_cancellation_leaves_history_intact(self):
        """Cancelling the worker mid-compaction discards the job
            without writing any compaction rows; a replacement
            worker keeps serving the queue.
        """
        self.session.config = {
            'models': {'DEFAULT': TEST_MODEL},
            'context_compaction_target': {AGENT_PHASE: 16},
        }
        harness = self.make_harness()
        for i in range(4):
            self.session.add_message(
                TEST_MODEL, AGENT_PHASE,
                Message(role=Role.USER, content=f"seed {i} " + "x" * 200),
            )
        harness.history.extend(self.session.get_history(AGENT_PHASE))
        harness.runner._worker_task = asyncio.create_task(harness.runner._worker())
        ainput.stdout = io.StringIO()
        await harness.handle_slash_command("/compact")
        for _ in range(300):
            if harness.processing:
                break
            await asyncio.sleep(0.01)
        assert harness.processing
        old = harness.runner._worker_task
        await harness.handle_slash_command("/cancel turn")
        with suppress(asyncio.CancelledError):
            await old
        full = self.session.get_history(
            AGENT_PHASE, only_since_last_compaction=False
        )
        assert not any(m.is_compaction for m in full), full
        await harness.submit("hello")
        await asyncio.wait_for(harness.queue.join(), 15)
        history = self.session.get_history(AGENT_PHASE)
        assert any(m.content == "hello" for m in history), history
        assert not any(m.is_compaction for m in history), history
        harness.runner._worker_task.cancel()
        with suppress(asyncio.CancelledError):
            await harness.runner._worker_task

    async def test_compact_stale_session_skipped(self):
        """A job whose session changed before pickup is skipped
            instead of compacting the new session.
        """
        harness = self.make_harness()
        ainput.stdout = io.StringIO()
        await harness.handle_slash_command("/compact")
        other = Session(f"stale_{time.time_ns()}", portable=True)
        await harness.rebind_session(other)
        worker = asyncio.create_task(harness.runner._worker())
        try:
            await asyncio.wait_for(harness.queue.join(), 15)
            out = ainput.stdout.getvalue()
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker
        assert "compaction skipped" in out, out
        full = self.session.get_history(
            AGENT_PHASE, only_since_last_compaction=False
        )
        assert not any(m.is_compaction for m in full), full
        other_full = other.get_history(
            AGENT_PHASE, only_since_last_compaction=False
        )
        assert not any(m.is_compaction for m in other_full), other_full

    async def test_steer_with_queued_prompt_processes_all_items(self):
        harness = self.make_harness()
        await harness.submit("alpha")
        await harness.submit("beta")
        await harness.handle_slash_command("/steer gamma")
        worker = asyncio.create_task(harness.runner._worker())
        try:
            await asyncio.wait_for(harness.queue.join(), 5)
            await harness.submit("delta")
            await asyncio.wait_for(harness.queue.join(), 5)
            assert not worker.done(), worker.exception()
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker
        users = [
            m.content for m in self.session.get_history(AGENT_PHASE)
            if m.role is Role.USER
        ]
        assert users == ["gamma", "alpha", "beta", "delta"], users

    async def test_nvm_removed_prompt_does_not_stall_join(self):
        harness = self.make_harness()
        await harness.submit("alpha")
        await harness.submit("beta")
        await harness.handle_slash_command("/nvm 2")
        worker = asyncio.create_task(harness.runner._worker())
        try:
            await asyncio.wait_for(harness.queue.join(), 5)
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker
        users = [
            m.content for m in self.session.get_history(AGENT_PHASE)
            if m.role is Role.USER
        ]
        assert users == ["alpha"], users

    async def test_worker_survives_crashing_item(self):
        harness = self.make_harness()
        await harness.submit("alpha")
        harness.queue.put_nowait(object())
        worker = asyncio.create_task(harness.runner._worker())
        try:
            await asyncio.wait_for(harness.queue.join(), 5)
            assert not worker.done(), worker.exception()
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker
        users = [
            m.content for m in self.session.get_history(AGENT_PHASE)
            if m.role is Role.USER
        ]
        assert users == ["alpha"], users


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
        worker = asyncio.create_task(harness.runner._worker())
        try:
            # Turn 1: over threshold.
            await harness.submit("word " * 2000)
            await asyncio.wait_for(harness.queue.join(), 15)
            out = ainput.stdout.getvalue()
            assert "[context] history compacted" in out, out
            assert "2 messages tail preserved, ~" in out, out
            recent = self.session.get_history(AGENT_PHASE)
            # The oversized user message is split; its continuation
            # sits between the summary and the reply.
            assert [m.is_compaction for m in recent] == [
                True, False, False
            ], recent
            assert recent[1].content.startswith(
                CONTINUED_MESSAGE_HEADER
            ), recent[1].content[:80]
            assert recent[1].sequence == recent[0].sequence + 2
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
                True, False, False, False, False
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
        worker = asyncio.create_task(harness.runner._worker())
        try:
            # "word " * 500 estimates at 625 tokens, under 640.
            await harness.submit("word " * 500)
            await asyncio.wait_for(harness.queue.join(), 15)
            out = ainput.stdout.getvalue()
            assert "[context] history compacted" in out, out
            assert "tail preserved" in out, out
            assert "tokens of context" in out, out

            recent = self.session.get_history(AGENT_PHASE)
            assert [m.is_compaction for m in recent] == [
                True, False, False, False, False, False
            ], recent
            assert [m.role for m in recent[1:]] == [
                Role.ASSISTANT, Role.TOOL, Role.ASSISTANT,
                Role.TOOL, Role.ASSISTANT,
            ], recent
            assert recent[1].tool_calls, recent[1].tool_calls
            assert recent[3].tool_calls, recent[3].tool_calls
            assert not recent[5].tool_calls, recent[5].tool_calls
            assert recent[2].tool_name == "harness_db_echo"

            full = self.session.get_history(
                AGENT_PHASE, only_since_last_compaction=False
            )
            assert sum(m.is_compaction for m in full) == 1, full
            assert full[0].compacted_by == recent[0].id, full
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker


class TestCompactionContext(unittest.TestCase):
    """Compaction context is built from the last five user messages,
        each truncated to roughly 1000 chars.
    """
    def setUp(self):
        initialize(True)
        self.session = Session('compaction_context', portable=True)

    def tearDown(self):
        self.session.delete()
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)

    def _add(self, role, content):
        self.session.add_message(
            TEST_MODEL, AGENT_PHASE, Message(role=role, content=content)
        )

    def test_truncate_short_message_unchanged(self):
        assert truncate_compaction_context('hello') == 'hello'
        assert truncate_compaction_context('a' * 1000) == 'a' * 1000

    def test_truncate_drops_whole_chunks(self):
        result = truncate_compaction_context('word ' * 400)
        assert result.endswith('...'), result[-20:]
        assert len(result) <= 1003, len(result)
        assert result[:-3].endswith('word'), result[-20:]

    def test_truncate_single_long_token_hard_cuts(self):
        result = truncate_compaction_context('x' * 2000)
        assert result == 'x' * 1000 + '...'

    def test_build_request_uses_last_five_user_messages(self):
        for i in range(7):
            self._add(Role.USER, f'msg {i}')
            self._add(Role.ASSISTANT, f'reply {i}')
        request = _serialize_recent_user_messages(self.session, AGENT_PHASE)
        assert request == '\n\n'.join(
            f'[user]: msg {i}' for i in range(2, 7)
        ), request

    def test_build_request_truncates_long_messages(self):
        self._add(Role.USER, 'word ' * 400)
        request = _serialize_recent_user_messages(self.session, AGENT_PHASE)
        assert request is not None
        assert request.startswith('[user]: '), request
        assert request.endswith('...'), request[-20:]
        assert len(request) <= len('[user]: ') + 1003, len(request)

    def test_build_request_none_without_user_messages(self):
        self._add(Role.ASSISTANT, 'reply only')
        assert _serialize_recent_user_messages(
            self.session, AGENT_PHASE
        ) is None


class TestCompactQueueCommands(unittest.IsolatedAsyncioTestCase):
    """Queue-side `/compact` behavior with no worker running: job
        fields are captured at enqueue time, duplicate jobs are
        refused, and `/queue` and `/nvm` handle pending jobs.
    """
    def setUp(self):
        initialize(True)
        self.session_id = f"test_cqueue_{time.time_ns()}"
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

    async def test_dedupe_and_captured_fields(self):
        harness = self.make_harness()
        out = await self.run_command(harness, "/compact some ctx")
        assert "compaction queued" in out, out
        jobs = [j for j in harness.queue if isinstance(j, CompactJob)]
        assert len(jobs) == 1, jobs
        assert jobs[0].request == "some ctx", jobs[0]
        assert jobs[0].session_id == self.session_id, jobs[0]
        assert jobs[0].phase == AGENT_PHASE, jobs[0]
        out = await self.run_command(harness, "/compact")
        assert "compaction already queued" in out, out
        jobs = [j for j in harness.queue if isinstance(j, CompactJob)]
        assert len(jobs) == 1, jobs

    async def test_queue_and_nvm_handle_jobs(self):
        harness = self.make_harness()
        await harness.submit("hello")
        await self.run_command(harness, "/compact")
        out = await self.run_command(harness, "/queue")
        assert "1: hello" in out, out
        assert "2: compact" in out, out
        out = await self.run_command(harness, "/nvm 2")
        assert "removed queued prompt 2" in out, out
        out = await self.run_command(harness, "/queue")
        assert "1: hello" in out, out
        assert "compact" not in out, out
        out = await self.run_command(harness, "/nvm")
        assert "removed queued prompt: hello" in out, out
        assert harness.queue.empty()
        out = await self.run_command(harness, "/compact")
        assert "compaction queued" in out, out


if __name__ == "__main__":
    unittest.main()
