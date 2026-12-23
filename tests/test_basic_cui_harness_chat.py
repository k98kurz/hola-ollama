"""
Tests for `run_chat` session handling in the basic CUI: a new
session is created when no ID is given, explicit IDs are reused,
and the active session ID is printed at startup.
"""

from contextlib import contextmanager, redirect_stdout, suppress
from pathlib import Path
from hola.client import ClientConfig
from hola.cui.basic import AGENT_PHASE, ChatHarness, Console, ainput
from hola.cui.basic.chat import DEFAULT_MODEL, run_chat
from hola.ollama import OllamaClient
from hola.session import Session, list_sessions, session_exists
from hola.session.exceptions import SessionNotFoundError
from hola.session.storage import initialize
from hola.types import Message, Role
import asyncio
import io
import os
import shutil
import sys
import time
import unittest


DEAD_URL = "http://127.0.0.1:1"
TEST_MODEL = "granite4.1:3b"
NO_TOOLS_CONTROL = "0,0,1,0"
BUSY_REFUSAL = "cannot while the agent is running"


@contextmanager
def fake_stdin(data: bytes = b""):
    """Point fd 0 at `data` so `Console`'s tty detection sees a
        non-terminal and `input()` consumes the bytes, hitting EOF.
    """
    read_fd, write_fd = os.pipe()
    os.write(write_fd, data)
    os.close(write_fd)
    saved_fd = os.dup(0)
    os.dup2(read_fd, 0)
    os.close(read_fd)
    try:
        yield
    finally:
        os.dup2(saved_fd, 0)
        os.close(saved_fd)


class TestRunChatSessions(unittest.IsolatedAsyncioTestCase):
    """End-to-end `run_chat` tests. stdin hits EOF immediately, so
        the input loop exits before any network traffic occurs.
    """
    def setUp(self):
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)
        initialize(True)
        self._real_stdout = ainput.stdout
        self.out = io.StringIO()
        ainput.stdout = self.out

    async def asyncTearDown(self):
        ainput.stdout = self._real_stdout
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)

    async def call_chat(
            self, data: bytes = b"", model: str | None = "test-model",
            **kwargs
        ):
        with fake_stdin(data), redirect_stdout(self.out):
            await asyncio.wait_for(
                run_chat(DEAD_URL, model, **kwargs), 10
            )

    def check_default_model(self, session_id, expected):
        actual = Session(session_id, portable=True).config.get(
            'models', {}
        ).get('DEFAULT')
        assert actual == expected, (session_id, actual)

    def check_harness_config(self, session_id, expected):
        actual = Session(session_id, portable=True).config.get(
            'harness', {}
        ).get(AGENT_PHASE, {})
        assert actual == expected, (session_id, actual)

    async def test_omitted_id_creates_new_session(self):
        await self.call_chat()
        sessions = list_sessions(True)
        assert len(sessions) == 1, sessions
        sid = sessions[0]
        assert sid.startswith("20"), sid
        out = self.out.getvalue()
        assert f"session: {sid}" in out, out
        self.check_default_model(sid, 'test-model')

    async def test_existing_id_is_reused(self):
        Session("chat_test_reuse", portable=True)
        await self.call_chat(session_id="chat_test_reuse")
        sessions = list_sessions(True)
        assert sessions == ["chat_test_reuse"], sessions
        out = self.out.getvalue()
        assert "session: chat_test_reuse" in out, out
        self.check_default_model("chat_test_reuse", 'test-model')

    async def test_resume_keeps_existing_model(self):
        Session("chat_test_keep", portable=True).config = {
            'models': {'DEFAULT': 'saved-model'},
        }
        await self.call_chat(session_id="chat_test_keep", model=None)
        self.check_default_model("chat_test_keep", 'saved-model')

    async def test_resume_without_model_seeds_default(self):
        Session("chat_test_seed", portable=True)
        await self.call_chat(session_id="chat_test_seed", model=None)
        self.check_default_model("chat_test_seed", DEFAULT_MODEL)

    async def test_resume_explicit_model_overwrites(self):
        Session("chat_test_overwrite", portable=True).config = {
            'models': {'DEFAULT': 'old-model'},
        }
        await self.call_chat(
            session_id="chat_test_overwrite", model="new-model"
        )
        self.check_default_model("chat_test_overwrite", 'new-model')

    async def test_missing_id_confirmed_creates(self):
        await self.call_chat(b"Y\n", session_id="chat_test_missing")
        assert session_exists("chat_test_missing", True)
        out = self.out.getvalue()
        assert "session: chat_test_missing" in out, out
        self.check_default_model("chat_test_missing", 'test-model')

    async def test_missing_id_denied_aborts(self):
        await self.call_chat(b"n\n", session_id="chat_test_missing")
        assert not session_exists("chat_test_missing", True)
        out = self.out.getvalue()
        assert "aborting" in out, out

    async def test_effort_written_to_new_session(self):
        await self.call_chat(effort="high")
        sessions = list_sessions(True)
        assert len(sessions) == 1, sessions
        self.check_harness_config(sessions[0], {'effort': 'high'})

    async def test_effort_overwrites_on_resume(self):
        Session("chat_test_effort", portable=True).config = {
            'harness': {AGENT_PHASE: {'effort': 'low'}},
        }
        await self.call_chat(session_id="chat_test_effort", effort="high")
        self.check_harness_config(
            "chat_test_effort", {'effort': 'high'}
        )

    async def test_effort_kept_when_omitted(self):
        Session("chat_test_effort_keep", portable=True).config = {
            'harness': {AGENT_PHASE: {'effort': 'low'}},
        }
        await self.call_chat(session_id="chat_test_effort_keep", model=None)
        self.check_harness_config(
            "chat_test_effort_keep", {'effort': 'low'}
        )

    async def test_perm_hook_written_to_new_session(self):
        await self.call_chat(perm_hook="deny")
        sessions = list_sessions(True)
        assert len(sessions) == 1, sessions
        self.check_harness_config(sessions[0], {'perm_hook': 'deny'})

    async def test_perm_hook_kept_when_omitted(self):
        Session("chat_test_perm_hook_keep", portable=True).config = {
            'harness': {AGENT_PHASE: {'perm_hook': 'deny'}},
        }
        await self.call_chat(session_id="chat_test_perm_hook_keep", model=None)
        self.check_harness_config(
            "chat_test_perm_hook_keep", {'perm_hook': 'deny'}
        )

    async def test_perm_hook_must_be_valid(self):
        with self.assertRaises(ValueError) as e:
            await self.call_chat(perm_hook="bogus")
        assert "perm_hook" in str(e.exception), str(e.exception)

    async def test_effort_must_be_nonempty(self):
        with self.assertRaises(ValueError) as e:
            await self.call_chat(effort="")
        assert "non-empty" in str(e.exception), str(e.exception)

    async def test_show_thinking_written_when_explicit(self):
        await self.call_chat(show_thinking=False)
        sessions = list_sessions(True)
        assert len(sessions) == 1, sessions
        self.check_harness_config(
            sessions[0], {'show_thinking': False}
        )

    async def test_show_thinking_kept_when_omitted(self):
        Session("chat_test_thinking", portable=True).config = {
            'harness': {AGENT_PHASE: {'show_thinking': False}},
        }
        await self.call_chat(session_id="chat_test_thinking", model=None)
        self.check_harness_config(
            "chat_test_thinking", {'show_thinking': False}
        )

    async def test_max_context_written_to_new_session(self):
        await self.call_chat(max_context=8192)
        sessions = list_sessions(True)
        assert len(sessions) == 1, sessions
        config = Session(sessions[0], portable=True).config
        assert config.get('max_context') == {AGENT_PHASE: 8192}, config

    async def test_max_context_written_when_confirming_missing(self):
        await self.call_chat(
            b"Y\n", session_id="chat_test_maxctx2", max_context=2048
        )
        config = Session("chat_test_maxctx2", portable=True).config
        assert config.get('max_context') == {AGENT_PHASE: 2048}, config

    async def test_max_context_merged_into_existing_session(self):
        Session("chat_test_maxctx", portable=True).config = {
            'max_context': {'AGENT': 100, 'OTHER': 55},
        }
        await self.call_chat(
            session_id="chat_test_maxctx", max_context=8192
        )
        config = Session("chat_test_maxctx", portable=True).config
        assert config.get('max_context') == {
            'AGENT': 8192, 'OTHER': 55,
        }, config

    async def test_max_context_must_be_positive(self):
        with self.assertRaises(ValueError) as e:
            await self.call_chat(max_context=-1)
        assert "positive" in str(e.exception), str(e.exception)

    async def test_compaction_ratio_written_to_new_session(self):
        await self.call_chat(compaction_ratio=0.25)
        sessions = list_sessions(True)
        assert len(sessions) == 1, sessions
        config = Session(sessions[0], portable=True).config
        assert config.get('context_compaction_ratio') == 0.25, config

    async def test_compaction_target_merged_into_existing_session(self):
        Session("chat_test_comptgt", portable=True).config = {
            'context_compaction_target': {'AGENT': 100, 'OTHER': 55},
        }
        await self.call_chat(
            session_id="chat_test_comptgt", compaction_target=32768
        )
        config = Session("chat_test_comptgt", portable=True).config
        assert config.get('context_compaction_target') == {
            'AGENT': 32768, 'OTHER': 55,
        }, config

    async def test_compaction_ratio_must_be_positive(self):
        with self.assertRaises(ValueError) as e:
            await self.call_chat(compaction_ratio=-0.5)
        assert "positive" in str(e.exception), str(e.exception)

    async def test_compaction_target_must_be_positive(self):
        with self.assertRaises(ValueError) as e:
            await self.call_chat(compaction_target=0)
        assert "positive" in str(e.exception), str(e.exception)


class TestHarnessConfigPersistence(unittest.IsolatedAsyncioTestCase):
    """Harness toggles persist in `harness[phase]` session config
        and restore on a fresh harness or session rebind.
    """

    def setUp(self):
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)
        initialize(True)
        self.session = Session("chat_test_harness", portable=True)

    async def asyncTearDown(self):
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)

    def make_harness(self, session=None, **kwargs):
        return ChatHarness(
            OllamaClient(DEAD_URL), "test-model", Console("you> "),
            session=session or self.session, **kwargs
        )

    def check_config(self, session, expected):
        actual = Session(session.session_id, portable=True).config.get(
            'harness', {}
        ).get(AGENT_PHASE, {})
        assert actual == expected, (session.session_id, actual)

    def test_defaults(self):
        harness = self.make_harness()
        assert harness.show_thinking is True
        assert harness.stream_response is True
        assert harness.verbose is False
        assert harness.show_stats is True
        assert harness.effort is None

    def test_toggles_persist_and_restore(self):
        harness = self.make_harness(
            show_thinking=False, effort="high"
        )
        harness.stream_response = False
        harness.verbose = True
        harness.show_stats = False
        expected = {
            'show_thinking': False, 'effort': 'high',
            'streaming': False, 'verbose': True, 'show_stats': False,
        }
        self.check_config(self.session, expected)
        restored = self.make_harness()
        assert restored.show_thinking is False
        assert restored.stream_response is False
        assert restored.verbose is True
        assert restored.show_stats is False
        assert restored.effort == "high"

    async def test_rebind_restores_target_config(self):
        harness = self.make_harness(effort="high")
        target = Session("chat_test_harness_target", portable=True)
        target.config = {
            'harness': {
                AGENT_PHASE: {'effort': 'low', 'show_thinking': True},
            },
        }
        await harness.rebind_session(target)
        assert harness.effort == "low"
        assert harness.show_thinking is True

    def test_effort_must_be_nonempty(self):
        harness = self.make_harness()
        with self.assertRaises(ValueError) as e:
            harness.effort = ""
        assert "non-empty" in str(e.exception), str(e.exception)

    def test_malformed_harness_config_resets(self):
        self.session.config = {'harness': {AGENT_PHASE: None}}
        harness = self.make_harness()
        assert harness.effort is None
        harness.verbose = True
        self.check_config(self.session, {'verbose': True})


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
        assert "unrecognized slash command: /new" in out, out
        assert harness.session.session_id == self.session_id

        out = await self.run_command(harness, "/session new")
        new_id = harness.session.session_id
        assert new_id != self.session_id
        assert "started new session" in out
        assert harness.history == []
        assert session_exists(self.session_id, True)
        assert [
            m.content for m in self.session.get_history(AGENT_PHASE)
        ] == ["hi"]
        assert harness.model == TEST_MODEL

    async def test_new_with_id_and_or_name(self):
        harness = self.make_harness()
        target = f"chosen_{time.time_ns()}"
        out = await self.run_command(
            harness, f"/session new id={target} name=my chat"
        )
        assert harness.session.session_id == target
        assert harness.session.name == "my chat"
        assert f"started new session {target} (my chat)" in out, out
        out = await self.run_command(
            harness, f"/session new id={target}-2"
        )
        assert harness.session.session_id == f'{target}-2'
        assert f"started new session {target}-2" in out, out
        out = await self.run_command(
            harness, f"/session new name=my chat"
        )
        assert harness.session.name == "my chat"
        assert "started new session" in out, out
        assert "(my chat)" in out, out
        out = await self.run_command(
            harness, f"/session new name= id={target}-3"
        )
        assert harness.session.session_id == f"{target}-3"
        assert harness.session.name is None
        assert f"started new session {target}-3" in out, out

    async def test_new_existing_id_errors(self):
        existing = Session(f"existing_{time.time_ns()}", portable=True)
        harness = self.make_harness()
        out = await self.run_command(
            harness, f"/session new id={existing.session_id}"
        )
        assert f"session '{existing.session_id}' already exists" in out, out
        assert harness.session.session_id == self.session_id

    async def test_new_ignores_unknown_and_empty_kwargs(self):
        harness = self.make_harness()
        out = await self.run_command(
            harness, "/session new bogus id= name= junk=1"
        )
        assert "started new session" in out, out
        assert harness.session.session_id != self.session_id
        assert harness.session.name is None
        assert session_exists(harness.session.session_id, True)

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
        assert (
            "usage: /session [new [id={id} [name={name}]]|list|"
            "name [str]|rm {id}|switch {id}]" in out
        ), out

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
        out = await self.run_command(harness, "/session new")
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
        out = await self.run_command(harness, "/session new")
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

        for cmd in ("/clear", "/session new", "/rollback", "/rollforward",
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
        self.session.add_compaction(
            TEST_MODEL, AGENT_PHASE, "summary",
            [m.id for m in history],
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
            marked by the first compaction keep its id, rows marked
            by the second compaction (including the original row of
            the re-appended tail) get its id, and neither compaction
            row is marked.
        """
        harness = self.seed_turns(1)
        first = self.compact(harness)
        self.add_turn(1)
        self.add_turn(2)
        window = self.session.get_history(AGENT_PHASE)
        second = self.session.add_compaction(
            TEST_MODEL, AGENT_PHASE, "summary two",
            [m.id for m in window],
        )
        self.session.add_message(
            TEST_MODEL, AGENT_PHASE,
            Message(role=Role.ASSISTANT, content="a2"),
        )
        harness.history = self.session.get_history(AGENT_PHASE)
        assert [m.content for m in harness.history] == [
            "summary two", "a2",
        ], harness.history

        def marks_by_content():
            full = self.session.get_history(
                AGENT_PHASE, only_since_last_compaction=False
            )
            marks = {}
            for m in full:
                marks.setdefault(m.content, []).append(m.compacted_by)
            return marks

        marks = marks_by_content()
        assert marks["u0"] == [first.id], marks
        assert marks["u1"] == [second.id], marks
        assert marks["a2"] == [second.id, None], marks

        out = await self.run_command(harness, "/rollback")
        assert "rolled back past compaction" in out, out
        assert "4 messages restored" in out, out
        marks = marks_by_content()
        assert marks["u0"] == [first.id], marks
        assert marks["a0"] == [first.id], marks
        assert marks["u1"] == [None], marks
        assert marks["a1"] == [None], marks
        assert marks["u2"] == [None], marks
        assert marks["a2"] == [None], marks

        out = await self.run_command(harness, "/rollforward")
        assert "rolled forward 2 messages" in out, out
        assert harness.rollback_buffer == []
        assert [m.content for m in harness.history] == [
            "summary two", "a2",
        ]
        marks = marks_by_content()
        assert marks["u0"] == [first.id], marks
        assert marks["a0"] == [first.id], marks
        assert marks["u1"] == [second.id], marks
        assert marks["a1"] == [second.id], marks
        assert marks["u2"] == [second.id], marks
        assert marks["a2"] == [second.id, None], marks
        assert marks["summary"] == [second.id], marks
        assert marks["summary two"] == [None], marks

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
