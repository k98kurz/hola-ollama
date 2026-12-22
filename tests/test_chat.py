"""
Tests for `run_chat` session handling in the basic CUI: a new
session is created when no ID is given, explicit IDs are reused,
and the active session ID is printed at startup.
"""

from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from hola.cui.basic import AGENT_PHASE, ChatHarness, Console, ainput
from hola.cui.basic.chat import DEFAULT_MODEL, run_chat
from hola.ollama import OllamaClient
from hola.session import Session, list_sessions, session_exists
from hola.session.storage import initialize
import asyncio
import io
import os
import shutil
import unittest


DEAD_URL = "http://127.0.0.1:1"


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


if __name__ == "__main__":
    unittest.main()
