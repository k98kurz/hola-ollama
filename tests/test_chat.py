"""
Tests for `run_chat` session handling in the basic CUI: a new
session is created when no ID is given, explicit IDs are reused,
and the active session ID is printed at startup.
"""

from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from hola.cui.basic import ainput
from hola.cui.basic.chat import run_chat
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

    async def call_chat(self, data: bytes = b"", **kwargs):
        with fake_stdin(data), redirect_stdout(self.out):
            await asyncio.wait_for(
                run_chat(DEAD_URL, "test-model", **kwargs), 10
            )

    async def test_omitted_id_creates_new_session(self):
        await self.call_chat()
        sessions = list_sessions(True)
        assert len(sessions) == 1, sessions
        sid = sessions[0]
        assert sid.startswith("20"), sid
        out = self.out.getvalue()
        assert f"session: {sid}" in out, out

    async def test_existing_id_is_reused(self):
        Session("chat_test_reuse", portable=True)
        await self.call_chat(session_id="chat_test_reuse")
        sessions = list_sessions(True)
        assert sessions == ["chat_test_reuse"], sessions
        out = self.out.getvalue()
        assert "session: chat_test_reuse" in out, out

    async def test_missing_id_confirmed_creates(self):
        await self.call_chat(b"Y\n", session_id="chat_test_missing")
        assert session_exists("chat_test_missing", True)
        out = self.out.getvalue()
        assert "session: chat_test_missing" in out, out

    async def test_missing_id_denied_aborts(self):
        await self.call_chat(b"n\n", session_id="chat_test_missing")
        assert not session_exists("chat_test_missing", True)
        out = self.out.getvalue()
        assert "aborting" in out, out


if __name__ == "__main__":
    unittest.main()