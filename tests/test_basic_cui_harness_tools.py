"""
Tests for the `/loadtool` and `/unloadtool` slash commands in the
basic CUI harness. No inference server is needed: a dead client and
portable sessions suffice because the commands only touch the
harness tool list and the global tool registry.
"""

from contextlib import suppress
from hola.cui.basic import ChatHarness, Console
from hola.cui.basic import ainput
from hola.ollama import OllamaClient
from hola.session import Session
from hola.session.exceptions import SessionNotFoundError
from hola.session.storage import initialize
from hola.tools import get_tool, tool
from pathlib import Path
import io
import shutil
import time
import unittest


DEAD_URL = "http://127.0.0.1:1"
BUSY_REFUSAL = "cannot while the agent is running"


@tool(name="load_unload_echo", description="Echo the input text")
async def load_unload_echo(text: str) -> str:
    """Return the text prefixed with `echo:`."""
    return f"echo: {text}"


@tool(name="load_unload_add", description="Add two numbers")
def load_unload_add(a: int, b: int) -> int:
    """Return `a + b`."""
    return a + b


class TestLoadUnloadTools(unittest.IsolatedAsyncioTestCase):
    """`/loadtool` resolves names from the global registry (lazy
        importing `webfetch`/`websearch` when needed) and appends
        to `harness.tools`; `/unloadtool` removes from `harness.tools`
        only, leaving the registry intact for a later reload.
    """

    def setUp(self):
        initialize(True)
        self.session_id = f"test_loadunload_{time.time_ns()}"
        self.session = Session(self.session_id, portable=True)
        self.client = OllamaClient(DEAD_URL)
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

    def make_harness(self, tools=None):
        return ChatHarness(
            self.client, "test-model", Console("you> "),
            show_thinking=False, tools=tools or [],
            session=self.session,
        )

    async def run_command(self, harness, text):
        """Run a slash command, returning captured console output."""
        ainput.stdout = io.StringIO()
        await harness.handle_slash_command(text)
        return ainput.stdout.getvalue()

    def names(self, harness):
        return [t.name for t in harness.tools]

    async def test_load_registered_tool(self):
        harness = self.make_harness()
        out = await self.run_command(harness, "/loadtool load_unload_echo")
        assert "loaded: load_unload_echo" in out, out
        assert self.names(harness) == ["load_unload_echo"], harness.tools

    async def test_load_already_loaded_is_noop(self):
        harness = self.make_harness(tools=[get_tool("load_unload_echo")])
        out = await self.run_command(harness, "/loadtool load_unload_echo")
        assert "already loaded: load_unload_echo" in out, out
        assert self.names(harness) == ["load_unload_echo"], harness.tools

    async def test_load_unknown_tool(self):
        harness = self.make_harness()
        out = await self.run_command(harness, "/loadtool nope")
        assert "unknown tool: nope" in out, out
        assert harness.tools == [], harness.tools

    async def test_load_no_names_is_usage(self):
        harness = self.make_harness()
        out = await self.run_command(harness, "/loadtool")
        assert "usage: /loadtool" in out, out
        assert harness.tools == [], harness.tools

    async def test_load_csv_batch(self):
        harness = self.make_harness()
        out = await self.run_command(
            harness, "/loadtool load_unload_echo, nope, load_unload_add"
        )
        assert "loaded: load_unload_echo" in out, out
        assert "unknown tool: nope" in out, out
        assert "loaded: load_unload_add" in out, out
        assert self.names(harness) == [
            "load_unload_echo", "load_unload_add"
        ], harness.tools

    async def test_load_lazy_optional_tools_csv(self):
        harness = self.make_harness()
        out = await self.run_command(
            harness, "/loadtool webfetch, websearch"
        )
        assert "loaded: webfetch" in out, out
        assert "loaded: websearch" in out, out
        assert self.names(harness) == ["webfetch", "websearch"], harness.tools
        assert get_tool("webfetch") is not None
        assert get_tool("websearch") is not None

    async def test_unload_loaded_tool(self):
        harness = self.make_harness(tools=[get_tool("load_unload_echo")])
        out = await self.run_command(harness, "/unloadtool load_unload_echo")
        assert "unloaded: load_unload_echo" in out, out
        assert harness.tools == [], harness.tools

    async def test_unload_not_loaded_is_noop(self):
        harness = self.make_harness()
        out = await self.run_command(harness, "/unloadtool load_unload_echo")
        assert "not loaded: load_unload_echo" in out, out
        assert harness.tools == [], harness.tools

    async def test_unload_no_names_is_usage(self):
        harness = self.make_harness()
        out = await self.run_command(harness, "/unloadtool")
        assert "usage: /unloadtool" in out, out

    async def test_unload_csv_batch(self):
        harness = self.make_harness(tools=[
            get_tool("load_unload_echo"), get_tool("load_unload_add"),
        ])
        out = await self.run_command(
            harness, "/unloadtool load_unload_echo, load_unload_add, nope"
        )
        assert "unloaded: load_unload_echo" in out, out
        assert "unloaded: load_unload_add" in out, out
        assert "not loaded: nope" in out, out
        assert harness.tools == [], harness.tools

    async def test_load_unload_reload_round_trip(self):
        harness = self.make_harness()
        await self.run_command(harness, "/loadtool load_unload_echo")
        await self.run_command(harness, "/unloadtool load_unload_echo")
        assert harness.tools == [], harness.tools
        out = await self.run_command(harness, "/loadtool load_unload_echo")
        assert "loaded: load_unload_echo" in out, out
        assert self.names(harness) == ["load_unload_echo"], harness.tools

    async def test_tool_listing_reflects_load(self):
        harness = self.make_harness()
        await self.run_command(harness, "/loadtool load_unload_echo")
        out = await self.run_command(harness, "/tool")
        assert "load_unload_echo" in out, out
        await self.run_command(harness, "/unloadtool load_unload_echo")
        out = await self.run_command(harness, "/tool")
        assert "load_unload_echo" not in out, out

    async def test_refused_while_busy(self):
        harness = self.make_harness(tools=[get_tool("load_unload_echo")])
        harness._processing = True
        out = await self.run_command(harness, "/loadtool load_unload_add")
        assert BUSY_REFUSAL in out, out
        assert self.names(harness) == ["load_unload_echo"], harness.tools
        out = await self.run_command(
            harness, "/unloadtool load_unload_echo"
        )
        assert BUSY_REFUSAL in out, out
        assert self.names(harness) == ["load_unload_echo"], harness.tools
        harness._processing = False

    async def test_help_lists_commands(self):
        harness = self.make_harness()
        out = await self.run_command(harness, "/help")
        assert "/loadtool" in out, out
        assert "/unloadtool" in out, out


if __name__ == "__main__":
    unittest.main()
