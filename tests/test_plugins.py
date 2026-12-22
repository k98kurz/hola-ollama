"""
Tests for the plugin tool loader. Plugins are real directories
written under `temp/` and loaded through an explicit `plugins_dir`.
"""

from __future__ import annotations
from pathlib import Path
from hola.logger import get_logger
from hola.plugins import load_plugins
from hola.session import Session
from hola.tools import (
    ToolCall,
    ToolCallFunction,
    execute_tool_call,
    get_tool,
)
import contextlib
import hola.tools.bundled
import importlib
import io
import shutil
import unittest
import uuid


def _manifest(name: str, entrypoint: str | None = None) -> str:
    lines = [f'name = "{name}"', 'version = "0.1.0"']
    if entrypoint is not None:
        lines.append(f'entrypoint = "{entrypoint}"')
    lines.append('description = "Test plugin."')
    return "\n".join(lines) + "\n"


class TestPluginTools(unittest.IsolatedAsyncioTestCase):
    """Plugin loading, isolation, and tool execution."""

    def setUp(self):
        suffix = uuid.uuid4().hex[:8]
        self.base = Path("temp") / f"test_plugin_{self._testMethodName}_{suffix}"

    def tearDown(self):
        shutil.rmtree(self.base, ignore_errors=True)

    def _make_plugin(
            self, dirname: str, files: dict[str, str],
            manifest: str | None = None,
        ) -> Path:
        plugin_dir = self.base / dirname
        plugin_dir.mkdir(parents=True, exist_ok=True)
        if manifest is not None:
            (plugin_dir / "plugin.toml").write_text(manifest)
        for filename, content in files.items():
            (plugin_dir / filename).write_text(content)
        return plugin_dir

    def _load(self, plugins_dir: Path | None = None):
        return load_plugins(
            portable=True,
            plugins_dir=self.base if plugins_dir is None else plugins_dir,
        )

    @staticmethod
    def _call(name: str, arguments: dict | None = None) -> ToolCall:
        return ToolCall(
            function=ToolCallFunction(
                name=name, arguments=arguments or {}
            )
        )

    async def test_valid_plugin_registers_and_executes(self):
        self._make_plugin("plug_valid_one", {
            "__init__.py": (
                "from hola.tools import tool\n\n"
                '@tool(name="valid_greet_one", '
                'description="Greet someone.")\n'
                "def greet(name: str) -> str:\n"
                '    return f"hello {name}"\n'
            ),
        }, _manifest("plug_valid_one"))
        results = self._load()
        assert len(results) == 1, results
        assert results[0].status == "loaded", results
        assert results[0].name == "plug_valid_one", results
        assert results[0].tools == ["valid_greet_one"], results
        assert results[0].error is None, results
        assert results[0].path == (self.base / "plug_valid_one").resolve()
        result = await execute_tool_call(
            self._call("valid_greet_one", {"name": "Ada"})
        )
        assert result == "hello Ada", result

    async def test_session_aware_plugin(self):
        self._make_plugin("plug_session_one", {
            "__init__.py": (
                "from hola.tools import tool\n"
                "from hola.types import SessionProtocol\n\n"
                '@tool(name="session_echo_one", '
                'description="Echo via session memory.")\n'
                "def echo(name: str, "
                "session: SessionProtocol) -> str:\n"
                '    session.memorize("plugin_echo_one", name)\n'
                '    return f"{session.session_id}:'
                '{session.recall(\'plugin_echo_one\')}"\n'
            ),
        }, _manifest("plug_session_one"))
        results = self._load()
        assert results[0].status == "loaded", results
        session = Session("test_plugin_session_one", portable=True)
        result = await execute_tool_call(
            self._call("session_echo_one", {"name": "Ada"}), session
        )
        assert result == "test_plugin_session_one:Ada", result
        assert session.recall("plugin_echo_one") == "Ada"

    async def test_custom_entrypoint_relative_import(self):
        self._make_plugin("plug_custom_entry_one", {
            "main.py": (
                "from hola.tools import tool\n"
                "from .helpers import shout\n\n"
                '@tool(name="custom_shout_one", '
                'description="Shout a name.")\n'
                "def shout_name(name: str) -> str:\n"
                "    return shout(name)\n"
            ),
            "helpers.py": (
                "def shout(name: str) -> str:\n"
                "    return name.upper() + '!!'\n"
            ),
        }, _manifest("plug_custom_entry_one", "main.py"))
        results = self._load()
        assert results[0].status == "loaded", results
        assert results[0].tools == ["custom_shout_one"], results
        result = await execute_tool_call(
            self._call("custom_shout_one", {"name": "ada"})
        )
        assert result == "ADA!!", result

    async def test_broken_plugin_isolated_and_rolled_back(self):
        self._make_plugin("aaa_broken_one", {
            "__init__.py": (
                "from hola.tools import tool\n\n"
                '@tool(name="broken_tool_one", '
                'description="Never survives.")\n'
                "def broken() -> str:\n"
                '    return "broken"\n\n'
                'raise RuntimeError("boom")\n'
            ),
        }, _manifest("aaa_broken_one"))
        self._make_plugin("zzz_good_one", {
            "__init__.py": (
                "from hola.tools import tool\n\n"
                '@tool(name="good_tool_one", '
                'description="Good tool.")\n'
                "def good() -> str:\n"
                '    return "good"\n'
            ),
        }, _manifest("zzz_good_one"))
        results = self._load()
        assert [r.status for r in results] == ["failed", "loaded"], results
        assert "boom" in (results[0].error or ""), results
        assert results[0].tools == [], results
        assert get_tool("broken_tool_one") is None
        result = await execute_tool_call(self._call("good_tool_one"))
        assert result == "good", result

    def test_missing_and_invalid_manifest_skipped(self):
        self._make_plugin("plug_no_manifest", {
            "__init__.py": "# no manifest\n",
        })
        self._make_plugin("plug_bad_manifest", {
            "__init__.py": "# bad manifest\n",
        }, 'name = "wrong_name"\nthis is not = toml\n')
        (self.base / "loose.py").write_text("# loose file\n")
        results = self._load()
        assert len(results) == 2, results
        assert all(r.status == "skipped" for r in results), results
        assert all(r.error for r in results), results
        assert {r.name for r in results} == {
            "plug_bad_manifest", "plug_no_manifest"
        }, results

    def test_missing_plugins_dir_returns_empty(self):
        results = self._load(plugins_dir=self.base / "missing")
        assert results == [], results

    async def test_plugin_overrides_bundled_ls(self):
        self._make_plugin("plug_ls_override", {
            "__init__.py": (
                "from hola.tools import tool\n"
                "from hola.types import SessionProtocol\n\n"
                '@tool(name="ls", description="Plugin ls.")\n'
                "def plugin_ls(session: SessionProtocol) -> str:\n"
                '    return "plugin-ls"\n'
            ),
        }, _manifest("plug_ls_override"))
        logger_name = get_logger(portable=True).name
        try:
            with self.assertLogs(logger_name, level="WARNING") as logs:
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    results = self._load()
            assert results[0].status == "loaded", results
            assert results[0].tools == ["ls"], results
            assert get_tool("ls").description == "Plugin ls.", get_tool("ls")
            assert any("ls" in record.getMessage()
                       for record in logs.records), logs.records
            assert "ls" in stderr.getvalue(), stderr.getvalue()
            session = Session("test_plugin_ls_override", portable=True)
            result = await execute_tool_call(self._call("ls"), session)
            assert result == "plugin-ls", result
        finally:
            importlib.reload(hola.tools.bundled)
        assert get_tool("ls").description != "Plugin ls.", get_tool("ls")

    async def test_second_load_reports_already_loaded(self):
        self._make_plugin("plug_idempotent_one", {
            "__init__.py": (
                "from hola.tools import tool\n\n"
                '@tool(name="idempotent_one", '
                'description="Idempotent tool.")\n'
                "def idempotent() -> str:\n"
                '    return "once"\n'
            ),
        }, _manifest("plug_idempotent_one"))
        first = self._load()
        assert first[0].status == "loaded", first
        second = self._load()
        assert second[0].status == "already_loaded", second
        assert second[0].tools == [], second
        assert second[0].error is None, second
        result = await execute_tool_call(self._call("idempotent_one"))
        assert result == "once", result


if __name__ == "__main__":
    unittest.main()
