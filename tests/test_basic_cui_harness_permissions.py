"""
Tests for the harness permission workflow: `/perm` management and
interactive `/allow` / `/deny` approval. Uses a real `Console` in
fallback mode and never calls Ollama.
"""

import asyncio
import contextlib
import io
import shutil
import unittest
from pathlib import Path
from hola.cui.basic import ainput
from hola.cui.basic.ainput import Console, SilentConsole
from hola.cui.basic.harness import ChatHarness
from hola.errors import ToolExecutionError
from hola.session.session import Session
from hola.session.storage import initialize
from hola.tools.core import execute_tool_call, get_tool
from hola.tools.types import ToolCall, ToolCallFunction


async def _wait_for(predicate, timeout=5.0):
    """Poll `predicate` until it is true or `timeout` elapses."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise TimeoutError("condition not met in time")
        await asyncio.sleep(0.01)


async def _wait_for_pending(harness, timeout=5.0):
    """Wait until the harness holds a pending permission request.
        Returns the pending tuple. Raises `TimeoutError` if none
        appears in time.
    """
    await _wait_for(lambda: harness._pending_approval is not None, timeout)
    return harness._pending_approval


class HarnessPermissionTest(unittest.TestCase):
    """Shared setup: portable session, real Console, output capture."""
    def setUp(self):
        """Build the harness and swap the console's output stream."""
        initialize(True)
        self.output = io.StringIO()
        self._real_stdout = ainput.stdout
        ainput.stdout = self.output
        with contextlib.redirect_stdout(io.StringIO()):
            self.console = Console()
        self.session = Session("harness_perm_test", portable=True)
        self.harness = ChatHarness(
            None, "test", self.console, tools=[get_tool("write")],
            session=self.session,
        )

    def tearDown(self):
        """Restore the output stream and remove the scratch store."""
        ainput.stdout = self._real_stdout
        shutil.rmtree(Path.cwd() / ".hola", ignore_errors=True)


class TestPermCommand(HarnessPermissionTest):
    """`/perm` list, grant, and rm behavior."""
    def test_perm_grant_and_remove(self):
        """`/perm grant` stores the mode; `/perm rm` removes it."""
        path = "/tmp/harness_perm_target.txt"
        asyncio.run(self.harness.handle_slash_command(
            f"/perm grant {path} rw"
        ))
        assert self.session.resolve_permission(path).value == 6
        asyncio.run(self.harness.handle_slash_command(
            f"/perm rm {path}"
        ))
        assert self.session.resolve_permission(path).value == 0

    def test_perm_grant_accepts_octal_and_rejects_bad_mode(self):
        """Single-digit octal modes work; invalid modes are refused."""
        asyncio.run(self.harness.handle_slash_command(
            "/perm grant /tmp/harness_octal.txt 7"
        ))
        assert (
            self.session.resolve_permission("/tmp/harness_octal.txt").value
            == 7
        )
        asyncio.run(self.harness.handle_slash_command(
            "/perm grant /tmp/harness_bad.txt q"
        ))
        assert (
            self.session.resolve_permission("/tmp/harness_bad.txt").value
            == 0
        )
        assert "invalid mode" in self.output.getvalue()

    def test_perm_grant_resolves_relative_paths(self):
        """Relative grant paths resolve against the session cwd."""
        asyncio.run(self.harness.handle_slash_command(
            "/perm grant rel_target.txt x"
        ))
        target = str(Path(self.session.cwd) / "rel_target.txt")
        assert self.session.resolve_permission(target).value == 1

    def test_perm_grant_path_with_spaces(self):
        """Paths containing spaces survive grant and rm."""
        path = "/tmp/harness spaced perm.txt"
        asyncio.run(self.harness.handle_slash_command(
            f"/perm grant {path} rw"
        ))
        assert self.session.resolve_permission(path).value == 6
        asyncio.run(self.harness.handle_slash_command(
            f"/perm rm {path}"
        ))
        assert self.session.resolve_permission(path).value == 0

    def test_perm_grant_strips_surrounding_quotes(self):
        """A quoted path is stored without the quote characters."""
        path = "/tmp/harness perm quoted.txt"
        asyncio.run(self.harness.handle_slash_command(
            f'/perm grant "{path}" rw'
        ))
        assert self.session.resolve_permission(path).value == 6

    def test_perm_grant_missing_mode_shows_usage(self):
        """A grant with no mode token prints usage and stores
            nothing.
        """
        asyncio.run(self.harness.handle_slash_command(
            "/perm grant /tmp/harness_no_mode.txt "
        ))
        out = self.output.getvalue()
        assert "usage: /perm grant" in out, out
        value = self.session.resolve_permission(
            "/tmp/harness_no_mode.txt"
        ).value
        assert value == 0, value

    def test_perm_grant_tolerates_extra_spaces(self):
        """Irregular spacing between tokens does not corrupt paths
            or modes.
        """
        asyncio.run(self.harness.handle_slash_command(
            "/perm   grant   /tmp/harness_spaced.txt   rw"
        ))
        value = self.session.resolve_permission(
            "/tmp/harness_spaced.txt"
        ).value
        assert value == 6, value

    def test_perm_rm_quoted_path_with_spaces(self):
        """An unquoted grant is removed by a quoted rm, including a
            quoted absolute path.
        """
        path = "/tmp/harness perm quoted rm.txt"
        asyncio.run(self.harness.handle_slash_command(
            f"/perm grant {path} rw"
        ))
        assert self.session.resolve_permission(path).value == 6
        asyncio.run(self.harness.handle_slash_command(
            f'/perm rm "{path}"'
        ))
        assert self.session.resolve_permission(path).value == 0

    def test_perm_rm_missing_reports_no_entry(self):
        """Removing an ungranted path prints a notice and leaves
            existing entries untouched.
        """
        granted = "/tmp/harness perm keep.txt"
        asyncio.run(self.harness.handle_slash_command(
            f"/perm grant {granted} rw"
        ))
        asyncio.run(self.harness.handle_slash_command(
            "/perm rm /tmp/harness perm missing.txt"
        ))
        assert "no permission entry for" in self.output.getvalue()
        assert self.session.resolve_permission(granted).value == 6

    def test_perm_list_shows_entries_and_defaults(self):
        """`/perm list` prints stored modes and the defaults hint."""
        asyncio.run(self.harness.handle_slash_command(
            "/perm grant /tmp/harness_list.txt rw"
        ))
        asyncio.run(self.harness.handle_slash_command("/perm list"))
        out = self.output.getvalue()
        assert "/tmp/harness_list.txt" in out
        assert "defaults: temp rwx, cwd r, elsewhere none" in out


class TestPermHook(HarnessPermissionTest):
    """`/perm hook` mode: storage, validation, and hook behavior."""
    def test_default_is_ask_and_bare_shows_it(self):
        """A fresh harness defaults to `ask`; bare `/perm hook` shows it."""
        assert self.harness.perm_hook == "ask"
        asyncio.run(self.harness.handle_slash_command("/perm hook"))
        assert "permission hook: ask" in self.output.getvalue()

    def test_invalid_perm_hook_rejected(self):
        """The property setter rejects values outside the mode set."""
        with self.assertRaises(ValueError):
            self.harness.perm_hook = "bogus"
        assert self.harness.perm_hook == "ask"

    def test_set_and_persist_mode(self):
        """Setting a mode persists it in the harness session config."""
        asyncio.run(self.harness.handle_slash_command("/perm hook deny"))
        assert self.harness.perm_hook == "deny"
        entry = self.session.config.get('harness', {}).get(
            self.harness.phase, {}
        )
        assert entry.get('perm_hook') == "deny", entry
        asyncio.run(self.harness.handle_slash_command("/perm hook allow"))
        assert self.harness.perm_hook == "allow"

    def test_invalid_mode_rejected(self):
        """Unknown or multi-token modes print usage and change nothing."""
        asyncio.run(self.harness.handle_slash_command("/perm hook bogus"))
        asyncio.run(self.harness.handle_slash_command("/perm hook ask extra"))
        assert self.harness.perm_hook == "ask"
        assert self.output.getvalue().count(
            "usage: /perm hook [ask|deny|allow]"
        ) == 2

    def test_deny_mode_refuses_without_prompt(self):
        """`deny` returns granted bits with no pending request."""
        self.harness.perm_hook = "deny"
        perm = asyncio.run(self.session.get_file_permission(
            "/tmp/harness_hook_deny.txt", 2
        ))
        assert perm.value == 0
        assert self.harness._pending_approval is None
        assert "Permission request" not in self.output.getvalue()

    def test_allow_mode_approves_transiently(self):
        """`allow` grants the bits without persisting or prompting."""
        self.harness.perm_hook = "allow"
        perm = asyncio.run(self.session.get_file_permission(
            "/tmp/harness_hook_allow.txt", 2
        ))
        assert perm.value == 2
        assert self.session.resolve_permission(
            "/tmp/harness_hook_allow.txt"
        ).value == 0
        assert self.harness._pending_approval is None

    def test_switch_to_deny_resolves_pending(self):
        """Switching to `deny` mid-prompt denies the pending request."""
        async def run():
            task = asyncio.create_task(self.session.get_file_permission(
                "/tmp/harness_hook_switch_deny.txt", 2
            ))
            await _wait_for_pending(self.harness)
            await self.harness.handle_slash_command("/perm hook deny")
            return await task

        perm = asyncio.run(run())
        assert perm.value == 0
        assert self.harness._pending_approval is None

    def test_switch_to_allow_resolves_pending_transiently(self):
        """Switching to `allow` approves the pending request, once."""
        async def run():
            task = asyncio.create_task(self.session.get_file_permission(
                "/tmp/harness_hook_switch_allow.txt", 2
            ))
            await _wait_for_pending(self.harness)
            await self.harness.handle_slash_command("/perm hook allow")
            return await task

        perm = asyncio.run(run())
        assert perm.value == 2
        assert self.session.resolve_permission(
            "/tmp/harness_hook_switch_allow.txt"
        ).value == 0

    def test_switch_to_ask_leaves_pending(self):
        """Switching back to `ask` keeps the prompt awaiting a decision."""
        async def run():
            task = asyncio.create_task(self.session.get_file_permission(
                "/tmp/harness_hook_switch_ask.txt", 2
            ))
            await _wait_for_pending(self.harness)
            await self.harness.handle_slash_command("/perm hook ask")
            assert self.harness._pending_approval is not None
            await self.harness.handle_slash_command("/deny")
            return await task

        perm = asyncio.run(run())
        assert perm.value == 0


class TestApprovalFlow(HarnessPermissionTest):
    """Interactive `/allow` and `/deny` resolution of requests."""
    def test_allow_persists_grant(self):
        """`/allow` resolves the request and persists the new bits."""
        path = "/tmp/harness_allow_persist.txt"

        async def run():
            task = asyncio.create_task(
                self.session.get_file_permission(path, 2)
            )
            pending = await _wait_for_pending(self.harness)
            assert pending[0] == path
            assert pending[1] == 2
            assert pending[2] == 0
            await self.harness.handle_slash_command("/allow")
            return await task

        perm = asyncio.run(run())
        assert perm.value == 2
        assert self.session.resolve_permission(path).value == 2
        out = self.output.getvalue()
        assert f"Permission request: w on {path}" in out

    def test_allow_once_does_not_persist(self):
        """`/allow once` grants the request without persisting."""
        path = "/tmp/harness_allow_once.txt"

        async def run():
            task = asyncio.create_task(
                self.session.get_file_permission(path, 2)
            )
            await _wait_for_pending(self.harness)
            await self.harness.handle_slash_command("/allow once")
            return await task

        perm = asyncio.run(run())
        assert perm.value == 2
        assert self.session.resolve_permission(path).value == 0

    def test_deny_returns_denied_permission(self):
        """`/deny` resolves the request with the granted bits only."""
        path = "/tmp/harness_deny.txt"

        async def run():
            task = asyncio.create_task(
                self.session.get_file_permission(path, 2)
            )
            await _wait_for_pending(self.harness)
            await self.harness.handle_slash_command("/deny")
            return await task

        perm = asyncio.run(run())
        assert perm.value == 0
        assert self.session.resolve_permission(path).value == 0

    def test_allow_and_deny_without_pending_request(self):
        """`/allow` and `/deny` report when nothing is pending."""
        asyncio.run(self.harness.handle_slash_command("/allow"))
        asyncio.run(self.harness.handle_slash_command("/deny"))
        out = self.output.getvalue()
        assert out.count("no pending permission request") == 2

    def test_deny_rejects_extra_args(self):
        """`/deny` with extra arguments prints usage."""
        asyncio.run(self.harness.handle_slash_command("/deny now"))
        assert "usage: /deny" in self.output.getvalue()

    def test_cancel_denies_pending_request(self):
        """`/cancel` resolves a pending approval with a denial."""
        path = "/tmp/harness_cancel_deny.txt"

        async def run():
            self.harness._worker_task = asyncio.create_task(
                asyncio.sleep(60)
            )
            task = asyncio.create_task(
                self.session.get_file_permission(path, 2)
            )
            await _wait_for_pending(self.harness)
            await self.harness.handle_slash_command("/cancel")
            return await task

        perm = asyncio.run(run())
        assert perm.value == 0
        assert self.harness._pending_approval is None

    def test_bad_allow_usage(self):
        """Junk arguments print usage; a later valid `/allow` works."""
        async def run():
            task = asyncio.create_task(
                self.session.get_file_permission(
                    "/tmp/harness_usage.txt", 2
                )
            )
            await _wait_for_pending(self.harness)
            await self.harness.handle_slash_command("/allow forever")
            assert "usage: /allow [once]" in self.output.getvalue()
            await self.harness.handle_slash_command("/allow")
            return await task

        perm = asyncio.run(run())
        assert perm.value == 2


class TestCancelCommand(HarnessPermissionTest):
    """Scoped cancellation: `/cancel [all|turn|tool]`."""
    def test_cancel_usage_rejects_bad_scope(self):
        """An unknown `/cancel` scope prints usage."""
        asyncio.run(self.harness.handle_slash_command("/cancel bogus"))
        assert "usage: /cancel" in self.output.getvalue()

    def test_cancel_turn_cancels_worker_only(self):
        """`/cancel turn` cancels the worker and spawns a replacement."""
        async def run():
            worker = asyncio.create_task(asyncio.sleep(60))
            self.harness._worker_task = worker
            await self.harness.handle_slash_command("/cancel turn")
            with contextlib.suppress(asyncio.CancelledError):
                await worker
            assert worker.cancelled()
            assert self.harness._worker_task is not worker

        asyncio.run(run())

    def test_cancel_tool_kills_pending_background_tool(self):
        """`/cancel tool` cancels a background tool awaiting approval."""
        target = "/tmp/harness_cancel_tool.txt"

        async def run():
            worker = asyncio.create_task(asyncio.sleep(60))
            self.harness._worker_task = worker
            await self.harness.handle_slash_command(
                f"/tool write path={target} content=hi"
            )
            await _wait_for_pending(self.harness)
            await self.harness.handle_slash_command("/cancel tool")
            await _wait_for(lambda: not self.harness._bg_tasks)
            assert self.harness._pending_approval is None
            assert not worker.cancelled()

        asyncio.run(run())
        assert not Path(target).exists()


class TestToolApprovalE2E(HarnessPermissionTest):
    """End-to-end tool writes through the approval hook."""
    def test_write_succeeds_after_allow(self):
        """A denied write succeeds once the user approves."""
        target = "/tmp/harness_e2e_write.txt"

        async def run():
            tc = ToolCall(ToolCallFunction("write", {
                "path": target, "content": "hello",
            }))
            task = asyncio.create_task(execute_tool_call(
                tc, self.session, {"write"}
            ))
            await _wait_for_pending(self.harness)
            await self.harness.handle_slash_command("/allow")
            return await task

        asyncio.run(run())
        assert Path(target).read_text() == "hello"
        Path(target).unlink()
        assert self.session.resolve_permission("/tmp").value == 2

    def test_write_raises_when_denied(self):
        """A denied write raises `ToolExecutionError`."""
        target = "/tmp/harness_e2e_denied.txt"

        async def run():
            tc = ToolCall(ToolCallFunction("write", {
                "path": target, "content": "hello",
            }))
            task = asyncio.create_task(execute_tool_call(
                tc, self.session, {"write"}
            ))
            await _wait_for_pending(self.harness)
            await self.harness.handle_slash_command("/deny")
            return await task

        with self.assertRaises(ToolExecutionError) as e:
            asyncio.run(run())
        assert "Permission denied for write" in str(e.exception)

    def test_tool_command_permission_flow(self):
        """`/tool` returns immediately and a prompt resolves it."""
        target = "/tmp/harness_tool_cmd.txt"

        def current():
            try:
                return Path(target).read_text()
            except FileNotFoundError:
                return None

        async def run():
            await self.harness.handle_slash_command(
                f"/tool write path={target} content=hi"
            )
            await _wait_for_pending(self.harness)
            await self.harness.handle_slash_command("/allow")
            await _wait_for(lambda: current() == "hi")

        asyncio.run(run())
        assert Path(target).read_text() == "hi"
        Path(target).unlink()


class TestNonInteractiveApproval(unittest.TestCase):
    """`ask` must not block when the console cannot prompt for it."""
    def setUp(self):
        """Build a harness on a console that discards output and has
            no input method.
        """
        initialize(True)
        self.session = Session("harness_silent_approval", portable=True)
        self.harness = ChatHarness(
            None, "test", SilentConsole(), tools=[get_tool("write")],
            session=self.session,
        )

    def tearDown(self):
        """Remove the scratch store."""
        shutil.rmtree(Path.cwd() / ".hola", ignore_errors=True)

    def test_ask_denies_without_a_prompt(self):
        """A silent console cannot prompt, so `ask` denies at once."""
        async def run():
            return await asyncio.wait_for(
                self.session.get_file_permission("/tmp/harness_silent.txt", 2),
                2,
            )

        perm = asyncio.run(run())
        assert perm.value == 0, perm
        assert self.harness._pending_approval is None


if __name__ == "__main__":
    unittest.main()
