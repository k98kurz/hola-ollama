"""
Tests for bundled tools.
"""

import asyncio
import unittest
import shutil
from pathlib import Path
from hola.errors import ToolExecutionError
from hola.session.session import Session
from hola.session.storage import initialize
from hola.tools.core import execute_tool_call, list_tools
from hola.tools.paging import (
    DEFAULT_PAGE,
    MAX_LINE_CHARS,
    PAGE_NOTICE_TEMPLATE,
    TEXT_NOTICE_TEMPLATE,
)
from hola.tools.types import ToolCall, ToolCallFunction
from hola.permissions import Permission

# Fixtures for the recursive bounding tests need more entries than a page
# holds, otherwise nothing gets truncated and the test proves nothing.
LS_RECURSIVE_DIRS = 20
LS_RECURSIVE_FILES = 12


class TestSessionBase(unittest.TestCase):
    """Base class for bundled tool tests with proper session lifecycle."""
    def setUp(self):
        """Set up test fixtures."""
        initialize(True)
        session_id = self.__class__.__name__.lower()
        self.session = Session(session_id, portable=True)
        self.test_dir = Path.cwd() / ".hola"

    def permit(self, path: str | Path, mode: int = 7) -> None:
        """Grant `mode` permission on `path` to the session."""
        self.session.set_permission(str(path), Permission(mode))

    def record_permission_requests(self) -> list:
        """Install a hook that records requests and allows them all."""
        requests = []

        async def hook(path, requested, current):
            requests.append((path, requested, current))
            return (True, [])

        self.session.set_permission_hook(hook)
        return requests

    def tearDown(self):
        """Clean up after tests."""
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)


class TestMemorizeAndRecall(TestSessionBase):
    def test_memorize_and_recall_basic(self):
        async def test():
            call = ToolCall(
                function=ToolCallFunction(
                    name="memorize",
                    arguments={"key": "test_key", "value": "test_value"},
                ),
            )
            await execute_tool_call(call, self.session)

            recall_call = ToolCall(
                function=ToolCallFunction(
                    name="recall",
                    arguments={"key": "test_key"},
                ),
            )
            result = await execute_tool_call(recall_call, self.session)
            self.assertEqual(result, "test_value")

        asyncio.run(test())

    def test_memorize_overwrite(self):
        async def test():
            call1 = ToolCall(
                function=ToolCallFunction(
                    name="memorize",
                    arguments={"key": "test_key", "value": "old_value"},
                ),
            )
            await execute_tool_call(call1, self.session)

            call2 = ToolCall(
                function=ToolCallFunction(
                    name="memorize",
                    arguments={"key": "test_key", "value": "new_value"},
                ),
            )
            await execute_tool_call(call2, self.session)

            recall_call = ToolCall(
                function=ToolCallFunction(
                    name="recall",
                    arguments={"key": "test_key"},
                ),
            )
            result = await execute_tool_call(recall_call, self.session)
            self.assertEqual(result, "new_value")

        asyncio.run(test())

    def test_complex_data_structures(self):
        async def test():
            complex_data = {"nested": {"list": [1, 2, 3], "value": None}}

            call = ToolCall(
                function=ToolCallFunction(
                    name="memorize",
                    arguments={"key": "complex_key", "value": complex_data},
                ),
            )
            await execute_tool_call(call, self.session)

            recall_call = ToolCall(
                function=ToolCallFunction(
                    name="recall",
                    arguments={"key": "complex_key"},
                ),
            )
            result = await execute_tool_call(recall_call, self.session)
            self.assertEqual(result, complex_data)

        asyncio.run(test())

    def test_tools_registered_and_schema(self):
        tools = list_tools()
        tool_names = [t.name for t in tools]
        self.assertIn("memorize", tool_names)
        self.assertIn("recall", tool_names)

        memorize_tool = next((t for t in tools if t.name == "memorize"), None)
        self.assertIsNotNone(memorize_tool)
        params = memorize_tool.parameters.get("properties", {})
        self.assertNotIn("session", params)
        required = memorize_tool.parameters.get("required", [])
        self.assertNotIn("session", required)

        recall_tool = next((t for t in tools if t.name == "recall"), None)
        self.assertIsNotNone(recall_tool)
        params = recall_tool.parameters.get("properties", {})
        self.assertNotIn("session", params)
        required = recall_tool.parameters.get("required", [])
        self.assertNotIn("session", required)


class TestGrep(TestSessionBase):
    def test_grep_single_file(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text("hello world\nhello there\ngoodbye world")

            call = ToolCall(
                function=ToolCallFunction(
                    name="grep",
                    arguments={"pattern": "hello", "path": "test.txt"},
                ),
            )
            result = await execute_tool_call(call, self.session)
            self.assertEqual(len(result), 2)
            self.assertIn("hello world", result[0])
            self.assertIn("hello there", result[1])

            test_file.unlink()

        asyncio.run(test())

    def test_grep_line_numbers(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text("line one\nline two\nline three\nline four")

            call = ToolCall(
                function=ToolCallFunction(
                    name="grep",
                    arguments={"pattern": "line", "path": "test.txt", "n": True},
                ),
            )
            result = await execute_tool_call(call, self.session)
            self.assertEqual(len(result), 4)
            self.assertTrue(result[0].startswith("1:"))
            self.assertTrue(result[1].startswith("2:"))

            test_file.unlink()

        asyncio.run(test())

    def test_grep_recursive(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            testdir = Path(self.session.dbsession.cwd) / "testdir"
            testdir.mkdir()
            self.session.set_permission(str(testdir), Permission(7))

            subdir = testdir / "subdir"
            subdir.mkdir()
            self.session.set_permission(str(subdir), Permission(7))

            test_file1 = testdir / "test1.txt"
            test_file1.write_text("hello world")

            test_file2 = subdir / "test2.txt"
            test_file2.write_text("hello there")

            call = ToolCall(
                function=ToolCallFunction(
                    name="grep",
                    arguments={"pattern": "hello", "path": "testdir", "r": True},
                ),
            )
            result = await execute_tool_call(call, self.session)
            self.assertEqual(len(result), 2)

            test_file1.unlink()
            test_file2.unlink()
            subdir.rmdir()
            testdir.rmdir()

        asyncio.run(test())

    def test_grep_context_after(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text(
                "line one\nline two\nline three\nline four\nline five")

            call = ToolCall(
                function=ToolCallFunction(
                    name="grep",
                    arguments={"pattern": "line two", "path": "test.txt", "A": 2},
                ),
            )
            result = await execute_tool_call(call, self.session)
            self.assertIn("line two", result[0])
            self.assertEqual(len(result), 3)

            test_file.unlink()

        asyncio.run(test())

    def test_grep_context_before(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text(
                "line one\nline two\nline three\nline four\nline five")

            call = ToolCall(
                function=ToolCallFunction(
                    name="grep",
                    arguments={"pattern": "line four", "path": "test.txt", "B": 2},
                ),
            )
            result = await execute_tool_call(call, self.session)
            self.assertIn("line four", result[-1])
            self.assertEqual(len(result), 3)

            test_file.unlink()

        asyncio.run(test())

    def test_grep_data_string(self):
        async def test():
            call = ToolCall(
                function=ToolCallFunction(
                    name="grep",
                    arguments={
                        "pattern": "hello", "data": "hello world\nhello there"
                    },
                ),
            )
            result = await execute_tool_call(call, self.session)
            self.assertEqual(len(result), 2)

        asyncio.run(test())

    def test_grep_data_list(self):
        async def test():
            call = ToolCall(
                function=ToolCallFunction(
                    name="grep",
                    arguments={
                        "pattern": "hello",
                        "data": ["hello world", "hello there", "goodbye"],
                    },
                ),
            )
            result = await execute_tool_call(call, self.session)
            self.assertEqual(len(result), 2)

        asyncio.run(test())

    def test_grep_data_dict(self):
        async def test():
            call = ToolCall(
                function=ToolCallFunction(
                    name="grep",
                    arguments={
                        "pattern": "hello",
                        "data": {"key": "hello world", "other": "goodbye"},
                    },
                ),
            )
            result = await execute_tool_call(call, self.session)
            self.assertEqual(len(result), 1)

        asyncio.run(test())

    def test_grep_pattern_not_found(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text("hello world")

            call = ToolCall(
                function=ToolCallFunction(
                    name="grep",
                    arguments={"pattern": "xyz", "path": "test.txt"},
                ),
            )
            result = await execute_tool_call(call, self.session)
            self.assertEqual(len(result), 0)

            test_file.unlink()

        asyncio.run(test())

    def test_grep_permission_denied(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text("hello world")

            self.session.set_permission(str(test_file), Permission(0))

            call = ToolCall(
                function=ToolCallFunction(
                    name="grep",
                    arguments={"pattern": "hello", "path": "test.txt"},
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call, self.session)
            self.assertIn("permission denied", str(cm.exception).lower())

            test_file.unlink()

        asyncio.run(test())

    def test_grep_pagination(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "many.txt"
            test_file.write_text(
                "\n".join(f"match {i}" for i in range(10)))

            async def page(offset, limit):
                call = ToolCall(
                    function=ToolCallFunction(
                        name="grep",
                        arguments={
                            "pattern": "match", "path": "many.txt",
                            "offset": offset, "limit": limit,
                        },
                    ),
                )
                return await execute_tool_call(call, self.session)

            first = await page(0, 3)
            second = await page(3, 3)
            tail = await page(9, 3)

            assert first == [
                "match 0", "match 1", "match 2",
                "[truncated: showing entries 0-2; pass offset=3 to continue]",
            ]
            assert second == [
                "match 3", "match 4", "match 5",
                "[truncated: showing entries 3-5; pass offset=6 to continue]",
            ]
            assert tail == ["match 9"]

            test_file.unlink()

        asyncio.run(test())

    def test_grep_limit(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "big.txt"
            test_file.write_text(
                "\n".join(f"line {i} hit" for i in range(250)))

            call_default = ToolCall(
                function=ToolCallFunction(
                    name="grep",
                    arguments={"pattern": "hit", "path": "big.txt"},
                ),
            )
            result = await execute_tool_call(call_default, self.session)
            assert len(result) == DEFAULT_PAGE + 1
            assert PAGE_NOTICE_TEMPLATE.format(
                unit="entries", start=0, end=DEFAULT_PAGE - 1,
                next_offset=DEFAULT_PAGE,
            ) in result

            call_small = ToolCall(
                function=ToolCallFunction(
                    name="grep",
                    arguments={
                        "pattern": "hit", "path": "big.txt", "limit": 5
                    },
                ),
            )
            assert len(await execute_tool_call(call_small, self.session)) == 6

            test_file.unlink()

        asyncio.run(test())

    def test_grep_long_line_truncated(self):
        async def test():
            data = ["short", "x" * (MAX_LINE_CHARS * 2), "short"]

            call = ToolCall(
                function=ToolCallFunction(
                    name="grep",
                    arguments={"pattern": "x", "data": data},
                ),
            )
            result = await execute_tool_call(call, self.session)

            assert len(result) == 1
            assert len(result[0]) == MAX_LINE_CHARS + len(
                TEXT_NOTICE_TEMPLATE.format(dropped=MAX_LINE_CHARS)
            )
            assert result[0].startswith("x" * MAX_LINE_CHARS)

        asyncio.run(test())

    def test_grep_invalid_offset_limit(self):
        async def test():
            self.permit(self.session.dbsession.cwd)
            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text("hello world")

            for bad in ({"limit": 0}, {"offset": -1}, {"offset": 1, "limit": 0}):
                call = ToolCall(
                    function=ToolCallFunction(
                        name="grep",
                        arguments={"pattern": "hello", "path": "test.txt", **bad},
                    ),
                )
                with self.assertRaises(ToolExecutionError) as cm:
                    await execute_tool_call(call, self.session)
                assert "offset" in str(cm.exception).lower()

            test_file.unlink()

        asyncio.run(test())

    def test_grep_binary_skipped(self):
        async def test():
            self.permit(self.session.dbsession.cwd)
            test_file = Path(self.session.dbsession.cwd) / "blob.bin"
            test_file.write_bytes(b"\x00\x01hello\x00world\x00")

            call = ToolCall(
                function=ToolCallFunction(
                    name="grep",
                    arguments={"pattern": "hello", "path": "blob.bin"},
                ),
            )
            assert await execute_tool_call(call, self.session) == []

            test_file.unlink()

        asyncio.run(test())

    def test_grep_data_context(self):
        async def test():
            data = ["a", "b", "needle", "c", "d"]

            async def run(**extra):
                call = ToolCall(
                    function=ToolCallFunction(
                        name="grep",
                        arguments={"pattern": "needle", "data": data, **extra},
                    ),
                )
                return await execute_tool_call(call, self.session)

            assert await run(B=2) == ["a", "b", "needle"]
            assert await run(A=1) == ["needle", "c"]
            assert await run(A=1, B=1) == ["b", "needle", "c"]

        asyncio.run(test())


class TestRead(TestSessionBase):
    def test_read_success(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text("Hello, World!")

            call = ToolCall(
                function=ToolCallFunction(
                    name="read",
                    arguments={"path": "test.txt"},
                ),
            )
            result = await execute_tool_call(call, self.session)
            self.assertEqual(result, "Hello, World!")
            test_file.unlink()

        asyncio.run(test())

    def test_read_failures(self):
        async def test():
            self.permit(self.session.dbsession.cwd, 4)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text("content")

            call_not_found = ToolCall(
                function=ToolCallFunction(
                    name="read",
                    arguments={"path": "nonexistent.txt"},
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call_not_found, self.session)
            self.assertIn("not found", str(cm.exception).lower())

            self.session.set_permission(str(test_file), Permission(0))

            call_no_perm = ToolCall(
                function=ToolCallFunction(
                    name="read",
                    arguments={"path": "test.txt"},
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call_no_perm, self.session)
            self.assertIn("permission denied", str(cm.exception).lower())

            test_file.unlink()

        asyncio.run(test())


class TestWrite(TestSessionBase):
    def test_write_success(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_dir = Path(self.session.dbsession.cwd) / "subdir" / "nested"

            call = ToolCall(
                function=ToolCallFunction(
                    name="write",
                    arguments={"path": "test.txt", "content": "Hello, World!"},
                ),
            )
            await execute_tool_call(call, self.session)
            self.assertEqual(test_file.read_text(), "Hello, World!")

            call_nested = ToolCall(
                function=ToolCallFunction(
                    name="write",
                    arguments={
                        "path": "subdir/nested/test.txt",
                        "content": "Nested content",
                    },
                ),
            )
            await execute_tool_call(call_nested, self.session)
            self.assertTrue(test_dir.exists())
            self.assertEqual(
                (test_dir / "test.txt").read_text(), "Nested content"
            )

            test_file.unlink()
            (test_dir / "test.txt").unlink()
            test_dir.rmdir()
            test_dir.parent.rmdir()

        asyncio.run(test())

    def test_write_failures(self):
        async def test():
            call = ToolCall(
                function=ToolCallFunction(
                    name="write",
                    arguments={"path": "test.txt", "content": "content"},
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call, self.session)
            self.assertIn("permission denied", str(cm.exception).lower())

            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text("existing")

            self.session.set_permission(str(test_file), Permission(0))

            call_no_write = ToolCall(
                function=ToolCallFunction(
                    name="write",
                    arguments={"path": "test.txt", "content": "new"},
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call_no_write, self.session)
            self.assertIn("permission denied", str(cm.exception).lower())

            test_file.unlink()

        asyncio.run(test())

    def test_write_nested_permissions(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            dstdir = Path(self.session.dbsession.cwd) / "dstdir"
            dstdir.mkdir(exist_ok=True)
            self.session.set_permission(str(dstdir), Permission(0))

            call_denied = ToolCall(
                function=ToolCallFunction(
                    name="write",
                    arguments={
                        "path": "dstdir/subdir/file.txt",
                        "content": "content",
                    },
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call_denied, self.session)
            self.assertIn("permission denied", str(cm.exception).lower())

            self.session.set_permission(str(dstdir), Permission(7))

            await execute_tool_call(call_denied, self.session)
            self.assertTrue((dstdir / "subdir" / "file.txt").exists())

            shutil.rmtree(dstdir)

        asyncio.run(test())


    def test_write_rw_file_in_readonly_dir(self):
        """A rw file in a read-only dir writes without a permission
            request; a new file there requests on the file, not the
            dir.
        """
        async def test():
            sub = Path(self.session.dbsession.cwd) / "sub"
            sub.mkdir()
            self.addCleanup(shutil.rmtree, str(sub), True)
            self.session.set_permission(str(sub), Permission(4))
            requests = self.record_permission_requests()

            target = sub / "f.txt"
            target.write_text("old")
            self.session.set_permission(str(target), Permission(6))

            call = ToolCall(
                function=ToolCallFunction(
                    name="write",
                    arguments={"path": "sub/f.txt", "content": "new"},
                ),
            )
            await execute_tool_call(call, self.session)
            assert target.read_text() == "new"
            assert requests == [], requests

            call_new = ToolCall(
                function=ToolCallFunction(
                    name="write",
                    arguments={"path": "sub/g.txt", "content": "x"},
                ),
            )
            await execute_tool_call(call_new, self.session)
            assert (sub / "g.txt").read_text() == "x"
            assert len(requests) == 1, requests
            g_txt = str((sub / "g.txt").resolve())
            assert requests[0][0] == g_txt, requests

        asyncio.run(test())


class TestRm(TestSessionBase):
    def test_rm_success(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_dir = Path(self.session.dbsession.cwd) / "testdir"
            test_dir.mkdir(exist_ok=True)
            (test_dir / "file.txt").write_text("content")
            test_file.write_text("content")

            call_file = ToolCall(
                function=ToolCallFunction(
                    name="rm",
                    arguments={"path": "test.txt"},
                ),
            )
            await execute_tool_call(call_file, self.session)
            self.assertFalse(test_file.exists())

            call_dir = ToolCall(
                function=ToolCallFunction(
                    name="rm",
                    arguments={"path": "testdir", "r": True},
                ),
            )
            await execute_tool_call(call_dir, self.session)
            self.assertFalse(test_dir.exists())

        asyncio.run(test())

    def test_rm_failures(self):
        async def test():
            test_dir = Path(self.session.dbsession.cwd) / "testdir"
            test_dir.mkdir(exist_ok=True)
            (test_dir / "file.txt").write_text("content")

            call = ToolCall(
                function=ToolCallFunction(
                    name="rm",
                    arguments={"path": "testdir"},
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call, self.session)
            self.assertIn("permission denied", str(cm.exception).lower())

            self.session.set_permission(str(test_dir), Permission(7))
            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call, self.session)
            self.assertIn("not empty", str(cm.exception).lower())

            call_not_found = ToolCall(
                function=ToolCallFunction(
                    name="rm",
                    arguments={"path": "nonexistent"},
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call_not_found, self.session)
            self.assertIn("not found", str(cm.exception).lower())

            shutil.rmtree(test_dir)

        asyncio.run(test())


class TestMv(TestSessionBase):
    def test_mv_success(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_dir = Path(self.session.dbsession.cwd) / "testdir"
            test_dir.mkdir(exist_ok=True)

            test_file.write_text("content")

            call_move = ToolCall(
                function=ToolCallFunction(
                    name="mv",
                    arguments={"src": "test.txt", "dst": "testdir/test.txt"},
                ),
            )
            await execute_tool_call(call_move, self.session)
            self.assertFalse(test_file.exists())
            self.assertTrue((test_dir / "test.txt").exists())

            call_rename = ToolCall(
                function=ToolCallFunction(
                    name="mv",
                    arguments={
                        "src": "testdir/test.txt",
                        "dst": "testdir/renamed.txt",
                    },
                ),
            )
            await execute_tool_call(call_rename, self.session)
            self.assertFalse((test_dir / "test.txt").exists())
            self.assertTrue((test_dir / "renamed.txt").exists())

            (test_dir / "renamed.txt").unlink()
            test_dir.rmdir()

        asyncio.run(test())

    def test_mv_failures(self):
        async def test():
            call = ToolCall(
                function=ToolCallFunction(
                    name="mv",
                    arguments={"src": "test.txt", "dst": "new.txt"},
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call, self.session)
            self.assertIn("permission denied", str(cm.exception).lower())

            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text("content")

            dstdir = Path(self.session.dbsession.cwd) / "dstdir"
            dstdir.mkdir(exist_ok=True)
            self.session.set_permission(str(dstdir), Permission(0))

            call_dst_denied = ToolCall(
                function=ToolCallFunction(
                    name="mv",
                    arguments={"src": "test.txt", "dst": "dstdir/new.txt"},
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call_dst_denied, self.session)
            self.assertIn("permission denied", str(cm.exception).lower())

            call_not_found = ToolCall(
                function=ToolCallFunction(
                    name="mv",
                    arguments={"src": "nonexistent.txt", "dst": "new.txt"},
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call_not_found, self.session)
            self.assertIn("not found", str(cm.exception).lower())

            test_file.unlink()
            shutil.rmtree(dstdir)

        asyncio.run(test())


    def test_mv_existing_dst_permissions(self):
        """A rw dst file in a read-only dir accepts the move without
            a permission request; a write-denied dst blocks the move
            even when its parent is granted.
        """
        async def test():
            cwd = Path(self.session.dbsession.cwd)
            self.permit(cwd)
            sub = cwd / "sub"
            sub.mkdir()
            self.addCleanup(shutil.rmtree, str(sub), True)
            self.session.set_permission(str(sub), Permission(4))

            src = cwd / "src.txt"
            src.write_text("content")
            dst = sub / "dst.txt"
            dst.write_text("old")
            self.session.set_permission(str(dst), Permission(6))

            requests = self.record_permission_requests()
            call = ToolCall(
                function=ToolCallFunction(
                    name="mv",
                    arguments={"src": "src.txt", "dst": "sub/dst.txt"},
                ),
            )
            await execute_tool_call(call, self.session)
            assert not src.exists()
            assert dst.read_text() == "content"
            assert requests == [], requests

            self.session.set_permission_hook(None)
            self.session.set_permission(str(sub), Permission(7))
            denied = sub / "denied.txt"
            denied.write_text("old")
            self.session.set_permission(str(denied), Permission(0))
            src2 = cwd / "src2.txt"
            src2.write_text("content")
            self.addCleanup(src2.unlink)

            call_denied = ToolCall(
                function=ToolCallFunction(
                    name="mv",
                    arguments={"src": "src2.txt", "dst": "sub/denied.txt"},
                ),
            )
            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call_denied, self.session)
            assert "permission denied" in str(cm.exception).lower()
            assert denied.read_text() == "old"

        asyncio.run(test())


class TestCp(TestSessionBase):
    def test_cp_success(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_dir = Path(self.session.dbsession.cwd) / "srcdir"
            test_dir.mkdir(exist_ok=True)
            (test_dir / "file.txt").write_text("content")
            dstdir = Path(self.session.dbsession.cwd) / "dstdir"
            dstdir.mkdir(exist_ok=True)

            call_file = ToolCall(
                function=ToolCallFunction(
                    name="cp",
                    arguments={"src": "test.txt", "dst": "new.txt"},
                ),
            )

            test_file.write_text("original")
            await execute_tool_call(call_file, self.session)
            self.assertTrue(test_file.exists())
            self.assertTrue((Path(self.session.dbsession.cwd) / "new.txt").exists())
            self.assertEqual(test_file.read_text(), "original")

            dst_copy_dir = dstdir / "srcdir"
            if dst_copy_dir.exists():
                shutil.rmtree(dst_copy_dir)

            call_dir = ToolCall(
                function=ToolCallFunction(
                    name="cp",
                    arguments={"src": "srcdir", "dst": "dstdir/srcdir", "r": True},
                ),
            )
            await execute_tool_call(call_dir, self.session)
            self.assertTrue((dstdir / "srcdir" / "file.txt").exists())

            test_file.unlink()
            (Path(self.session.dbsession.cwd) / "new.txt").unlink()
            shutil.rmtree(dstdir)
            shutil.rmtree(test_dir)

        asyncio.run(test())

    def test_cp_failures(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_dir = Path(self.session.dbsession.cwd) / "testdir"
            test_dir.mkdir(exist_ok=True)
            (test_dir / "file.txt").write_text("content")

            call = ToolCall(
                function=ToolCallFunction(
                    name="cp",
                    arguments={"src": "testdir", "dst": "newdir"},
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call, self.session)
            self.assertIn("requires -r", str(cm.exception).lower())

            self.session.set_permission(str(test_dir), Permission(0))

            call_src_denied = ToolCall(
                function=ToolCallFunction(
                    name="cp",
                    arguments={"src": "testdir/file.txt", "dst": "new.txt"},
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call_src_denied, self.session)
            self.assertIn("permission denied", str(cm.exception).lower())

            self.session.set_permission(str(test_dir), Permission(7))

            dstdir = Path(self.session.dbsession.cwd) / "dstdir"
            dstdir.mkdir(exist_ok=True)
            self.session.set_permission(str(dstdir), Permission(0))

            call_dst_denied = ToolCall(
                function=ToolCallFunction(
                    name="cp",
                    arguments={"src": "testdir/file.txt", "dst": "dstdir/new.txt"},
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call_dst_denied, self.session)
            self.assertIn("permission denied", str(cm.exception).lower())

            call_not_found = ToolCall(
                function=ToolCallFunction(
                    name="cp",
                    arguments={"src": "nonexistent.txt", "dst": "new.txt"},
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call_not_found, self.session)
            self.assertIn("not found", str(cm.exception).lower())

            shutil.rmtree(test_dir)
            shutil.rmtree(dstdir)

        asyncio.run(test())


    def test_cp_existing_dst_permissions(self):
        """A rw dst file in a read-only dir accepts the copy without
            a permission request; a write-denied dst blocks the copy
            even when its parent is granted.
        """
        async def test():
            cwd = Path(self.session.dbsession.cwd)
            self.permit(cwd)
            sub = cwd / "sub"
            sub.mkdir()
            self.addCleanup(shutil.rmtree, str(sub), True)
            self.session.set_permission(str(sub), Permission(4))

            src = cwd / "src.txt"
            src.write_text("content")
            self.addCleanup(src.unlink)
            dst = sub / "dst.txt"
            dst.write_text("old")
            self.session.set_permission(str(dst), Permission(6))

            requests = self.record_permission_requests()
            call = ToolCall(
                function=ToolCallFunction(
                    name="cp",
                    arguments={"src": "src.txt", "dst": "sub/dst.txt"},
                ),
            )
            await execute_tool_call(call, self.session)
            assert dst.read_text() == "content"
            assert requests == [], requests

            self.session.set_permission_hook(None)
            self.session.set_permission(str(sub), Permission(7))
            denied = sub / "denied.txt"
            denied.write_text("old")
            self.session.set_permission(str(denied), Permission(0))

            call_denied = ToolCall(
                function=ToolCallFunction(
                    name="cp",
                    arguments={"src": "src.txt", "dst": "sub/denied.txt"},
                ),
            )
            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call_denied, self.session)
            assert "permission denied" in str(cm.exception).lower()
            assert denied.read_text() == "old"

        asyncio.run(test())


class TestLs(TestSessionBase):
    def test_ls_basic(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_dir = Path(self.session.dbsession.cwd) / "testdir"
            test_dir.mkdir(exist_ok=True)
            hidden_file = Path(self.session.dbsession.cwd) / ".hidden"

            test_file.write_text("content")
            hidden_file.write_text("hidden")

            call = ToolCall(
                function=ToolCallFunction(
                    name="ls",
                    arguments={"path": "."},
                ),
            )
            result = await execute_tool_call(call, self.session)
            self.assertIn("Listing ./", result)
            self.assertIn("./test.txt", result)
            self.assertIn("./testdir/", result)
            self.assertNotIn(".hidden", result)

            test_file.unlink()
            hidden_file.unlink()
            test_dir.rmdir()

        asyncio.run(test())

    def test_ls_flags(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text("content")

            call_l = ToolCall(
                function=ToolCallFunction(
                    name="ls",
                    arguments={"path": ".", "l": True},
                ),
            )
            result = await execute_tool_call(call_l, self.session)
            self.assertTrue(any("-rw" in line for line in result))
            self.assertTrue(any("test.txt" in line for line in result))

            call_a = ToolCall(
                function=ToolCallFunction(
                    name="ls",
                    arguments={"path": ".", "a": True},
                ),
            )
            result = await execute_tool_call(call_a, self.session)
            self.assertTrue(any("test.txt" in line for line in result))

            test_file.unlink()

        asyncio.run(test())

    def test_ls_recursive(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            nested_dir = Path(self.session.dbsession.cwd) / "dir1" / "dir2"
            nested_dir.mkdir(parents=True)
            (nested_dir / "file.txt").write_text("content")

            try:
                call = ToolCall(
                    function=ToolCallFunction(
                        name="ls",
                        arguments={"path": ".", "R": True},
                    ),
                )
                result = await execute_tool_call(call, self.session)

                assert result[0] == "Listing ./"
                for line in (
                    "./dir1/", "Listing ./dir1/", "./dir1/dir2/",
                    "Listing ./dir1/dir2/", "./dir1/dir2/file.txt",
                ):
                    assert result.count(line) == 1
                for i, line in enumerate(result):
                    if i > 0 and line.startswith("Listing "):
                        assert result[i - 1] == ""
            finally:
                shutil.rmtree(Path(self.session.dbsession.cwd) / "dir1")

        asyncio.run(test())

    def test_ls_pagination(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_dir = Path(self.session.dbsession.cwd) / "lstestdir"
            test_dir.mkdir()
            try:
                for i in range(10):
                    (test_dir / f"f{i:02d}.txt").write_text("content")

                async def page(offset, limit):
                    call = ToolCall(
                        function=ToolCallFunction(
                            name="ls",
                            arguments={
                                "path": "lstestdir", "offset": offset,
                                "limit": limit,
                            },
                        ),
                    )
                    return await execute_tool_call(call, self.session)

                first = await page(0, 3)
                tail = await page(8, 3)

                assert first == [
                    "Listing ./lstestdir/", "./lstestdir/f00.txt",
                    "./lstestdir/f01.txt",
                    PAGE_NOTICE_TEMPLATE.format(
                        unit="entries", start=0, end=2, next_offset=3,
                    ),
                ]
                assert tail == [
                    "./lstestdir/f07.txt", "./lstestdir/f08.txt",
                    "./lstestdir/f09.txt",
                ]
            finally:
                shutil.rmtree(test_dir)

        asyncio.run(test())

    def test_ls_recursive_bounded(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_dir = Path(self.session.dbsession.cwd) / "lstestdir"
            for i in range(LS_RECURSIVE_DIRS):
                sub = test_dir / f"dir{i:02d}"
                sub.mkdir(parents=True)
                for j in range(LS_RECURSIVE_FILES):
                    (sub / f"file{j:02d}.txt").write_text("content")

            try:
                call = ToolCall(
                    function=ToolCallFunction(
                        name="ls",
                        arguments={"path": "lstestdir", "R": True},
                    ),
                )
                result = await execute_tool_call(call, self.session)

                assert len(result) == DEFAULT_PAGE + 1
                assert PAGE_NOTICE_TEMPLATE.format(
                    unit="entries", start=0, end=DEFAULT_PAGE - 1,
                    next_offset=DEFAULT_PAGE,
                ) in result
            finally:
                shutil.rmtree(test_dir)

        asyncio.run(test())

    def test_ls_invalid_offset_limit(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            for bad in ({"limit": 0}, {"offset": -1}):
                call = ToolCall(
                    function=ToolCallFunction(
                        name="ls", arguments={"path": ".", **bad},
                    ),
                )
                with self.assertRaises(ToolExecutionError) as cm:
                    await execute_tool_call(call, self.session)
                assert "offset" in str(cm.exception).lower()

        asyncio.run(test())

    def test_ls_permissions(self):
        async def test():
            test_dir = Path(self.session.dbsession.cwd) / "testdir"
            test_dir.mkdir(exist_ok=True)
            self.session.set_permission(str(test_dir), Permission(0))

            call = ToolCall(
                function=ToolCallFunction(
                    name="ls",
                    arguments={"path": "testdir"},
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call, self.session)
            self.assertIn("permission denied", str(cm.exception).lower())

            test_dir.rmdir()

        asyncio.run(test())


class TestEdit(TestSessionBase):
    def test_edit_first_occurrence(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text("hello world hello world")

            call = ToolCall(
                function=ToolCallFunction(
                    name="edit",
                    arguments={
                        "path": "test.txt",
                        "old_string": "hello",
                        "new_string": "hi",
                    },
                ),
            )
            await execute_tool_call(call, self.session)
            self.assertEqual(test_file.read_text(), "hi world hello world")

            test_file.unlink()

        asyncio.run(test())

    def test_edit_all_occurrences(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text("hello world hello world")

            call = ToolCall(
                function=ToolCallFunction(
                    name="edit",
                    arguments={
                        "path": "test.txt",
                        "old_string": "hello",
                        "new_string": "hi",
                        "count": 0,
                    },
                ),
            )
            await execute_tool_call(call, self.session)
            self.assertEqual(test_file.read_text(), "hi world hi world")

            test_file.unlink()

        asyncio.run(test())

    def test_edit_skip_occurrences(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text("hello world hello world hello")

            call = ToolCall(
                function=ToolCallFunction(
                    name="edit",
                    arguments={
                        "path": "test.txt",
                        "old_string": "hello",
                        "new_string": "hi",
                        "skip": 1,
                    },
                ),
            )
            await execute_tool_call(call, self.session)
            self.assertEqual(test_file.read_text(), "hello world hi world hello")

            test_file.unlink()

        asyncio.run(test())

    def test_edit_specific_count(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text("hello hello hello hello")

            call = ToolCall(
                function=ToolCallFunction(
                    name="edit",
                    arguments={
                        "path": "test.txt",
                        "old_string": "hello",
                        "new_string": "hi",
                        "count": 2,
                    },
                ),
            )
            await execute_tool_call(call, self.session)
            self.assertEqual(test_file.read_text(), "hi hi hello hello")

            test_file.unlink()

        asyncio.run(test())

    def test_edit_failures(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text("content")

            call_not_found = ToolCall(
                function=ToolCallFunction(
                    name="edit",
                    arguments={
                        "path": "test.txt",
                        "old_string": "notfound",
                        "new_string": "new",
                    },
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call_not_found, self.session)
            self.assertIn("not found", str(cm.exception).lower())

            self.session.set_permission(str(test_file), Permission(0))
            call_no_write = ToolCall(
                function=ToolCallFunction(
                    name="edit",
                    arguments={
                        "path": "test.txt",
                        "old_string": "content",
                        "new_string": "new",
                    },
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call_no_write, self.session)
            self.assertIn("permission denied", str(cm.exception).lower())

            self.session.set_permission(str(test_file), Permission(2))
            call_no_read = ToolCall(
                function=ToolCallFunction(
                    name="edit",
                    arguments={
                        "path": "test.txt",
                        "old_string": "content",
                        "new_string": "new",
                    },
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call_no_read, self.session)
            self.assertIn("permission denied", str(cm.exception).lower())

            test_file.unlink()

        asyncio.run(test())


class TestAppend(TestSessionBase):
    def test_append_existing(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text("hello ")

            call = ToolCall(
                function=ToolCallFunction(
                    name="append",
                    arguments={
                        "path": "test.txt",
                        "content": "world",
                    },
                ),
            )
            await execute_tool_call(call, self.session)
            self.assertEqual(test_file.read_text(), "hello world")

            test_file.unlink()

        asyncio.run(test())

    def test_append_new_file(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"

            call = ToolCall(
                function=ToolCallFunction(
                    name="append",
                    arguments={
                        "path": "test.txt",
                        "content": "hello world",
                    },
                ),
            )
            await execute_tool_call(call, self.session)
            self.assertEqual(test_file.read_text(), "hello world")

            test_file.unlink()

        asyncio.run(test())

    def test_append_failures(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_file = Path(self.session.dbsession.cwd) / "test.txt"
            test_file.write_text("content")

            self.session.set_permission(str(test_file), Permission(0))

            call = ToolCall(
                function=ToolCallFunction(
                    name="append",
                    arguments={
                        "path": "test.txt",
                        "content": "more",
                    },
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call, self.session)
            self.assertIn("permission denied", str(cm.exception).lower())

            self.session.set_permission(str(test_file), Permission(7))

            subdir = Path(self.session.dbsession.cwd) / "subdir"
            subdir.mkdir()
            self.session.set_permission(str(subdir), Permission(0))

            call_denied = ToolCall(
                function=ToolCallFunction(
                    name="append",
                    arguments={
                        "path": "subdir/new.txt",
                        "content": "content",
                    },
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call_denied, self.session)
            self.assertIn("permission denied", str(cm.exception).lower())

            test_file.unlink()
            shutil.rmtree(subdir)

        asyncio.run(test())


    def test_append_rw_file_in_readonly_dir(self):
        """A rw file in a read-only dir appends without a permission
            request.
        """
        async def test():
            sub = Path(self.session.dbsession.cwd) / "sub"
            sub.mkdir()
            self.addCleanup(shutil.rmtree, str(sub), True)
            self.session.set_permission(str(sub), Permission(4))
            requests = self.record_permission_requests()

            target = sub / "f.txt"
            target.write_text("hello ")
            self.session.set_permission(str(target), Permission(6))

            call = ToolCall(
                function=ToolCallFunction(
                    name="append",
                    arguments={"path": "sub/f.txt", "content": "world"},
                ),
            )
            await execute_tool_call(call, self.session)
            assert target.read_text() == "hello world"
            assert requests == [], requests

        asyncio.run(test())


class TestFind(TestSessionBase):
    def tearDown(self):
        super().tearDown()
        for name in ("cycdir", "symdir"):
            shutil.rmtree(Path.cwd() / name, ignore_errors=True)

    def test_find_all(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_dir = Path(self.session.dbsession.cwd) / "testdir"
            test_dir.mkdir()
            (test_dir / "file1.txt").write_text("content")
            (test_dir / "file2.txt").write_text("content")

            call = ToolCall(
                function=ToolCallFunction(
                    name="find",
                    arguments={"path": "testdir"},
                ),
            )
            result = await execute_tool_call(call, self.session)
            self.assertIn("file1.txt", result)
            self.assertIn("file2.txt", result)

            shutil.rmtree(test_dir)

        asyncio.run(test())

    def test_find_name_pattern(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_dir = Path(self.session.dbsession.cwd) / "testdir"
            test_dir.mkdir()
            (test_dir / "file1.txt").write_text("content")
            (test_dir / "file2.md").write_text("content")
            (test_dir / "file3.txt").write_text("content")

            call = ToolCall(
                function=ToolCallFunction(
                    name="find",
                    arguments={
                        "path": "testdir",
                        "name": "*.txt",
                    },
                ),
            )
            result = await execute_tool_call(call, self.session)
            self.assertIn("file1.txt", result)
            self.assertIn("file3.txt", result)
            self.assertNotIn("file2.md", result)

            shutil.rmtree(test_dir)

        asyncio.run(test())

    def test_find_type_filter(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_dir = Path(self.session.dbsession.cwd) / "testdir"
            test_dir.mkdir()
            (test_dir / "file.txt").write_text("content")
            (test_dir / "subdir").mkdir()

            call_files = ToolCall(
                function=ToolCallFunction(
                    name="find",
                    arguments={
                        "path": "testdir",
                        "type": "f",
                    },
                ),
            )
            result = await execute_tool_call(call_files, self.session)
            self.assertIn("file.txt", result)
            self.assertNotIn("subdir", result)

            call_dirs = ToolCall(
                function=ToolCallFunction(
                    name="find",
                    arguments={
                        "path": "testdir",
                        "type": "d",
                    },
                ),
            )
            result = await execute_tool_call(call_dirs, self.session)
            self.assertIn("subdir", result)
            self.assertNotIn("file.txt", result)

            shutil.rmtree(test_dir)

        asyncio.run(test())

    def test_find_depth_filter(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_dir = Path(self.session.dbsession.cwd) / "testdir"
            test_dir.mkdir()
            (test_dir / "file1.txt").write_text("content")
            (test_dir / "subdir").mkdir()
            (test_dir / "subdir" / "file2.txt").write_text("content")

            call_mindepth = ToolCall(
                function=ToolCallFunction(
                    name="find",
                    arguments={
                        "path": "testdir",
                        "mindepth": 1,
                    },
                ),
            )
            result = await execute_tool_call(call_mindepth, self.session)
            self.assertIn("file1.txt", result)
            self.assertIn("subdir", result)
            self.assertIn("subdir/file2.txt", result)

            call_maxdepth = ToolCall(
                function=ToolCallFunction(
                    name="find",
                    arguments={
                        "path": "testdir",
                        "maxdepth": 1,
                    },
                ),
            )
            result = await execute_tool_call(call_maxdepth, self.session)
            self.assertIn("file1.txt", result)
            self.assertIn("subdir", result)
            self.assertNotIn("subdir/file2.txt", result)

            shutil.rmtree(test_dir)

        asyncio.run(test())

    def test_find_permissions(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_dir = Path(self.session.dbsession.cwd) / "testdir"
            test_dir.mkdir()
            (test_dir / "file.txt").write_text("content")

            self.session.set_permission(str(test_dir), Permission(0))

            call = ToolCall(
                function=ToolCallFunction(
                    name="find",
                    arguments={"path": "testdir"},
                ),
            )

            with self.assertRaises(ToolExecutionError) as cm:
                await execute_tool_call(call, self.session)
            self.assertIn("permission denied", str(cm.exception).lower())

            self.session.set_permission(str(test_dir), Permission(7))

            subdir = test_dir / "subdir"
            subdir.mkdir()
            (subdir / "file.txt").write_text("content")
            self.session.set_permission(str(subdir), Permission(0))

            call = ToolCall(
                function=ToolCallFunction(
                    name="find",
                    arguments={"path": "testdir"},
                ),
            )
            result = await execute_tool_call(call, self.session)
            self.assertIn("file.txt", result)
            self.assertNotIn("subdir", result)
            self.assertNotIn("subdir/file.txt", result)

            shutil.rmtree(test_dir)

        asyncio.run(test())

    def test_find_symlink_cycle(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            cyc_dir = Path(self.session.dbsession.cwd) / "cycdir"
            cyc_dir.mkdir()
            (cyc_dir / "loop").symlink_to(cyc_dir)

            call = ToolCall(
                function=ToolCallFunction(
                    name="find",
                    arguments={"path": "cycdir"},
                ),
            )
            result = await execute_tool_call(call, self.session)
            assert result == ["loop"]

        asyncio.run(test())

    def test_find_symlinks(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            sym_dir = Path(self.session.dbsession.cwd) / "symdir"
            sym_dir.mkdir()
            (sym_dir / "file.txt").write_text("content")
            (sym_dir / "subdir").mkdir()
            (sym_dir / "subdir" / "inner.txt").write_text("content")
            (sym_dir / "link_file").symlink_to(sym_dir / "file.txt")
            (sym_dir / "link_dir").symlink_to(sym_dir / "subdir")
            (sym_dir / "broken").symlink_to(sym_dir / "missing")

            call_links = ToolCall(
                function=ToolCallFunction(
                    name="find",
                    arguments={"path": "symdir", "type": "l"},
                ),
            )
            result = await execute_tool_call(call_links, self.session)
            assert sorted(result) == [
                "broken", "link_dir", "link_file",
            ]

            call_files = ToolCall(
                function=ToolCallFunction(
                    name="find",
                    arguments={"path": "symdir", "type": "f"},
                ),
            )
            result = await execute_tool_call(call_files, self.session)
            assert sorted(result) == ["file.txt", "subdir/inner.txt"]

            call_dirs = ToolCall(
                function=ToolCallFunction(
                    name="find",
                    arguments={"path": "symdir", "type": "d"},
                ),
            )
            result = await execute_tool_call(call_dirs, self.session)
            assert sorted(result) == ["subdir"]

            call_all = ToolCall(
                function=ToolCallFunction(
                    name="find",
                    arguments={"path": "symdir"},
                ),
            )
            result = await execute_tool_call(call_all, self.session)
            assert sorted(result) == [
                "broken", "file.txt", "link_dir", "link_file",
                "subdir", "subdir/inner.txt",
            ]

        asyncio.run(test())

    def test_find_pagination(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_dir = Path(self.session.dbsession.cwd) / "findtestdir"
            test_dir.mkdir()
            try:
                for i in range(10):
                    (test_dir / f"file{i:02d}.txt").write_text("content")

                async def page(offset, limit):
                    call = ToolCall(
                        function=ToolCallFunction(
                            name="find",
                            arguments={
                                "path": "findtestdir", "offset": offset,
                                "limit": limit,
                            },
                        ),
                    )
                    return await execute_tool_call(call, self.session)

                first = await page(0, 3)
                tail = await page(9, 3)

                assert first == [
                    "file00.txt", "file01.txt", "file02.txt",
                    PAGE_NOTICE_TEMPLATE.format(
                        unit="entries", start=0, end=2, next_offset=3,
                    ),
                ]
                assert tail == ["file09.txt"]
            finally:
                shutil.rmtree(test_dir)

        asyncio.run(test())

    def test_find_bounded(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            test_dir = Path(self.session.dbsession.cwd) / "findtestdir"
            for i in range(LS_RECURSIVE_DIRS):
                sub = test_dir / f"dir{i:02d}"
                sub.mkdir(parents=True)
                for j in range(LS_RECURSIVE_FILES):
                    (sub / f"file{j:02d}.txt").write_text("content")

            try:
                call = ToolCall(
                    function=ToolCallFunction(
                        name="find", arguments={"path": "findtestdir"},
                    ),
                )
                result = await execute_tool_call(call, self.session)

                assert len(result) == DEFAULT_PAGE + 1
                assert PAGE_NOTICE_TEMPLATE.format(
                    unit="entries", start=0, end=DEFAULT_PAGE - 1,
                    next_offset=DEFAULT_PAGE,
                ) in result
            finally:
                shutil.rmtree(test_dir)

        asyncio.run(test())

    def test_find_invalid_offset_limit(self):
        async def test():
            self.permit(self.session.dbsession.cwd)

            for bad in ({"limit": 0}, {"offset": -1}):
                call = ToolCall(
                    function=ToolCallFunction(
                        name="find", arguments={"path": ".", **bad},
                    ),
                )
                with self.assertRaises(ToolExecutionError) as cm:
                    await execute_tool_call(call, self.session)
                assert "offset" in str(cm.exception).lower()

        asyncio.run(test())


if __name__ == "__main__":
    unittest.main()
