"""
Tests for python tool.
"""

from __future__ import annotations
from multiprocessing import Process, Queue
from pathlib import Path
from hola.errors import VerificationException, PermissionDeniedError
from hola.permissions import Permission
from hola.tools.core import get_tool
from hola.session.session import Session
from hola.tools.python import (
    _describe_exitcode, _receive, _stop, _verify_blacklist,
    DEFAULT_ALLOWED_MODULES, python,
)
from hola.tools.paging import MAX_OUTPUT_CHARS
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
import unittest


def _sigterm_ignoring_child(ready: Queue, sleep_seconds: float) -> None:
    """Ignore SIGTERM, announce readiness on `ready`, then sleep until
        killed. Used as a `Process` target to exercise the kill path.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    ready.put('ready')
    time.sleep(sleep_seconds)


class TestPythonTool(unittest.TestCase):
    """Comprehensive tests for the python execution tool."""
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def test_python_tool_schema(self):
        tool_def = get_tool("python")
        assert tool_def is not None, "python tool should be registered"

        schema = tool_def.parameters
        assert schema["type"] == "object", schema

        props = schema["properties"]
        assert "code" in props, props
        assert "timeout" in props, props
        assert "session" not in props, props

        assert "code" in schema["required"], schema["required"]
        assert "timeout" not in schema["required"], schema["required"]
        assert "session" not in schema["required"], schema["required"]

        assert props["code"]["type"] == "string", (props["code"]["type"], "string")
        assert props["timeout"]["type"] == "integer", (
            props["timeout"]["type"], "integer"
        )
        assert props["timeout"].get("default") == 5, props["timeout"].get("default")

        assert not any(
            key.startswith("__") or key == "return" for key in props
        ), props

    def test_safe_code_passes_blacklist(self):
        _verify_blacklist("x = 1 + 2")
        _verify_blacklist("print('hello')")
        _verify_blacklist("for i in range(10):\n    pass")
        _verify_blacklist("def foo():\n    return 42")
        _verify_blacklist("class M: pass\nm = M()\nm.abc = 123")
        _verify_blacklist("s = str()\nprint(s.__str__())")
        _verify_blacklist("s = str()\nprint(s.__len__())")
        _verify_blacklist("s = str()\nprint(s.__repr__())")
        _verify_blacklist("obj = object()\nprint(obj.__dict__)")
        _verify_blacklist("def f(): pass\nprint(f.__name__)")
        _verify_blacklist("type('str') is str")

    def test_syntax_error(self):
        with self.assertRaises(VerificationException) as e:
            _verify_blacklist("x = 1 +")
        assert "Syntax error" in str(e.exception), e.exception

    def test_ast_nodes_blocked(self):
        test_cases = [
            "del x",
            "del x, y",
            "def foo():\n    nonlocal x",
            "def foo():\n    global x",
        ]
        for code in test_cases:
            with self.assertRaises(VerificationException) as e:
                _verify_blacklist(code)
            assert "Blacklisted AST node" in str(e.exception), e.exception

    def test_dangerous_code_blocked(self):
        test_cases = [
            ("exec('x = 1')", "exec"),
            ("eval('1 + 1')", "eval"),
            ("compile('x = 1', '<string>', 'exec')", "compile"),
            ("open('file.txt')", "open"),
            ("getattr(obj, 'attr')", "getattr"),
            ("setattr(obj, 'attr', 1)", "setattr"),
            ("delattr(obj, 'attr')", "delattr"),
            ("exit()", "exit"),
            ("quit()", "quit"),
            ("s=object(); s.__getattribute__('abc')", "__getattribute__"),
            ("s=object(); s.__getattr__('x')", "__getattr__"),
            ("s=object(); s.__setattr__('x', 1)", "__setattr__"),
            ("s=object(); s.__delattr__('x')", "__delattr__"),
            ("def f(): pass; f.__globals__", "__globals__"),
            ("object().__class__.__subclasses__()", "__subclasses__"),
            ("type().__bases__", "__bases__"),
            ("type().__mro__", "__mro__"),
            ("def f(): pass; f.__code__", "__code__"),
            ("import json\njson.__builtins__['open']('test.txt', 'w')",
             "__builtins__"),
            ("""
for cls in ().__class__.__bases__[0].__subclasses__():
    # Find a class defined in the 'os' module
    if cls.__name__ == '_wrap_close':
        # Access the 'os' module's dictionary via the function's globals
        os_globals = cls.__init__.__globals__

        # We now have full access to the 'os' module
        os_globals['system']('echo "Sandbox escaped via os.system!"')
        break""", "__subclasses__"),
        ]
        for code, func_name in test_cases:
            with self.assertRaises(VerificationException, msg=code) as e:
                _verify_blacklist(code)
            assert (
                "Blacklisted" in str(e.exception)
                or "not in allowlist" in str(e.exception)
            ), str(e.exception)
            assert func_name in str(e.exception), str(e.exception)

    def test_default_allowed_modules_defined(self):
        assert isinstance(DEFAULT_ALLOWED_MODULES, list), DEFAULT_ALLOWED_MODULES
        assert len(DEFAULT_ALLOWED_MODULES) > 0, DEFAULT_ALLOWED_MODULES
        assert 'math' in DEFAULT_ALLOWED_MODULES, DEFAULT_ALLOWED_MODULES
        assert 'json' in DEFAULT_ALLOWED_MODULES, DEFAULT_ALLOWED_MODULES
        assert 'hashlib' in DEFAULT_ALLOWED_MODULES, DEFAULT_ALLOWED_MODULES

    def test_allowed_modules(self):
        test_cases = [
            ("import math\nprint(math.sqrt(16))", "4.0"),
            ("import json\nprint(json.dumps({'key': 'value'}))", '"key"'),
            ("import re\nprint(re.sub(r'hello', 'world', 'hello there'))",
             "world there"),
            ("import hashlib\n"
             "print(hashlib.sha256(b'x').hexdigest())",
             "2d711642b726b04401627ca9fbac32f5c"
             "8530fb1903cc4db02258717921a4881"),
        ]
        for code, expected in test_cases:
            result = python(code, timeout=5)
            assert expected in result[0], (expected, result)

    def test_forbidden_modules(self):
        test_cases = [
            "import os",
            "import os.path",
        ]
        for code in test_cases:
            with self.assertRaises(VerificationException) as e:
                python(code, timeout=5)
            assert "not in allowlist" in str(e.exception), str(e.exception)

    def test_fast_code_completes(self):
        result = python("x = 1 + 1\nprint(x)", timeout=5)
        assert "2" in result[0], result

    def test_output_capped(self):
        huge = "print('x' * " + str(MAX_OUTPUT_CHARS * 2) + ")"
        result = python(huge, timeout=5)
        assert len(result[0]) < MAX_OUTPUT_CHARS * 2, len(result[0])
        assert "characters truncated" in result[0], result[0]

        result = python("print('short')", timeout=5)
        assert "truncated" not in result[0], result[0]

    def test_infinite_loop_times_out(self):
        with self.assertRaises(TimeoutError) as e:
            python("while True:\n    pass", timeout=2)
        assert "timeout" in str(e.exception).lower(), str(e.exception).lower()

    def test_nested_loops_times_out(self):
        with self.assertRaises(TimeoutError):
            python(
                "from time import sleep\nfor i in range(1000):\n    sleep(1)",
                timeout=1
            )

    def test_dead_child_does_not_spin_forever(self):
        """A child that dies without reporting must not hang the drain.
            User code cannot do this itself: the AST blacklist and the
            module allowlist both block `os._exit`, so `_receive` is
            driven directly against a real subprocess that hard-exits.
            The child is forked before the watchdog starts, because
            forking a multi-threaded process can deadlock the child.
        """
        outcome: dict[str, object] = {}
        queue = Queue()
        process = Process(target=os._exit, args=(1,))
        process.start()
        try:
            def drain():
                outcome['result'] = _receive(queue, process, 2)

            watcher = threading.Thread(target=drain, daemon=True)
            watcher.start()
            watcher.join(5)
            assert not watcher.is_alive(), "_receive never returned"
            assert outcome.get('result') is None, outcome
        finally:
            if process.is_alive():
                process.kill()
            process.join(1)
            process.close()

    @unittest.skipIf(sys.platform == 'win32', 'POSIX-only check')
    def test_stop_reaps_killed_child(self):
        """A child that survives terminate must still be reaped after
            the kill, so the timeout path leaves no zombie behind.
        """
        ready: Queue = Queue()
        process = Process(target=_sigterm_ignoring_child, args=(ready, 5.0))
        process.start()
        try:
            assert ready.get(timeout=5) == 'ready'
            _stop(process)
            with self.assertRaises(ProcessLookupError):
                os.kill(process.pid, 0)
        finally:
            if process.is_alive():
                process.kill()
            process.join(1)
            process.close()

    def test_describe_exitcode(self):
        assert _describe_exitcode(None) == 'exit status unknown'
        assert _describe_exitcode(0) == 'exited with code 0'
        assert _describe_exitcode(1) == 'exited with code 1'
        assert (
            _describe_exitcode(-signal.Signals.SIGTERM.value)
            == 'killed by SIGTERM'
        )
        assert _describe_exitcode(-9999) == 'killed by signal 9999'

    def test_basic_operations(self):
        test_cases = [
            ("print(2 + 2)", "4"),
            ("print('hello' + ' world')", "hello world"),
            ("print([1, 2, 3] * 2)", "[1, 2, 3, 1, 2, 3]"),
            ("print({'a': 1, 'b': 2}.get('a'))", "1"),
        ]
        for code, expected in test_cases:
            result = python(code, timeout=5)
            assert expected in result[0], (expected, result)

    def test_functions_and_classes(self):
        test_cases = [
            ("def add(x, y):\n    return x + y\nprint(add(3, 4))", "7"),
            ("class Counter:\n    def __init__(self):\n        self.x = 0\n"
             "c = Counter()\nprint(c.x)", "0"),
            ("f = lambda x: x * 2\nprint(f(5))", "10"),
        ]
        for code, expected in test_cases:
            result = python(code, timeout=5)
            assert expected in result[0], (expected, result)

    def test_advanced_features(self):
        result = python("print([x*2 for x in range(5)])", timeout=5)
        assert "[0, 2, 4, 6, 8]" in result[0], result

        result = python(
            "try:\n    1/0\nexcept ZeroDivisionError:\n    print('caught')",
            timeout=5
        )
        assert "caught" in result[0], result

        result = python("print('line1')\nprint('line2')", timeout=5)
        assert "line1" in result[0], result
        assert "line2" in result[0], result

        result = python("", timeout=5)
        assert result[0].strip() == "", result

    def test_runtime_errors(self):
        test_cases = [
            ("1/0", "division by zero"),
            ("print(undefined_variable)", "undefined_variable"),
            ("print(1 + 'a')", "unsupported operand type"),
        ]
        for code, expected in test_cases:
            with self.assertRaises(VerificationException) as e:
                python(code, timeout=5)
            assert "Execution error" in str(e.exception), str(cm.expected)
            assert expected in str(e.exception), str(cm.expected)

    def test_import_errors(self):
        with self.assertRaises(VerificationException) as e:
            python("import nonexistent_module", timeout=5)
        assert "Execution error" in str(e.exception), str(cm.expected)

    def test_file_operations_without_permission_denied(self):
        session = Session("test_session_python", portable=True)
        session.dbsession.cwd = "/some/other/path"

        test_file = self.temp_dir / "test.txt"
        test_file.write_text("hello")

        with self.assertRaises(VerificationException) as e:
            python(f"open('{test_file}', 'r')", timeout=5, session=session)
        assert "Execution error" in str(e.exception), str(e.exception)

        test_file.unlink()
        with self.assertRaises(VerificationException) as e:
            python(f"open('{test_file}', 'w')", timeout=5, session=session)
        assert "Execution error" in str(e.exception), str(e.exception)

    def test_file_operations_with_permission_succeed(self):
        session = Session("test_session_python", portable=True)
        session.dbsession.cwd = str(self.temp_dir)

        test_file = self.temp_dir / "test.txt"
        test_file.write_text("hello")
        session.set_permission(str(test_file), Permission(4))

        result = python(
            f"print(open('{test_file}', 'r').read())", timeout=5,
            session=session
        )
        assert "hello" in result[0], result

        session.set_permission(str(test_file.parent), Permission(7))
        session.set_permission(str(test_file), Permission(7))
        python(f"open('{test_file}', 'w').write('world')", timeout=5,
                session=session)
        assert "world" == test_file.read_text(), test_file.read_text()

    def test_dotdot_traversal_denied(self):
        """`..` in an open() path cannot borrow a sibling's permissions."""
        session = Session("test_session_python_traversal", portable=True)
        session.dbsession.cwd = str(self.temp_dir)
        subdir = self.temp_dir / "subdir"
        subdir.mkdir()
        (subdir / "ok.txt").write_text("ok")
        (self.temp_dir / "secret.txt").write_text("secret")
        session.set_permission(str(self.temp_dir), Permission(0))
        session.set_permission(str(subdir), Permission(7))

        traversal = f"{subdir}/../secret.txt"
        for mode in ("r", "w"):
            with self.assertRaises(VerificationException) as e:
                python(
                    f"open('{traversal}', '{mode}')", timeout=5, session=session
                )
            assert "Execution error" in str(e.exception), str(e.exception)

        result = python(
            f"print(open('{subdir / 'ok.txt'}', 'r').read())", timeout=5,
            session=session
        )
        assert "ok" in result[0], result

    @unittest.skipIf(sys.platform == 'win32', 'POSIX-only check')
    def test_symlink_traversal_denied(self):
        """A symlink under a granted dir cannot reach an ungranted file."""
        session = Session("test_session_python_symlink", portable=True)
        session.dbsession.cwd = str(self.temp_dir)
        subdir = self.temp_dir / "subdir"
        subdir.mkdir()
        (subdir / "ok.txt").write_text("ok")
        (self.temp_dir / "secret.txt").write_text("secret")
        session.set_permission(str(self.temp_dir), Permission(0))
        session.set_permission(str(subdir), Permission(7))
        os.symlink(self.temp_dir / "secret.txt", subdir / "link")

        for mode in ("r", "w"):
            with self.assertRaises(VerificationException) as e:
                python(
                    f"open('{subdir / 'link'}', '{mode}')", timeout=5,
                    session=session
                )
            assert "Execution error" in str(e.exception), str(e.exception)

        result = python(
            f"print(open('{subdir / 'ok.txt'}', 'r').read())", timeout=5,
            session=session
        )
        assert "ok" in result[0], result


if __name__ == "__main__":
    unittest.main()
