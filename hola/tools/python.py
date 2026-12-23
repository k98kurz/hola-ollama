"""
Sandboxed Python code execution tool with permission system integration.
"""

from __future__ import annotations
from io import StringIO
from multiprocessing import Process, Queue
from queue import Empty
from signal import Signals
from time import monotonic
from typing import Any
from hola.errors import PermissionDeniedError, VerificationException
from hola.tools.core import tool
from hola.tools.paging import MAX_OUTPUT_CHARS, truncate_text
from hola.types import SessionProtocol
import ast
import builtins
import os
import sys


# How often the parent re-checks for a result while the child runs, and
# how long it keeps looking once the child is gone for its payload to
# finish travelling the pipe.
DRAIN_POLL_SECONDS = 0.05
DRAIN_GRACE_SECONDS = 0.5
TERMINATE_GRACE_SECONDS = 0.1


DEFAULT_ALLOWED_MODULES = [
    # stdlib
    'collections',
    'dataclasses',
    'datetime',
    'decimal',
    'fractions',
    'hashlib',
    'itertools',
    'json',
    'math',
    'random',
    're',
    'statistics',
    'struct',
    'time',
    # 3rd party libs
    'autodox',
    'flying_state_machines',
    'matplotlib',
    'numpy',
    'packify',
    'pandas',
]


AST_BLACKLIST = [
    ast.Del,
    ast.Delete,
    ast.Nonlocal,
    ast.Global,
]


METHOD_CALL_BLACKLIST = [
    '__getattribute__',
    '__getattr__',
    '__setattr__',
    '__delattr__',
]


ATTRIBUTE_BLACKLIST = [
    '__builtins__',
    '__globals__',
    '__class__',
    '__subclasses__',
    '__bases__',
    '__mro__',
    '__code__',
]


FUNCTION_BLACKLIST = [
    'exec',
    'eval',
    'compile',
    '__import__',
    '__getattr__',
    '__getattribute__',
    'open',
    'getattr',
    'setattr',
    'delattr',
    'exit',
    'quit',
]

OUTPUT_NOTICE_TEMPLATE = (
    "… [{dropped} characters truncated; print less, or write the output "
    "to a file and read it back with the `read` tool]"
)


def _verify_blacklist(code: str, allow_open: bool = False) -> None:
    """Verify `code` does not violate the AST blacklist. Raises
        `VerificationException` if blacklisted constructs are found.
        The `allow_open` flag permits `open` calls when `True`.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise VerificationException(f"Syntax error in code: {e}")

    for node in ast.walk(tree):
        if type(node) in AST_BLACKLIST:
            raise VerificationException(
                f"Blacklisted AST node: {type(node).__name__}"
            )

        if isinstance(node, ast.Name):
            func_name = node.id
            if func_name in FUNCTION_BLACKLIST:
                if not (allow_open and func_name == 'open'):
                    raise VerificationException(
                        f"Blacklisted function name: {func_name}"
                    )

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            func_name = node.func.id
            if func_name in FUNCTION_BLACKLIST:
                if not (allow_open and func_name == 'open'):
                    raise VerificationException(
                        f"Blacklisted function call: {func_name}"
                    )

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in METHOD_CALL_BLACKLIST:
                raise VerificationException(
                    f"Blacklisted method call: {node.func.attr}"
                )

        if isinstance(node, ast.Attribute):
            if node.attr in ATTRIBUTE_BLACKLIST:
                raise VerificationException(
                    f"Blacklisted attribute: {node.attr}"
                )


class _RestrictedImport:
    """Wraps `__import__` to enforce a module allowlist. Raises
        `ImportError` for modules not in the allowlist, including
        submodules.
    """

    def __init__(self, allowed_modules: list[str]) -> None:
        self.allowed_modules = allowed_modules
        self.original_import = builtins.__import__

    def __call__(
            self, name: str, globals: dict | None = None,
            locals: dict | None = None, fromlist: tuple = (),
            level: int = 0
        ) -> Any:
        if name in self.allowed_modules:
            return self.original_import(
                name, globals, locals, fromlist, level
            )

        for module in self.allowed_modules:
            if name.startswith(f"{module}."):
                return self.original_import(
                    name, globals, locals, fromlist, level
                )

        raise ImportError(
            f"Module '{name}' not in allowlist. Allowed modules: "
            f"{self.allowed_modules}"
        )


def _execute(
        code: str,
        allowed_modules: list[str],
        queue: Queue,
        restricted_open = None,
    ) -> None:
    """Execute `code` with restricted environment and write results
        to `queue`. Intended to be used in a subprocess, but this
        does not spawn a subprocess itself.
    """
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = StringIO()
    sys.stderr = StringIO()

    restricted_globals = {
        '__builtins__': {
            '__import__': _RestrictedImport(allowed_modules),
            '__build_class__': __build_class__,
            '__name__': '__main__',
            'print': print,
            'len': len,
            'range': range,
            'str': str,
            'int': int,
            'float': float,
            'bool': bool,
            'list': list,
            'dict': dict,
            'tuple': tuple,
            'set': set,
            'sum': sum,
            'min': min,
            'max': max,
            'abs': abs,
            'round': round,
            'sorted': sorted,
            'enumerate': enumerate,
            'zip': zip,
            'isinstance': isinstance,
            'type': type,
            'Exception': Exception,
            'BaseException': BaseException,
            'ValueError': ValueError,
            'TypeError': TypeError,
            'ZeroDivisionError': ZeroDivisionError,
            'NameError': NameError,
            'IndexError': IndexError,
            'KeyError': KeyError,
            'AttributeError': AttributeError,
            'RuntimeError': RuntimeError,
        },
    }
    if restricted_open:
        restricted_globals['__builtins__']['open'] = restricted_open

    try:
        exec(code, restricted_globals)
        stdout_val = sys.stdout.getvalue()
        stderr_val = sys.stderr.getvalue()
        queue.put({'success': True, 'stdout': stdout_val, 'stderr': stderr_val})
    except Exception as e:
        queue.put({'success': False, 'error': str(e)})
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr


class _RestrictedOpenFunc:
    """Permission-aware wrapper for `open()` that checks session
        permissions before allowing file operations.
    """
    def __init__(self, sess: SessionProtocol) -> None:
        self.sess = sess
        self.original_open = builtins.open

    def __call__(
            self, file: str | os.PathLike, mode: str = 'r',
            *args: Any, **kwargs: Any
        ) -> Any:
        path_str = os.path.realpath(file)
        perm = self.sess.resolve_permission(path_str)

        required_read = 'r' in mode or '+' in mode
        required_write = 'w' in mode or 'a' in mode or '+' in mode or 'x' in mode

        if required_read and not perm.read:
            raise PermissionDeniedError(
                f"Read permission denied for {path_str}"
            )

        if required_write and not perm.write:
            raise PermissionDeniedError(
                f"Write permission denied for {path_str}"
            )

        return self.original_open(path_str, mode, *args, **kwargs)


def _receive(queue: Queue, process: Process, timeout: int) -> dict | None:
    """Pull the child's result off `queue` while it runs, returning None
        if nothing arrives in time. The wait and the drain must overlap:
        a child producing more than the pipe buffer holds blocks in its
        own queue feeder until the parent reads, so joining before
        draining deadlocks both sides. Once the child is gone the
        deadline is latched `DRAIN_GRACE_SECONDS` out, giving an
        in-flight payload time to arrive without letting a child that
        died without reporting spin forever.
    """
    deadline = monotonic() + timeout
    grace: float | None = None
    while True:
        remaining = (grace if grace is not None else deadline) - monotonic()
        if remaining <= 0:
            return None
        try:
            return queue.get(timeout=min(remaining, DRAIN_POLL_SECONDS))
        except Empty:
            if grace is None and not process.is_alive():
                grace = monotonic() + DRAIN_GRACE_SECONDS


def _stop(process: Process) -> None:
    """Stop `process`, escalating from terminate to kill, joining
        after the kill so the child is reaped and no zombie is left
        behind.
    """
    process.terminate()
    process.join(TERMINATE_GRACE_SECONDS)
    if process.is_alive():
        process.kill()
        process.join(TERMINATE_GRACE_SECONDS)


def _describe_exitcode(exitcode: int | None) -> str:
    """Describe a child process's exit status for error messages."""
    if exitcode is None:
        return 'exit status unknown'
    if exitcode < 0:
        try:
            return f'killed by {Signals(-exitcode).name}'
        except ValueError:
            return f'killed by signal {-exitcode}'
    return f'exited with code {exitcode}'


def _execute_with_timeout(
        code: str, timeout: int, allowed_modules: list[str], restricted_open=None
    ) -> tuple[str, str]:
    """Execute `code` with timeout using multiprocessing and
        permission-aware file operations via `session`. Raises
        `TimeoutError` if execution exceeds `timeout` and
        `VerificationException` for errors. Returns stdout and stderr,
        each clipped to `MAX_OUTPUT_CHARS` so chatty code cannot flood
        the context. The child is reaped and closed on every exit
        path.
    """
    queue = Queue()
    process = Process(
        target=_execute,
        args=(code, allowed_modules, queue, restricted_open)
    )
    process.start()

    try:
        result = _receive(queue, process, timeout)

        if result is None:
            if process.is_alive():
                _stop(process)
                raise TimeoutError(
                    f"Code execution exceeded {timeout}s timeout"
                )
            raise VerificationException(
                "No output from code execution "
                f"(child {_describe_exitcode(process.exitcode)})"
            )

        # The result reaches the parent before the child finishes
        # tearing down, so allow a moment for it to exit before
        # finalizing. The payload is already in hand, so stopping a
        # straggler is safe.
        process.join(TERMINATE_GRACE_SECONDS)
        if process.is_alive():
            _stop(process)
    finally:
        if not process.is_alive():
            process.close()

    if not result['success']:
        raise VerificationException(f"Execution error: {result['error']}")

    return (
        truncate_text(
            result['stdout'], MAX_OUTPUT_CHARS, OUTPUT_NOTICE_TEMPLATE
        ),
        truncate_text(
            result.get('stderr', ''), MAX_OUTPUT_CHARS,
            OUTPUT_NOTICE_TEMPLATE
        ),
    )


@tool(
    name="python",
    description="Execute Python code in a sandboxed environment. "
        "Supports imports from an allowed module list and "
        "permission-aware file operations when a session is provided. "
        "Output is capped; for large results write to a file and use "
        "`read` to page through it."
)
def python(
        code: str, timeout: int = 5, session: SessionProtocol | None = None,
    ) -> tuple[str, str]:
    """Execute Python code with safety restrictions. Security mechanisms
        include AST-based blacklist validation, module allowlist
        for controlled imports, permission-aware file operations
        via session, and timeout enforcement to prevent infinite
        loops. Returns the stdout and stderr from code execution.
    """
    _verify_blacklist(code, allow_open=(session is not None))

    allowed_modules = DEFAULT_ALLOWED_MODULES
    restricted_open = None
    if session is not None:
        allowed_modules = session.get_allowed_modules() or DEFAULT_ALLOWED_MODULES
        restricted_open = _RestrictedOpenFunc(session)

    return _execute_with_timeout(code, timeout, allowed_modules, restricted_open)
