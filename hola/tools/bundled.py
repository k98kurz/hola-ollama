"""
Bundled tools for agent filesystem and memory interaction.
"""

from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TextIO
from hola.errors import PermissionDeniedError, ToolExecutionError
from hola.tools.core import tool
from hola.tools.paging import (
    DEFAULT_PAGE,
    MAX_LINE_CHARS,
    MAX_OUTPUT_CHARS,
    paginate,
    truncate_text,
    validate_offset_limit,
)
from hola.types import SessionProtocol
import asyncio
import io
import shutil
import stat
import time


_memnote = (
    "All tools support interpolating memory contents into arguments using "
    "`${key}`, `${key.path}`, and `${key[idx]}` syntax, e.g. "
    "`python(\"print('memory: ${key}')\")`."
)


@tool(name="memorize", description=f"Store a value in session memory. {_memnote}")
def memorize(key: str, value: object, session: SessionProtocol) -> str:
    session.memorize(key, value)
    return f"{key} memorized"


@tool(name="recall", description=f"Retrieve a whole session memory. {_memnote}")
def recall(key: str, session: SessionProtocol) -> object:
    return session.recall(key)


@tool(name="list_memories", description=f"List all session memory keys. {_memnote}")
def list_memories(session: SessionProtocol) -> list[str]:
    return session.list_memories()


@tool(name="forget", description="Delete a memory by key.")
def forget(key: str, session: SessionProtocol) -> str:
    if session.forget(key):
        return f"Memory '{key}' deleted."
    return f"No memory found for key '{key}'."


@tool(
    name="read",
    description="Read file contents as text; paginate via character offset/limit.",
)
async def read(
        path: str, session: SessionProtocol,
        offset: int = 0, limit: int = MAX_OUTPUT_CHARS,
    ) -> str:
    """Read file contents as text with pagination."""
    path_obj = Path(path)
    if not path_obj.is_absolute():
        path_obj = Path(session.cwd) / path_obj

    if not (await session.get_file_permission(path_obj, 4)).read:
        raise PermissionDeniedError(f"Read permission denied: {path_obj}")

    validate_offset_limit(offset, limit)

    return await asyncio.to_thread(_read, path_obj, offset, limit)

def _read(path_obj: Path, offset: int, limit: int):
    """Threadable chunked file reader used by the `read` tool."""
    try:
        f = open(path_obj, 'rb')
    except FileNotFoundError:
        raise ToolExecutionError(f"File not found: {path_obj}")
    except PermissionError:
        raise PermissionDeniedError(f"Permission denied: {path_obj}")

    try:
        sample = f.read(256)
        f.seek(0)
        if b'\x00' in sample:
            raise ToolExecutionError(
                f"read: file appears to be binary, not text: {path_obj}"
            )
        try:
            sample.decode('utf-8')
        except UnicodeDecodeError as e:
            if e.reason != 'unexpected end of data':
                raise ToolExecutionError(
                    f"read: file appears to be binary, not text: {path_obj}"
                )

        reader = io.TextIOWrapper(
            f, encoding='utf-8', errors='surrogateescape', newline=None
        )
        chunk_idx = offset // limit
        pos = offset % limit
        for _ in range(chunk_idx):
            reader.read(limit)
        if pos:
            reader.read(pos)
        return reader.read(limit)
    finally:
        f.close()


@tool(name="write", description="Write content to file")
async def write(path: str, content: str, session: SessionProtocol) -> None:
    path_obj = Path(path)
    if not path_obj.is_absolute():
        path_obj = Path(session.cwd) / path_obj

    if not path_obj.parent.exists():
        if not (await session.get_file_permission(path_obj.parent, 2)).write:
            raise PermissionDeniedError(
                f"Write permission denied for parent: {path_obj.parent}"
            )

    if not (await session.get_file_permission(path_obj, 2)).write:
        raise PermissionDeniedError(f"Write permission denied: {path_obj}")

    path_obj.parent.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(path_obj.write_text, content)


@tool(name="rm", description="Remove file or directory")
async def rm(path: str, session: SessionProtocol, r: bool = False) -> None:
    path_obj = Path(path)
    if not path_obj.is_absolute():
        path_obj = Path(session.cwd) / path_obj

    if not path_obj.exists():
        raise ToolExecutionError(f"Path not found: {path_obj}")

    if not (await session.get_file_permission(path_obj, 2)).write:
        raise PermissionDeniedError(f"Write permission denied: {path_obj}")

    await asyncio.to_thread(_rm, path_obj, r)

def _rm(path_obj: Path, r: bool) -> None:
    """Threadable removal helper used by the `rm` tool."""
    if path_obj.is_file():
        path_obj.unlink()
    elif path_obj.is_dir():
        if r:
            shutil.rmtree(path_obj)
        else:
            try:
                path_obj.rmdir()
            except OSError:
                raise ToolExecutionError(
                    f"Directory not empty (use -r): {path_obj}"
                )


@tool(name="mv", description="Move/rename file or directory")
async def mv(src: str, dst: str, session: SessionProtocol) -> None:
    src_obj = Path(src)
    dst_obj = Path(dst)

    if not src_obj.is_absolute():
        src_obj = Path(session.cwd) / src_obj
    if not dst_obj.is_absolute():
        dst_obj = Path(session.cwd) / dst_obj

    if not (await session.get_file_permission(src_obj, 2)).write:
        raise PermissionDeniedError(f"Write permission denied: {src_obj}")

    if dst_obj.exists():
        if not (await session.get_file_permission(dst_obj, 2)).write:
            raise PermissionDeniedError(f"Write permission denied: {dst_obj}")
    else:
        dst_parent = await session.get_file_permission(dst_obj.parent, 6)
        if not dst_parent.read:
            raise PermissionDeniedError(
                f"Read permission denied for parent: {dst_obj.parent}"
            )
        if not dst_parent.write:
            raise PermissionDeniedError(
                f"Write permission denied for parent: {dst_obj.parent}"
            )

    if not src_obj.exists():
        raise ToolExecutionError(f"Source not found: {src_obj}")

    await asyncio.to_thread(shutil.move, src_obj, dst_obj)


@tool(name="cp", description="Copy file or directory")
async def cp(src: str, dst: str, session: SessionProtocol, r: bool = False) -> None:
    src_obj = Path(src)
    dst_obj = Path(dst)

    if not src_obj.is_absolute():
        src_obj = Path(session.cwd) / src_obj
    if not dst_obj.is_absolute():
        dst_obj = Path(session.cwd) / dst_obj

    if not (await session.get_file_permission(src_obj, 4)).read:
        raise PermissionDeniedError(f"Read permission denied: {src_obj}")

    if dst_obj.exists():
        if not (await session.get_file_permission(dst_obj, 2)).write:
            raise PermissionDeniedError(f"Write permission denied: {dst_obj}")
    else:
        dst_parent = await session.get_file_permission(dst_obj.parent, 6)
        if not dst_parent.read:
            raise PermissionDeniedError(
                f"Read permission denied for parent: {dst_obj.parent}"
            )
        if not dst_parent.write:
            raise PermissionDeniedError(
                f"Write permission denied for parent: {dst_obj.parent}"
            )

    if not src_obj.exists():
        raise ToolExecutionError(f"Source not found: {src_obj}")

    if src_obj.is_file():
        await asyncio.to_thread(shutil.copy2, src_obj, dst_obj)
    elif src_obj.is_dir():
        if r:
            await asyncio.to_thread(shutil.copytree, src_obj, dst_obj)
        else:
            raise ToolExecutionError(
                f"Directory copy requires -r flag: {src_obj}"
            )


@tool(
    name="grep",
    description=(
        "Search for a pattern in files or data. Returns matching lines "
        "(plus optional context lines). Paginate results with offset "
        "and limit."
    ),
)
async def grep(
        pattern: str, session: SessionProtocol, path: str = ".",
        data: str | list | dict | None = None,
        r: bool = False, n: bool = False, rn: bool = False,
        A: int = 0, B: int = 0, offset: int = 0, limit: int = DEFAULT_PAGE,
    ) -> list[str]:
    validate_offset_limit(offset, limit)

    number = n or rn
    a = max(A, 0)
    b = max(B, 0)

    if data is not None:
        return await asyncio.to_thread(
            _grep_data, data, pattern, number, a, b, offset, limit
        )

    path_obj = Path(path)
    if not path_obj.is_absolute():
        path_obj = Path(session.cwd) / path_obj

    if not (await session.get_file_permission(path_obj, 4)).read:
        raise PermissionDeniedError(f"Read permission denied: {path_obj}")

    if not path_obj.exists():
        raise ToolExecutionError(f"Path not found: {path_obj}")

    gen = _grep_files_gen(pattern, path_obj, r, number, a, b, session)
    return await asyncio.to_thread(paginate, gen, offset, limit)

def _grep_data(
        data: str | list | dict, pattern: str, number: bool,
        a: int, b: int, offset: int, limit: int,
    ) -> list[str]:
    """Threadable in-memory grep helper used by the `grep` tool."""
    search_data = data
    if isinstance(search_data, list):
        search_data = "\n".join(str(item) for item in search_data)
    elif not isinstance(search_data, str):
        search_data = str(search_data)

    match_fmt, ctx_fmt = _make_formatters(False, "", number)
    pairs = enumerate(search_data.split("\n"))
    return paginate(
        _stream_matches(pairs, pattern, a, b, match_fmt, ctx_fmt),
        offset, limit,
    )

def _make_formatters(
        use_prefix: bool, rel_path: str, number: bool
    ) -> tuple[Callable[[str, int], str], Callable[[str, int], str]]:
    """Return `(match, context)` formatters. Each takes `(line,
        zero_based_index)` and renders one result string, optionally
        prefixing the relative path and the line number. Rendered lines
        are clipped to `MAX_LINE_CHARS` so one enormous line cannot
        flood the context on its own.
    """
    def head() -> str:
        return f"{rel_path}:" if use_prefix else ""

    def match_fmt(line: str, idx: int) -> str:
        numbered = f"{idx + 1}:" if number else ""
        return truncate_text(f"{head()}{numbered}{line}", MAX_LINE_CHARS)

    def ctx_fmt(line: str, idx: int) -> str:
        numbered = f"{idx + 1}-" if number else ""
        return truncate_text(f"{head()}{numbered}{line}", MAX_LINE_CHARS)

    return match_fmt, ctx_fmt

def _enumerate_lines(handle: TextIO) -> Iterator[tuple[int, str]]:
    """Yield `(index, line)` pairs from an open text handle, stripping
        trailing newlines but never loading the whole file at once.
    """
    for idx, line in enumerate(handle):
        yield (idx, line.rstrip("\n"))

def _stream_matches(
        pairs: Iterator[tuple[int, str]], pattern: str, a: int, b: int,
        match_fmt: Callable[[str, int], str],
        ctx_fmt: Callable[[str, int], str]
    ) -> Iterator[str]:
    """Stream formatted result lines for matches in `pairs`, emitting
        `b` before-context and `a` after-context lines per match. Uses
        bounded buffers so no full file is held in memory.
    """
    before: deque[tuple[int, str]] = deque(maxlen=b)
    window: deque[tuple[int, str]] = deque()

    def pull() -> bool:
        try:
            window.append(next(pairs))
            return True
        except StopIteration:
            return False

    while True:
        if not window and not pull():
            break
        idx, line = window.popleft()
        if pattern not in line:
            before.append((idx, line))
            continue
        for cidx, cline in before:
            yield ctx_fmt(cline, cidx)
        yield match_fmt(line, idx)
        taken = 0
        while taken < a and (len(window) > taken or pull()):
            widx, wline = window[taken]
            yield ctx_fmt(wline, widx)
            taken += 1
        before.append((idx, line))

def _iter_files(
        path_obj: Path, recursive: bool, session: SessionProtocol
    ) -> Iterator[Path]:
    """Lazily yield readable files under `path_obj`, walking directories
        recursively only when `recursive` is set. The walk is abandoned
        when the consuming generator is closed.
    """
    if path_obj.is_file():
        yield path_obj
        return
    if not path_obj.is_dir():
        return
    if recursive:
        yield from _walk_files(path_obj, session)
        return
    try:
        entries = sorted(path_obj.iterdir())
    except OSError:
        return
    for entry in entries:
        if entry.is_file() and session.resolve_permission(entry).read:
            yield entry

def _walk_files(dir_path: Path, session: SessionProtocol) -> Iterator[Path]:
    """Lazily yield readable files beneath `dir_path` (depth-first)."""
    stack = [dir_path]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(current.iterdir())
        except OSError:
            continue
        for entry in entries:
            if not session.resolve_permission(entry).read:
                continue
            if entry.is_file():
                yield entry
            elif entry.is_dir():
                stack.append(entry)

def _open_text(file_path: Path) -> TextIO | None:
    """Open a file for grepping, returning `None` for binary or
        unreadable files so the caller skips them.
    """
    try:
        handle = open(
            file_path, "r", encoding="utf-8", errors="surrogateescape"
        )
    except (PermissionError, OSError):
        return None
    try:
        sample = handle.read(256)
        if "\x00" in sample:
            handle.close()
            return None
        handle.seek(0)
    except (OSError, UnicodeDecodeError, ValueError):
        handle.close()
        return None
    return handle

def _grep_file_gen(
        handle: TextIO, pattern: str, a: int, b: int,
        match_fmt: Callable[[str, int], str],
        ctx_fmt: Callable[[str, int], str]
    ) -> Iterator[str]:
    """Yield formatted result lines for a single open text `handle`."""
    try:
        for entry in _stream_matches(
                _enumerate_lines(handle), pattern, a, b, match_fmt, ctx_fmt
            ):
            yield entry
    finally:
        handle.close()

def _grep_files_gen(
        pattern: str, path_obj: Path, recursive: bool, number: bool,
        a: int, b: int, session: SessionProtocol
    ) -> Iterator[str]:
    """Yield formatted result lines across all matching files under
        `path_obj`. The walk halts when the consumer closes this
        generator (early stop once the page is filled).
    """
    use_prefix = path_obj.is_dir()
    for file_path in _iter_files(path_obj, recursive, session):
        rel = (
            str(file_path.relative_to(path_obj))
            if use_prefix else file_path.name
        )
        match_fmt, ctx_fmt = _make_formatters(use_prefix, rel, number)
        handle = _open_text(file_path)
        if handle is None:
            continue
        for entry in _grep_file_gen(handle, pattern, a, b, match_fmt, ctx_fmt):
            yield entry


@tool(
    name="ls",
    description=(
        "List files in a directory. Paginate results with offset and "
        "limit; a recursive listing of a large tree spans many pages."
    ),
)
async def ls(
        session: SessionProtocol,
        path: str = ".",
        l: bool = False,
        a: bool = False,
        R: bool = False,
        t: bool = False,
        S: bool = False,
        r: bool = False,
        offset: int = 0,
        limit: int = DEFAULT_PAGE,
    ) -> list[str]:
    validate_offset_limit(offset, limit)

    path_obj = Path(path)
    if not path_obj.is_absolute():
        path_obj = Path(session.cwd) / path_obj

    if not (await session.get_file_permission(path_obj, 4)).read:
        raise PermissionDeniedError(f"Read permission denied: {path_obj}")

    if not path_obj.exists():
        raise ToolExecutionError(f"Path not found: {path_obj}")

    if not path_obj.is_dir():
        raise ToolExecutionError(f"Not a directory: {path_obj}")

    gen = _ls_gen(path_obj, Path(session.cwd), l, a, R, t, S, r)
    return await asyncio.to_thread(paginate, gen, offset, limit)

def _ls_entry_line(entry: Path, display: str, l: bool) -> str:
    """Render one `ls` line for `entry` shown as `display`, using long
        format when `l` is set and degrading to `?` fields when `stat`
        fails.
    """
    if not l:
        return display
    try:
        stat_info = entry.stat()
        perms = stat.filemode(stat_info.st_mode)
        mtime = time.strftime(
            "%b %d %H:%M", time.localtime(stat_info.st_mtime)
        )
        return f"{perms}  {stat_info.st_size:6d}  {mtime}  {display}"
    except OSError:
        return f"??????????  ??????  ?????????  {display}"

def _display_path(path: Path, cwd: Path) -> str:
    """Render `path` relative to `cwd` for a listing: a `./`-prefixed
        path under `cwd` (just `.` for `cwd` itself), or the absolute
        path when it lives elsewhere.
    """
    try:
        rel = path.relative_to(cwd)
    except ValueError:
        return str(path)
    if str(rel) == ".":
        return "."
    return f"./{rel}"

def _ls_gen(
        path_obj: Path, cwd: Path, l: bool, a: bool, R: bool,
        t: bool, S: bool, r: bool,
    ) -> Iterator[str]:
    """Lazily yield `ls` result lines for `path_obj`, descending into
        subdirectories only when `R` is set. Every line is a
        self-contained path relative to `cwd`. With `R`, each
        subdirectory's entries appear under their own
        `Listing {path}/` header, preceded by a blank line separating
        the groups. The walk halts as soon as the consumer closes the
        generator, so a page never costs more than walking what it
        shows.
    """
    def entries_of(dir_path: Path) -> list[Path]:
        entries = sorted(dir_path.iterdir(), key=lambda x: x.name.lower())
        if not a:
            entries = [e for e in entries if not e.name.startswith(".")]
        if t:
            entries.sort(key=lambda x: x.stat().st_mtime, reverse=not r)
        elif S:
            entries.sort(key=lambda x: x.stat().st_size, reverse=not r)
        elif r:
            entries.reverse()
        return entries

    def entry_display(entry: Path) -> str:
        display = _display_path(entry, cwd)
        return display + "/" if entry.is_dir() else display

    def descend(dir_path: Path) -> Iterator[str]:
        entries = entries_of(dir_path)
        for entry in entries:
            yield _ls_entry_line(entry, entry_display(entry), l)
        if not R:
            return
        for entry in sorted(entries, key=lambda x: x.name.lower()):
            if entry.is_dir() and (a or not entry.name.startswith(".")):
                yield ""
                yield f"Listing {_display_path(entry, cwd)}/"
                yield from descend(entry)

    yield f"Listing {_display_path(path_obj, cwd)}/"
    yield from descend(path_obj)


@tool(name="edit", description="Replace text in file")
async def edit(
        path: str,
        old_string: str,
        new_string: str,
        session: SessionProtocol,
        count: int = 1,
        skip: int = 0,
    ) -> None:
    path_obj = Path(path)
    if not path_obj.is_absolute():
        path_obj = Path(session.cwd) / path_obj

    file_perm = await session.get_file_permission(path_obj, 6)
    if not file_perm.read:
        raise PermissionDeniedError(f"Read permission denied: {path_obj}")
    if not file_perm.write:
        raise PermissionDeniedError(f"Write permission denied: {path_obj}")

    await asyncio.to_thread(_edit, path_obj, old_string, new_string, count, skip)

def _edit(
        path_obj: Path, old_string: str, new_string: str,
        count: int, skip: int,
    ) -> None:
    """Threadable text replacement helper used by the `edit` tool."""
    try:
        content = path_obj.read_text(errors='strict')
    except FileNotFoundError:
        raise ToolExecutionError(f"File not found: {path_obj}")
    except PermissionError:
        raise PermissionDeniedError(f"Permission denied: {path_obj}")

    parts = content.split(old_string)
    if len(parts) < 2:
        raise ToolExecutionError(f"Old string not found: {old_string[:50]}...")

    occurrences = len(parts) - 1
    start_index = skip
    end_index = occurrences if count == 0 else min(start_index + count, occurrences)

    new_parts = []
    for i in range(len(parts)):
        new_parts.append(parts[i])
        if i < len(parts) - 1:
            if i >= start_index and i < end_index:
                new_parts.append(new_string)
            else:
                new_parts.append(old_string)

    new_content = "".join(new_parts)
    path_obj.write_text(new_content)


@tool(name="append", description="Append content to file")
async def append(path: str, content: str, session: SessionProtocol) -> None:
    path_obj = Path(path)
    if not path_obj.is_absolute():
        path_obj = Path(session.cwd) / path_obj

    if not path_obj.parent.exists():
        if not (await session.get_file_permission(path_obj.parent, 2)).write:
            raise PermissionDeniedError(
                f"Write permission denied for parent: {path_obj.parent}"
            )

    if not (await session.get_file_permission(path_obj, 2)).write:
        raise PermissionDeniedError(f"Write permission denied: {path_obj}")

    await asyncio.to_thread(_append, path_obj, content)

def _append(path_obj: Path, content: str) -> None:
    """Threadable append helper used by the `append` tool."""
    path_obj.parent.mkdir(parents=True, exist_ok=True)

    with open(path_obj, "a") as f:
        f.write(content)


@tool(
    name="find",
    description=(
        "Find files matching criteria. Paginate results with offset and "
        "limit; an unbounded search of a large tree spans many pages."
    ),
)
async def find(
        session: SessionProtocol,
        path: str = ".",
        name: str | None = None,
        type: str | None = None,
        mindepth: int = 0,
        maxdepth: int | None = None,
        offset: int = 0,
        limit: int = DEFAULT_PAGE,
    ) -> list[str]:
    validate_offset_limit(offset, limit)

    path_obj = Path(path)
    if not path_obj.is_absolute():
        path_obj = Path(session.cwd) / path_obj

    if not (await session.get_file_permission(path_obj, 4)).read:
        raise PermissionDeniedError(f"Read permission denied: {path_obj}")

    if not path_obj.exists():
        raise ToolExecutionError(f"Path not found: {path_obj}")

    if not path_obj.is_dir():
        raise ToolExecutionError(f"Not a directory: {path_obj}")

    gen = _find_gen(path_obj, name, type, mindepth, maxdepth, session)
    return await asyncio.to_thread(paginate, gen, offset, limit)

def _find_gen(
        path_obj: Path, name: str | None, type: str | None,
        mindepth: int, maxdepth: int | None, session: SessionProtocol,
    ) -> Iterator[str]:
    """Lazily yield relative paths beneath `path_obj` that satisfy the
        name and type filters at a depth of at least `mindepth`. The
        walk halts as soon as the consumer closes the generator.
    """
    def scan(dir_path: Path, depth: int, prefix: str) -> Iterator[str]:
        for entry in sorted(dir_path.iterdir(), key=lambda x: x.name.lower()):
            if not session.resolve_permission(entry).read:
                continue

            entry_type = None
            if entry.is_symlink():
                entry_type = "l"
            elif entry.is_file():
                entry_type = "f"
            elif entry.is_dir():
                entry_type = "d"

            relative_path = prefix + entry.name

            if  (   depth >= mindepth
                    and (name is None or entry.match(name))
                    and (type is None or entry_type == type)
                ):
                yield relative_path

            if  (   entry_type == "d"
                    and (maxdepth is None or depth + 1 <= maxdepth)
                ):
                yield from scan(entry, depth + 1, relative_path + "/")

    yield from scan(path_obj, 1, "")
