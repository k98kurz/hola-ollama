## 0.0.2 (WIP)

- New: `hola chat` basic CUI harness with async input, console streaming, session
  persistence, permission management, etc; no additional external dependencies
- New: `hola run` subcommand for non-interactive one-shot prompts: writes
  each assistant message's content to stdout in order, and its thinking
  and tool calls to stderr (`--verbose` adds tool results); prints no
  session banner, and reports the turn before exiting non-zero on
  failure
- New: Ollama thinking block support in session compaction
- New: dedicated system for tracking response stats
- New: synchronous `LRUCache` in `hola.cache`
- New memory management tools: `list_memories` and `forget`
- New optional tools:
  - `websearch` using `ddgs` (optional `hola[websearch]` dependency)
  - `webfetch` using `httpx`, with cached documents, cursor-based paging in
    kilobyte-sized pages, and character-based offsets
- New: file logging in `hola.logger`: a rotating `hola.log` in the config
  directory (default level `ERROR`), with level control via the `--log-level`
  chat flag and `/log` slash command, plus a `log_method_calls` decorator for
  debug-level method tracing
- Refactor: provider-neutral `BaseClient` with `OllamaClient` implementation
- Changed:
  - Tool execution now uses a whitelist to prevent execution of registered tools
    that are not authorized for a given agent/workflow phase
  - The filesystem bundled tools (`read`, `write`, `rm`, `mv`, `cp`, `grep`,
    `ls`, `edit`, `append`, `find`) now run their blocking work off the event
    loop as async tools.
  - Synchronous tools now execute on worker threads via the dispatcher, so
    they no longer block the event loop and concurrent tool calls can run
    in parallel.
  - Permission system now uses async `Session.get_file_permission()` with
    `requested` parameter for interactive approval via permission hook
  - Added `Session.resolve_permission()` for permission resolution without prompting
  - Permission hook signature now requires `Awaitable[tuple[bool, list[str]]]` return type
  - The `read` tool now paginates via character-based `offset`/`limit`
    (default 40000) and skips binary files.
  - The `grep` tool streams files line-by-line (skipping binary files),
    lazily walks recursive searches, paginates results with `offset`/`limit`
    (default 200), and its `data` search supports `B` (before) context lines.
  - The `ls` and `find` tools now paginate results with `offset`/`limit`
    (default 200 entries), so large directory trees span pages instead of
    flooding the context.
  - The `python` tool clips `stdout` and `stderr` to 40000 characters,
    appending a truncation notice that points at writing larger results to
    a file and paging through them with `read`.
  - Added interpolation notes to memory tool descriptions + tuned to reduce errors
    with Groot 19B as test model
  - Token estimation now counts thinking blocks as raw characters and tool
    calls as packed bytes, ignoring absent fields and stored tool results
- Fixes:
  - The `find` tool now classifies symlinks as type `l` instead of as their
    target's type, and no longer recurses through symlinked directories
  - Tool schema generation now uses resolved type hints, so parameter schemas
    report accurate types (`string`, `integer`, etc.) instead of defaulting
    every parameter to `object`
  - Tool argument validation now honors `nullable` schema properties, so an
    explicit `null` argument is accepted for optional parameters, and `null`
    arguments are no longer stringified during type conversion
  - Tool argument validation now rejects boolean values for `integer` and
    `number` parameters, matching the dataclass validation policy
  - The `python` tool no longer reports spurious timeouts for code that
    produces more output than the pipe buffer holds: draining the result
    queue now overlaps execution instead of joining first. Child
    processes are reaped and closed on every exit path, and a child that
    dies without reporting is described with its exit status
  - Argument and config resolution failures now exit non-zero for both
    `hola chat`, which previously reported success, and `hola run` with
    `--list-sessions`, and are reported on stderr

## 0.0.1

- Initial in-development release
