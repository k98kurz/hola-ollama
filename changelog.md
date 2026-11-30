## 0.0.2 (WIP)

- New: basic CUI harness with async input and console streaming; no external
  dependencies
- New: provider-neutral `BaseClient` with Ollama client implementation
- New: Ollama thinking block support in session compaction
- New: dedicated system for tracking response stats
- New: synchronous `LRUCache` in `hola.cache`
- New optional tools:
  - `websearch` using `ddgs` (optional `hola[websearch]` dependency)
  - `webfetch` using `httpx`, with cached documents, cursor-based paging in
    kilobyte-sized pages, and character-based offsets
- Fixes:
  - Tool schema generation now uses resolved type hints, so parameter schemas
    report accurate types (`string`, `integer`, etc.) instead of defaulting
    every parameter to `object`
  - Tool argument validation now honors `nullable` schema properties, so an
    explicit `null` argument is accepted for optional parameters, and `null`
    arguments are no longer stringified during type conversion
  - Tool argument validation now rejects boolean values for `integer` and
    `number` parameters, matching the dataclass validation policy

## 0.0.1

- Initial in-development release
