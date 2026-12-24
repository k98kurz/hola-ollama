```toml
# Example `hola chat --conf` file demonstrating every supported
# TOML config key. When `--conf` is omitted, `conf/default.toml` in
# the selected config directory is loaded automatically if it
# exists: `./.hola/conf/default.toml`, or the global config
# directory with `--global-config`. An invalid auto-discovered
# file exits with status 2, as with `--conf`.
#
# Precedence: CLI flag > TOML > stored session config > built-in
# defaults. There is no ${...} interpolation; secrets are meant to
# come from client.api_key_env.

# ---------------------------------------------------------------------------
# Connection, authentication, and retries
# NB: api_key takes precedence over api_key_env, so delete the
# api_key line and export HOLA_API_KEY to use the environment instead.
# ---------------------------------------------------------------------------
[client]
host = "http://localhost:11434"
api_key = "replace-me"
api_key_env = "HOLA_API_KEY"
ollama = true
timeout = 120.0
max_retries = 3
retry_delay = 1.0
# ---------------------------------------------------------------------------
# Session storage and logging
# global_config = false uses the local (portable) config directory.
# ---------------------------------------------------------------------------
[session]
global_config = false
log_level = "info"

# ---------------------------------------------------------------------------
# Default models. phases.AGENT.model overrides models.default, and
# phases.COMPACTION.model overrides models.compaction, when set.
# ---------------------------------------------------------------------------
[models]
default = "qwen3.5:2b"
compaction = "granite4.1:3b"

# ---------------------------------------------------------------------------
# Context thresholds and compaction retries.
# A set absolute threshold wins over threshold_ratio; likewise, a
# per-phase target_tokens wins over compaction_ratio. reserve_tokens
# is the summary reserve carved out of the compaction target.
# ---------------------------------------------------------------------------
[context]
threshold = 6144
threshold_ratio = 0.75
compaction_ratio = 0.5
reserve_tokens = 512
retries = 2
retry_delay = 1.0
retry_delay_mult = 2.0
[context.phases.AGENT]
max_tokens = 8192
target_tokens = 4096
[context.phases.PLANNING]
max_tokens = 8192
target_tokens = 4096
[context.phases.EXECUTING]
max_tokens = 8192
target_tokens = 4096
[context.phases.REVIEWING]
max_tokens = 8192
target_tokens = 4096
[context.phases.DONE]
max_tokens = 4096
target_tokens = 2048
[context.phases.COMPACTION]
max_tokens = 4096
target_tokens = 2048
# ---------------------------------------------------------------------------
# Per-phase settings. Only AGENT is fully wired into `hola chat`
# (its model, system prompt, tools, use_xml, max_tool_calls, and
# harness settings); other phases are stored for the future
# workflow runner. [phases.X.generation] is parsed and validated
# but reserved, i.e. not yet wired into requests.
# perm_hook must be "ask", "deny", or "allow".
# ---------------------------------------------------------------------------

[phases.AGENT]
model = "qwen3.5:2b"
system = "You are a helpful local coding assistant. Be concise."
tools = ["read", "ls", "grep", "find", "memorize", "recall", "calculate", "python"]
max_tool_calls = 10
use_xml = false
[phases.AGENT.harness]
show_thinking = true
streaming = true
verbose = false
show_stats = true
effort = "medium"
perm_hook = "ask"

[phases.AGENT.generation]
temperature = 0.7
top_p = 0.9
top_k = 40
num_predict = 1024
seed = 42
[phases.PLANNING]
model = "granite4.1:3b"
system = "Break the request into clear, actionable steps."
tools = ["view_tasks", "add_task", "move_task", "delete_task", "memorize", "recall"]
max_tool_calls = 10
use_xml = false
[phases.PLANNING.harness]
show_thinking = true
streaming = true
verbose = false
show_stats = true
effort = "high"
perm_hook = "deny"

[phases.PLANNING.generation]
temperature = 0.5
top_p = 0.9
top_k = 40
num_predict = 1024
seed = 42
[phases.EXECUTING]
model = "qwen3.5:2b"
system = "Complete only the assigned task."
tools = ["read", "write", "edit", "complete_task", "memorize", "recall"]
max_tool_calls = 20
use_xml = false
[phases.EXECUTING.harness]
show_thinking = true
streaming = true
verbose = false
show_stats = true
effort = "medium"
perm_hook = "ask"

[phases.EXECUTING.generation]
temperature = 0.5
top_p = 0.9
top_k = 40
num_predict = 1024
seed = 42
[phases.REVIEWING]
model = "granite4.1:3b"
system = "Review the completed work and accept or reject it."
tools = ["read", "accept_task", "reject_task", "recall"]
max_tool_calls = 5
use_xml = false
[phases.REVIEWING.harness]
show_thinking = true
streaming = true
verbose = false
show_stats = true
effort = "high"
perm_hook = "deny"

[phases.REVIEWING.generation]
temperature = 0.3
top_p = 0.9
top_k = 40
num_predict = 512
seed = 42
[phases.DONE]
model = "qwen3.5:2b"
system = "Summarize the completed work for the user."
tools = []
max_tool_calls = 3
use_xml = false
[phases.DONE.harness]
show_thinking = false
streaming = false
verbose = false
show_stats = true
effort = "low"
perm_hook = "allow"

[phases.DONE.generation]
temperature = 0.5
top_p = 0.9
top_k = 40
num_predict = 512
seed = 42
[phases.COMPACTION]
model = "granite4.1:3b"
system = "Compress the conversation into a faithful summary."
tools = []
max_tool_calls = 1
use_xml = false
[phases.COMPACTION.harness]
show_thinking = false
streaming = false
verbose = false
show_stats = true
effort = "low"
perm_hook = "deny"

[phases.COMPACTION.generation]
temperature = 0.3
top_p = 0.9
top_k = 40
num_predict = 1024
seed = 42
# ---------------------------------------------------------------------------
# Chat adapter by model name. Valid values:
#   "tool_enabled_chat_adapter", "xml_workaround_chat_adapter",
#   "generate_endpoint_adapter"
# Used by compaction; the chat harness itself uses use_xml instead.
# ---------------------------------------------------------------------------
[adapters]
"qwen3.5:2b" = "tool_enabled_chat_adapter"
"granite4.1:3b" = "tool_enabled_chat_adapter"

# ---------------------------------------------------------------------------
# Startup file permissions. mode is rwx letters or a single octal
# digit ("7" = rwx), compared like --perm PATH:MODE.
# ---------------------------------------------------------------------------
[[permissions]]
path = "src"
mode = "rw"

[[permissions]]
path = "temp"
mode = "7"

# ---------------------------------------------------------------------------
# Prompt overrides. Only COMPACTION (subphase "") is consumed in
# v1; overrides for other generators are stored for the future
# workflow runner. phase/subphase must match a registered
# prompt generator.
# ---------------------------------------------------------------------------
[[prompts]]
phase = "PLANNING"
subphase = ""
template = "Plan the request into actionable steps."
addendum = "Keep each step small, specific, and ordered."

[[prompts]]
phase = "PLANNING"
subphase = "TASK"
template = "Work on this planning task."
addendum = "Use the task tools and record useful details in memory."

[[prompts]]
phase = "PLANNING"
subphase = "FINALIZATION"
template = "Finalize the plan for execution."
addendum = "Do not add steps that execution cannot complete."

[[prompts]]
phase = "PLANNING"
subphase = "TASK_REMEDIATION"
template = "Plan remediation for the rejected work."
addendum = "Place the remediation task after the failed task."

[[prompts]]
phase = "PLANNING"
subphase = "RECOVER"
template = "Recover from the rejected final review."
addendum = "Address every point in the review feedback."

[[prompts]]
phase = "EXECUTING"
subphase = ""
template = "Execute the assigned task and nothing else."
addendum = "Record the result with the task-completion tool."

[[prompts]]
phase = "REVIEWING"
subphase = "TASK"
template = "Review the work done for this task."
addendum = "Accept only work that is complete and correct."

[[prompts]]
phase = "REVIEWING"
subphase = "FINAL"
template = "Review the work done toward the original request."
addendum = "Accept only if the original request was fulfilled."

[[prompts]]
phase = "COMPACTION"
subphase = ""
template = "Summarize the conversation, preserving what was done, what was learned, and the most relevant details."
addendum = "Be terse; keep memory keys, file paths, and open questions."

[[prompts]]
phase = "DONE"
subphase = ""
template = "Report the most important information from the completed work."
addendum = "Lead with the result, then the supporting detail."

# ---------------------------------------------------------------------------
# Sandboxed python tool import allowlist (replaces the defaults
# when non-empty).
# ---------------------------------------------------------------------------
[tools.python]
allowed_modules = ["json", "math", "re", "collections"]

# ---------------------------------------------------------------------------
# Reserved in v1: parsed and validated, but not yet used by
# `hola chat`. entry_phase must be a known phase name.
# ---------------------------------------------------------------------------
[workflow]
entry_phase = "AGENT"
```

Notes:

- Every top-level section and key accepted by `hola.config.load_config()` is represented above, including all six phases and all ten prompt-generator `(phase, subphase)` pairs.
- For a real run, remove the placeholder `api_key` (and set `HOLA_API_KEY` if desired), and make sure Ollama is serving `qwen3.5:2b` (and `granite4.1:3b` for compaction/reviewing).
