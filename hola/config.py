"""
TOML configuration for the basic CUI harness.
A `--conf` file is parsed into an `AppConfig` and merged into a
session's config. Explicit TOML values overwrite stored session
values on resume, mirroring CLI flag semantics; absent keys keep the
stored value. Precedence overall is: CLI flag > TOML > stored session
config > built-in defaults.
There is no `${...}` interpolation: secrets are sourced through the
`[client].api_key_env` indirection instead, read at load time.
"""

from __future__ import annotations
from dataclasses import field
from hola.errors import validated_dataclass, value_assert
from hola.permissions import PERM_HOOK_MODES
from hola.session import Session
import os
import sys


if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


LOG_LEVELS = ("debug", "info", "warning", "error", "critical")
KNOWN_PHASES = frozenset({
    "AGENT", "PLANNING", "EXECUTING", "REVIEWING", "DONE", "COMPACTION",
})
TOP_LEVEL_SECTIONS = frozenset({
    "client", "session", "models", "context", "phases", "adapters",
    "permissions", "prompts", "tools", "workflow",
})


@validated_dataclass
class ClientSection:
    """`[client]` settings: endpoint, auth, and retry behavior."""
    host: str | None = None
    api_key: str | None = None
    api_key_env: str | None = None
    ollama: bool | None = None
    timeout: float | None = None
    max_retries: int | None = None
    retry_delay: float | None = None


@validated_dataclass
class SessionSection:
    """`[session]` settings."""
    global_config: bool | None = None
    log_level: str | None = None


@validated_dataclass
class ModelsSection:
    """`[models]` settings."""
    default: str | None = None
    compaction: str | None = None


@validated_dataclass
class PhaseContextSection:
    """Per-phase `[context.phases.X]` limits."""
    max_tokens: int | None = None
    target_tokens: int | None = None


@validated_dataclass
class ContextSection:
    """`[context]` compaction and threshold settings."""
    threshold: int | None = None
    threshold_ratio: float | None = None
    compaction_ratio: float | None = None
    reserve_tokens: int | None = None
    retries: int | None = None
    retry_delay: float | None = None
    retry_delay_mult: float | None = None
    phases: dict[str, PhaseContextSection] = field(default_factory=dict)


@validated_dataclass
class HarnessSection:
    """`[phases.X.harness]` display and behavior toggles."""
    show_thinking: bool | None = None
    streaming: bool | None = None
    verbose: bool | None = None
    show_stats: bool | None = None
    effort: str | None = None
    perm_hook: str | None = None


@validated_dataclass
class GenerationSection:
    """`[phases.X.generation]` sampling options. Reserved in v1:
        parsed and validated but not yet wired into requests.
    """
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    num_predict: int | None = None
    seed: int | None = None


@validated_dataclass
class PhaseSection:
    """`[phases.X]` per-phase configuration."""
    model: str | None = None
    system: str | None = None
    tools: list[str] = field(default_factory=list)
    max_tool_calls: int | None = None
    use_xml: bool | None = None
    harness: HarnessSection = field(default_factory=HarnessSection)
    generation: GenerationSection = field(default_factory=GenerationSection)


@validated_dataclass
class PermissionEntry:
    """A `[[permissions]]` grant: `path` with an `rwx`/octal `mode`."""
    path: str
    mode: str


@validated_dataclass
class PromptEntry:
    """A `[[prompts]]` template/addendum override for a generator.
        Only COMPACTION overrides are consumed in v1; overrides for
        other phases are stored for the future workflow runner.
    """
    phase: str
    subphase: str = ""
    template: str | None = None
    addendum: str | None = None


@validated_dataclass
class ToolsSection:
    """`[tools]` settings."""
    python_allowed_modules: list[str] = field(default_factory=list)


@validated_dataclass
class WorkflowSection:
    """`[workflow]` settings. Reserved in v1."""
    entry_phase: str | None = None


@validated_dataclass
class AppConfig:
    """The fully parsed and validated `--conf` file."""
    client: ClientSection = field(default_factory=ClientSection)
    session: SessionSection = field(default_factory=SessionSection)
    models: ModelsSection = field(default_factory=ModelsSection)
    context: ContextSection = field(default_factory=ContextSection)
    phases: dict[str, PhaseSection] = field(default_factory=dict)
    adapters: dict[str, str] = field(default_factory=dict)
    permissions: list[PermissionEntry] = field(default_factory=list)
    prompts: list[PromptEntry] = field(default_factory=list)
    tools: ToolsSection = field(default_factory=ToolsSection)
    workflow: WorkflowSection = field(default_factory=WorkflowSection)


def _reject_unknown(data: dict, allowed: frozenset[str], where: str) -> None:
    unknown = sorted(set(data) - allowed)
    value_assert(not unknown, f"unknown key(s) in {where}: {', '.join(unknown)}")


def _table(data: object, where: str) -> dict:
    value_assert(isinstance(data, dict), f"{where} must be a table")
    return data


def _parse_client(data: object) -> ClientSection:
    data = _table(data, "[client]")
    allowed = frozenset(ClientSection.__dataclass_fields__)
    _reject_unknown(data, allowed, "[client]")
    return ClientSection(**data)


def _parse_session(data: object) -> SessionSection:
    data = _table(data, "[session]")
    allowed = frozenset(SessionSection.__dataclass_fields__)
    _reject_unknown(data, allowed, "[session]")
    section = SessionSection(**data)
    if section.log_level is not None:
        value_assert(
            section.log_level in LOG_LEVELS,
            f"session.log_level must be one of {LOG_LEVELS}",
        )
    return section


def _parse_models(data: object) -> ModelsSection:
    data = _table(data, "[models]")
    allowed = frozenset(ModelsSection.__dataclass_fields__)
    _reject_unknown(data, allowed, "[models]")
    return ModelsSection(**data)


def _parse_context(data: object) -> ContextSection:
    data = _table(data, "[context]")
    allowed = frozenset(ContextSection.__dataclass_fields__)
    _reject_unknown(data, allowed, "[context]")
    phases_raw = data.get("phases", {})
    value_assert(isinstance(phases_raw, dict), "context.phases must be a table")
    phases: dict[str, PhaseContextSection] = {}
    for name, phase_data in phases_raw.items():
        value_assert(name in KNOWN_PHASES, f"unknown context phase {name!r}")
        phase_data = _table(phase_data, f"[context.phases.{name}]")
        phase_allowed = frozenset(PhaseContextSection.__dataclass_fields__)
        _reject_unknown(phase_data, phase_allowed, f"[context.phases.{name}]")
        phases[name] = PhaseContextSection(**phase_data)
    section = ContextSection(**{**data, "phases": phases})
    if section.threshold_ratio is not None:
        value_assert(
            section.threshold_ratio > 0,
            "context.threshold_ratio must be > 0",
        )
    if section.compaction_ratio is not None:
        value_assert(
            0 < section.compaction_ratio <= 1,
            "context.compaction_ratio must be in (0, 1]",
        )
    return section


def _parse_phase(name: str, data: object) -> PhaseSection:
    value_assert(name in KNOWN_PHASES, f"unknown phase {name!r}")
    data = _table(data, f"[phases.{name}]")
    allowed = frozenset(PhaseSection.__dataclass_fields__)
    _reject_unknown(data, allowed, f"[phases.{name}]")
    raw = dict(data)
    for sub in ("harness", "generation"):
        if sub in raw:
            sub_data = _table(raw.pop(sub), f"[phases.{name}.{sub}]")
            sub_cls = HarnessSection if sub == "harness" else GenerationSection
            sub_allowed = frozenset(sub_cls.__dataclass_fields__)
            _reject_unknown(sub_data, sub_allowed, f"[phases.{name}.{sub}]")
            raw[sub] = sub_cls(**sub_data)
    if "harness" in raw and raw["harness"].perm_hook is not None:
        value_assert(
            raw["harness"].perm_hook in PERM_HOOK_MODES,
            f"phases.{name}.harness.perm_hook must be one of {PERM_HOOK_MODES}",
        )
    return PhaseSection(**raw)


def _parse_permissions(data: object) -> list[PermissionEntry]:
    value_assert(isinstance(data, list), "permissions must be an array of tables")
    entries = []
    for item in data:
        item = _table(item, "[[permissions]]")
        allowed = frozenset(PermissionEntry.__dataclass_fields__)
        _reject_unknown(item, allowed, "[[permissions]]")
        entry = PermissionEntry(**item)
        value_assert(entry.path, "[[permissions]].path must be non-empty")
        entries.append(entry)
    return entries


def _parse_prompts(data: object, generator_keys: frozenset) -> list[PromptEntry]:
    value_assert(isinstance(data, list), "prompts must be an array of tables")
    entries = []
    for item in data:
        item = _table(item, "[[prompts]]")
        allowed = frozenset(PromptEntry.__dataclass_fields__)
        _reject_unknown(item, allowed, "[[prompts]]")
        entry = PromptEntry(**item)
        value_assert(
            (entry.phase, entry.subphase) in generator_keys,
            f"no prompt generator for {entry.phase!r}/{entry.subphase!r}",
        )
        entries.append(entry)
    return entries


def _parse_tools(data: object) -> ToolsSection:
    data = _table(data, "[tools]")
    allowed = frozenset({"python"})
    _reject_unknown(data, allowed, "[tools]")
    python = data.get("python", {})
    python = _table(python, "[tools.python]")
    python_allowed = frozenset({"allowed_modules"})
    _reject_unknown(python, python_allowed, "[tools.python]")
    modules = python.get("allowed_modules", [])
    value_assert(
        isinstance(modules, list),
        "tools.python.allowed_modules must be a list",
    )
    return ToolsSection(python_allowed_modules=list(modules))


def _parse_workflow(data: object) -> WorkflowSection:
    data = _table(data, "[workflow]")
    allowed = frozenset(WorkflowSection.__dataclass_fields__)
    _reject_unknown(data, allowed, "[workflow]")
    section = WorkflowSection(**data)
    if section.entry_phase is not None:
        value_assert(
            section.entry_phase in KNOWN_PHASES,
            f"workflow.entry_phase must be one of {sorted(KNOWN_PHASES)}",
        )
    return section


def load_config(path: str, generator_keys: frozenset) -> AppConfig:
    """Parse and validate the TOML file at `path`. `generator_keys` is
        the set of registered `(phase, subphase)` prompt generator keys.
    """
    with open(path, "rb") as f:
        data = tomllib.load(f)
    value_assert(isinstance(data, dict), f"{path}: top level must be a table")
    _reject_unknown(data, TOP_LEVEL_SECTIONS, path)
    parsed: dict = {}
    if "client" in data:
        parsed["client"] = _parse_client(data["client"])
    if "session" in data:
        parsed["session"] = _parse_session(data["session"])
    if "models" in data:
        parsed["models"] = _parse_models(data["models"])
    if "context" in data:
        parsed["context"] = _parse_context(data["context"])
    if "phases" in data:
        phases_raw = _table(data["phases"], "[phases]")
        parsed["phases"] = {
            name: _parse_phase(name, phase_data)
            for name, phase_data in phases_raw.items()
        }
    if "adapters" in data:
        adapters = _table(data["adapters"], "[adapters]")
        for model, adapter in adapters.items():
            value_assert(
                isinstance(adapter, str),
                f"adapters.{model} must be a string",
            )
        parsed["adapters"] = dict(adapters)
    if "permissions" in data:
        parsed["permissions"] = _parse_permissions(data["permissions"])
    if "prompts" in data:
        parsed["prompts"] = _parse_prompts(data["prompts"], generator_keys)
    if "tools" in data:
        parsed["tools"] = _parse_tools(data["tools"])
    if "workflow" in data:
        parsed["workflow"] = _parse_workflow(data["workflow"])
    return AppConfig(**parsed)


def resolve_api_key(client: ClientSection, cli_api_key: str | None) -> str | None:
    """Resolve the API key: CLI flag > TOML `api_key` > the
        environment variable named by `api_key_env`. Raises if
        `api_key_env` names an unset variable.
    """
    if cli_api_key is not None:
        return cli_api_key
    if client.api_key is not None:
        return client.api_key
    if client.api_key_env is not None:
        value = os.environ.get(client.api_key_env)
        value_assert(
            value is not None,
            f"api_key_env {client.api_key_env!r} is set but the "
            "environment variable is not",
        )
        return value
    return None


def _set_config(session: Session, key: str, value: object) -> None:
    config = session.config
    config[key] = value
    session.config = config


HARNESS_KEYS = (
    "show_thinking", "streaming", "verbose", "show_stats", "effort",
    "perm_hook",
)

CONTEXT_KEYS = (
    ("context_threshold", "threshold"),
    ("context_threshold_ratio", "threshold_ratio"),
    ("context_compaction_ratio", "compaction_ratio"),
    ("context_compaction_reserve", "reserve_tokens"),
    ("compaction_retries", "retries"),
    ("compaction_retry_delay", "retry_delay"),
    ("compaction_retry_delay_mult", "retry_delay_mult"),
)


def apply_to_session(session: Session, config: AppConfig) -> None:
    """Merge explicit TOML values into `session`'s config, preserving
        sibling keys. Only keys present in the TOML are written.
    """
    models = dict(session.config.get("models", {}))
    if config.models.default is not None:
        models["DEFAULT"] = config.models.default
    if config.models.compaction is not None:
        models["COMPACTION"] = config.models.compaction
    agent = config.phases.get("AGENT")
    if agent is not None and agent.model is not None:
        models["DEFAULT"] = agent.model
    for name, phase in config.phases.items():
        if name != "AGENT" and phase.model is not None:
            models[name] = phase.model
    _set_config(session, "models", models)

    instructions = dict(session.config.get("phase_instructions", {}))
    harness = dict(session.config.get("harness", {}))
    for name, phase in config.phases.items():
        if phase.system is not None:
            instructions[name] = phase.system
        entry = dict(harness.get(name, {}))
        for key in HARNESS_KEYS:
            value = getattr(phase.harness, key)
            if value is not None:
                entry[key] = value
        harness[name] = entry
    _set_config(session, "phase_instructions", instructions)
    _set_config(session, "harness", harness)

    max_context = dict(session.config.get("max_context", {}))
    target = dict(session.config.get("context_compaction_target", {}))
    for name, phase_context in config.context.phases.items():
        if phase_context.max_tokens is not None:
            max_context[name] = phase_context.max_tokens
        if phase_context.target_tokens is not None:
            target[name] = phase_context.target_tokens
    _set_config(session, "max_context", max_context)
    _set_config(session, "context_compaction_target", target)

    context = config.context
    for key, attr in CONTEXT_KEYS:
        value = getattr(context, attr)
        if value is not None:
            _set_config(session, key, value)

    if config.adapters:
        adapters = dict(session.config.get("adapters", {}))
        adapters.update(config.adapters)
        _set_config(session, "adapters", adapters)

    if config.prompts:
        overrides = dict(session.config.get("prompt_overrides", {}))
        for entry in config.prompts:
            phase_overrides = dict(overrides.get(entry.phase, {}))
            phase_overrides[entry.subphase] = {
                "template": entry.template, "addendum": entry.addendum,
            }
            overrides[entry.phase] = phase_overrides
        _set_config(session, "prompt_overrides", overrides)

    if config.tools.python_allowed_modules:
        session.set_allowed_modules(list(config.tools.python_allowed_modules))

    if config.workflow.entry_phase is not None:
        _set_config(
            session, "workflow", {"entry_phase": config.workflow.entry_phase}
        )
