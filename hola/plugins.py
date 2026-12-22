"""
Plugin loader for tools. Plugins are directories under
`{config_dir}/plugins/`, each with a `plugin.toml` manifest and a
Python entrypoint that registers tools with the global registry via
the `@tool` decorator. Plugin code runs in-process, unsandboxed, at
import time; it is trusted local code.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from crossconfig import get_config
from hola.logger import get_logger
from hola.tools.core import list_tools, unregister_tool
import importlib.util
import sys


if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


_LOADED_PLUGINS: set[Path] = set()


@dataclass
class PluginLoadResult:
    """Outcome of loading a single plugin directory."""
    name: str
    path: Path
    status: str
    tools: list[str] = field(default_factory=list)
    error: str | None = None


def _result(
        name: str, path: Path, status: str,
        tools: list[str] | None = None, error: str | None = None,
    ) -> PluginLoadResult:
    return PluginLoadResult(
        name=name, path=path, status=status,
        tools=tools if tools is not None else [], error=error,
    )


def _parse_manifest(
        manifest_path: Path, dir_name: str,
    ) -> tuple[dict | None, str | None]:
    """Parse and validate a manifest. Returns `(data, None)` when
        valid, or `(None, error)` when missing, unparseable, or
        invalid.
    """
    if not manifest_path.is_file():
        return None, f"missing manifest: {manifest_path}"
    try:
        with open(manifest_path, "rb") as f:
            data = tomllib.load(f)
    except Exception as e:
        return None, f"invalid manifest {manifest_path}: {e}"
    if not isinstance(data, dict):
        return None, f"invalid manifest {manifest_path}: not a table"
    name = data.get("name")
    if  (   not isinstance(name, str) or not name
            or not name.isidentifier() or name != dir_name
        ):
        return None, f"invalid plugin name in {manifest_path}: {name!r}"
    entrypoint = data.get("entrypoint", "__init__.py")
    if  (   not isinstance(entrypoint, str) or not entrypoint
            or "/" in entrypoint or "\\" in entrypoint
            or ".." in entrypoint or Path(entrypoint).name != entrypoint
            or not entrypoint.endswith(".py")
        ):
        return None, f"invalid entrypoint in {manifest_path}: {entrypoint!r}"
    for key in ("version", "description"):
        if key in data and not isinstance(data[key], str):
            return None, f"invalid {key} in {manifest_path}: {data[key]!r}"
    return data, None


def _diff_tools(
        before: dict[str, object], after: dict[str, object],
    ) -> tuple[list[str], list[str]]:
    """Return `(new, overwritten)` tool names, sorted."""
    new = sorted(set(after) - set(before))
    overwritten = sorted(
        name for name in after
        if name in before and after[name] is not before[name]
    )
    return new, overwritten


def _warn_overrides(logger, plugin_name: str, overwritten: list[str]) -> None:
    for tool_name in overwritten:
        message = (
            f"Plugin {plugin_name!r} overrides existing tool "
            f"{tool_name!r}"
        )
        logger.warning(message)
        print(message, file=sys.stderr)


def _drop_plugin_modules(name: str) -> None:
    """Remove `hola_plugins.<name>` and its submodules from `sys.modules`."""
    prefix = f"hola_plugins.{name}."
    for key in list(sys.modules):
        if key == f"hola_plugins.{name}" or key.startswith(prefix):
            del sys.modules[key]


def _load_one(
        plugin_dir: Path, logger,
    ) -> PluginLoadResult:
    """Load a single plugin directory in isolation."""
    if plugin_dir in _LOADED_PLUGINS:
        logger.debug("Plugin already loaded: %s", plugin_dir)
        return _result(plugin_dir.name, plugin_dir, "already_loaded")

    data, error = _parse_manifest(
        plugin_dir / "plugin.toml", plugin_dir.name
    )
    if error is not None:
        logger.warning("Skipping plugin %s: %s", plugin_dir.name, error)
        return _result(plugin_dir.name, plugin_dir, "skipped", error=error)

    entrypoint_path = plugin_dir / data.get("entrypoint", "__init__.py")
    if not entrypoint_path.is_file():
        error = f"missing entrypoint: {entrypoint_path}"
        logger.warning("Skipping plugin %s: %s", plugin_dir.name, error)
        return _result(plugin_dir.name, plugin_dir, "skipped", error=error)

    name = data["name"]
    before = {tool.name: tool for tool in list_tools()}
    module_name = f"hola_plugins.{name}"
    spec = importlib.util.spec_from_file_location(
        module_name, entrypoint_path,
        submodule_search_locations=[str(plugin_dir)],
    )
    if spec is None or spec.loader is None:
        error = f"could not load entrypoint: {entrypoint_path}"
        logger.warning("Skipping plugin %s: %s", name, error)
        return _result(name, plugin_dir, "skipped", error=error)

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        after = {tool.name: tool for tool in list_tools()}
        new, overwritten = _diff_tools(before, after)
        _warn_overrides(logger, name, overwritten)
        for tool_name in new:
            unregister_tool(tool_name)
        _drop_plugin_modules(name)
        error = f"{type(e).__name__}: {e}"
        logger.error("Plugin %s failed: %s", name, error)
        return _result(name, plugin_dir, "failed", error=error)

    after = {tool.name: tool for tool in list_tools()}
    new, overwritten = _diff_tools(before, after)
    _warn_overrides(logger, name, overwritten)
    _LOADED_PLUGINS.add(plugin_dir)
    logger.debug("Plugin loaded: %s", name)
    return _result(name, plugin_dir, "loaded", tools=sorted(new + overwritten))


def load_plugins(
        portable: bool = False,
        plugins_dir: str | Path | None = None,
    ) -> list[PluginLoadResult]:
    """Load every plugin under `plugins_dir`, in sorted directory
        order, registering their tools. A missing `plugins/` directory
        returns an empty list. Each plugin loads in isolation; failures
        are recorded in the returned results and never abort startup.
        Resolved plugin paths already loaded in this process report
        `already_loaded`.
    """
    logger = get_logger(portable=portable)
    if plugins_dir is None:
        root = get_config(".hola" if portable else "hola",
                          portable=portable).path("plugins")
    else:
        root = Path(plugins_dir)
    root = root.resolve()
    if not root.is_dir():
        return []

    results = []
    for entry in sorted(root.iterdir(), key=lambda path: path.name):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        results.append(_load_one(entry.resolve(), logger))
    return results
