from pathlib import Path
from importlib.resources import files
from hola.cui.basic import AGENT_PHASE
from hola.cui.basic.chat import (
    DEFAULT_HOST, DEFAULT_MODEL, run_chat, run_oneshot
)
from hola.cui.basic.commands import parse_mode
from hola.config import load_config, resolve_api_key
from hola.permissions import PERM_HOOK_MODES, Permission
from hola.prompts.generators import GENERATOR_KEYS
from hola.session import list_sessions_with_names
from hola.plugins import load_plugins
from hola.tools import get_tool, list_tools
from hola.tools.types import ToolDefinition
from crossconfig import get_config
import argparse
import asyncio
import shutil
import sys


def get_skill_command(output_dir: str | None = None) -> None:
    """Output the hola agent skill."""
    skill_md = (files('hola') / 'SKILL.md').read_text()

    if output_dir:
        output_path = Path(output_dir) / 'hola'
        output_path.mkdir(parents=True, exist_ok=True)
        (output_path / 'SKILL.md').write_text(skill_md)
        print(f"Skill copied to {output_path}/SKILL.md")
    else:
        print(skill_md)

def opencode_skill_command() -> None:
    """Output the hola agent skill for OpenCode."""
    skill_md = (files('hola') / 'SKILL.md').read_text()

    output_dir = '.opencode/skills'
    output_path = Path(output_dir) / 'hola'
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / 'SKILL.md').write_text(skill_md)
    print(f"Skill copied to {output_path}/SKILL.md")
    print("Restart OpenCode to make it available to agents")

def cursor_skill_command() -> None:
    """Output the hola agent skill for Cursor."""
    skill_md = (files('hola') / 'SKILL.md').read_text()

    output_dir = '.cursor/skills'
    output_path = Path(output_dir) / 'hola'
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / 'SKILL.md').write_text(skill_md)
    print(f"Skill copied to {output_path}/SKILL.md")

def claude_skill_command() -> None:
    """Output the hola agent skill for Claude Code."""
    skill_md = (files('hola') / 'SKILL.md').read_text()

    output_dir = '.claude/skills'
    output_path = Path(output_dir) / 'hola'
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / 'SKILL.md').write_text(skill_md)
    print(f"Skill copied to {output_path}/SKILL.md")

def codex_skill_command() -> None:
    """Output the hola agent skill for Codex."""
    skill_md = (files('hola') / 'SKILL.md').read_text()

    output_dir = '.agents/skills'
    output_path = Path(output_dir) / 'hola'
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / 'SKILL.md').write_text(skill_md)
    print(f"Skill copied to {output_path}/SKILL.md")


def _import_webfetch():
    import hola.tools.webfetch

def _import_websearch():
    try:
        import hola.tools.websearch
    except ImportError as e:
        print(f'Error importing websearch: {e}', file=sys.stderr)

def resolve_tools_arg(tools_arg: str | None) -> list[ToolDefinition] | None:
    """Resolve a tools argument string to ToolDefinitions.
        A value of '*' returns all registered tools. Otherwise split on
        commas, validating each name against the registry. If a name is
        invalid, an error prints valid tool names and returns `None`.
    """
    optional_tools = {
        'websearch': _import_websearch,
        'webfetch': _import_webfetch,
    }
    if not tools_arg:
        return None
    if tools_arg == '*':
        return list_tools()
    tool_names = [name.strip() for name in tools_arg.split(',') if name.strip()]
    tools: list[ToolDefinition] = []
    for name in tool_names:
        if name in optional_tools:
            optional_tools[name]()
        td = get_tool(name)
        if td is None:
            if name in optional_tools:
                print(
                    f'Failed to import optional tool {name}; likely missing an '
                    'optional dependency. Aborting.',
                    file=sys.stderr,
                )
                return None
            valid_tools = [t.name for t in list_tools()]
            valid_list = ', '.join(valid_tools)
            print(
                f"Error: unknown tool '{name}'. Valid tools: {valid_list}",
                file=sys.stderr,
            )
            return None
        tools.append(td)
    return tools or None


def resolve_perms_arg(
        perms_arg: list[str] | None
    ) -> list[tuple[str, Permission]] | None:
    """Resolve a list of `PATH:MODE` permission strings to (path,
        permission) tuples. `MODE` uses `rwx` letters or a single
        octal digit. Prints an error and returns `None` when any
        entry is malformed.
    """
    if not perms_arg:
        return None
    permissions: list[tuple[str, Permission]] = []
    for entry in perms_arg:
        path, sep, mode = entry.rpartition(':')
        if not sep or not path or not mode:
            print(
                f"Error: invalid permission '{entry}'. Expected "
                "PATH:MODE, e.g. 'src:rw' or 'temp:7'",
                file=sys.stderr,
            )
            return None
        value = parse_mode(mode)
        if value is None:
            print(
                f"Error: invalid mode '{mode}' in '{entry}'. Use rwx "
                'letters or a single digit 0-7',
                file=sys.stderr,
            )
            return None
        permissions.append((path, Permission(value)))
    return permissions


def _resolve_chat_args(
        args: argparse.Namespace
    ) -> tuple[dict | None, int]:
    """Resolve parsed CLI arguments into the keyword arguments for
        run_chat or run_oneshot. Returns `(kwargs, code)`, where
        `kwargs` is `None` once an error is printed or
        `--list-sessions` is handled, and `code` is the exit status
        the caller must use, so a failed resolution never reports
        success.
    """
    config = None
    api_key = args.api_key
    conf_path = args.conf
    if conf_path is None:
        portable = not args.global_config
        candidate = get_config(
            ".hola" if portable else "hola", portable=portable
        ).path("conf/default.toml")
        if candidate.is_file():
            conf_path = str(candidate)
    if conf_path is not None:
        try:
            config = load_config(conf_path, GENERATOR_KEYS)
            api_key = resolve_api_key(config.client, api_key)
        except (OSError, ValueError, TypeError) as e:
            print(f"Error: {e}", file=sys.stderr)
            return None, 2
    global_config = args.global_config or bool(
        config is not None and config.session.global_config
    )
    if args.list_sessions:
        pairs = list_sessions_with_names(not global_config)
        for sid, name in sorted(pairs):
            print(f"{sid} {name or ''}")
        return None, 0
    load_plugins(portable=not global_config)
    show_thinking = False if args.no_thinking else None
    tools_arg = args.tools
    if tools_arg is None and config is not None:
        agent = config.phases.get(AGENT_PHASE)
        if agent is not None and agent.tools:
            tools_arg = (
                '*' if agent.tools == ['*'] else ','.join(agent.tools)
            )
    tools = resolve_tools_arg(tools_arg)
    if tools_arg is not None and tools is None:
        return None, 2
    permissions = []
    if config is not None:
        for entry in config.permissions:
            mode_val = parse_mode(entry.mode)
            if mode_val is None:
                print(
                    f"Error: invalid permission mode '{entry.mode}' "
                    f"for '{entry.path}'",
                    file=sys.stderr,
                )
                return None, 2
            permissions.append((entry.path, Permission(mode_val)))
    cli_perms = resolve_perms_arg(args.perm)
    if args.perm is not None and cli_perms is None:
        return None, 2
    if cli_perms:
        permissions.extend(cli_perms)
    if args.max_context is not None and args.max_context <= 0:
        print(
            "Error: --max-context must be a positive number",
            file=sys.stderr,
        )
        return None, 2
    if  (   args.compaction_ratio is not None
            and not 0 < args.compaction_ratio <= 1
        ):
        print(
            "Error: --compaction-ratio must be in (0, 1]",
            file=sys.stderr,
        )
        return None, 2
    if args.compaction_target is not None and args.compaction_target <= 0:
        print(
            "Error: --compaction-target must be a positive number",
            file=sys.stderr,
        )
        return None, 2
    effort = args.effort
    if effort is not None and not effort.strip():
        effort = None
    return {
        'host': args.host, 'model': args.model, 'system': args.system,
        'api_key': api_key, 'show_thinking': show_thinking,
        'tools': tools, 'use_ollama': args.ollama, 'use_xml': args.xml,
        'global_config': global_config, 'log_level': args.log_level,
        'session_id': args.session, 'permissions': permissions or None,
        'max_context': args.max_context,
        'compaction_ratio': args.compaction_ratio,
        'compaction_target': args.compaction_target,
        'effort': effort, 'perm_hook': args.perm_hook, 'config': config,
    }, 0


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog='hola',
        description='Extensible Ollama Harness for Robust Local Agents'
    )

    subparsers = parser.add_subparsers(
        dest='command',
        help='Available commands',
        title='commands',
        description='Subcommands for hola'
    )

    # Create skill subcommand parser (shared for all aliases)
    skill_parser = argparse.ArgumentParser(add_help=False)
    skill_parser.add_argument(
        '--output', '-o',
        help='Output directory (default: print to stdout)',
        default=None
    )

    # Create chat subcommand parser
    chat_parser = argparse.ArgumentParser(add_help=False)
    chat_parser.add_argument(
        '--host',
        help=(
            "Base URL of the OpenAI-compatible inference server "
            f"(default: {DEFAULT_HOST})"
        ),
        default=None,
    )
    chat_parser.add_argument(
        '--model',
        help=(
            "Model name to request (new sessions default to "
            f"{DEFAULT_MODEL}; resuming keeps the stored model)"
        ),
        default=None,
    )
    chat_parser.add_argument(
        '--system',
        help="Optional system prompt",
        default=None,
    )
    chat_parser.add_argument(
        '--api-key',
        help="Optional API key for Authorization: Bearer auth",
        default=None,
    )
    chat_parser.add_argument(
        '--ollama',
        action='store_true',
        help='Connect with the OllamaClient'
    )
    chat_parser.add_argument(
        '--no-thinking',
        action='store_true',
        help='Disable thinking-mode display',
    )
    chat_parser.add_argument(
        '--effort',
        metavar='STR',
        help=(
            "Reasoning effort level; written to the session config, "
            "new or existing. Stored value kept when omitted."
        ),
        default=None,
    )
    chat_parser.add_argument(
        '--tools',
        help=(
            "Tools to enable. '*' for all tools, or a comma-separated "
            "list of tool names to validate against the registry"
        ),
        default=None,
    )
    chat_parser.add_argument(
        '--perm',
        metavar='PATH:MODE',
        action='append',
        help=(
            "Grant a file permission at startup; repeatable. MODE is "
            "`rwx` letters or a single digit 0-7, e.g. --perm src:rw "
            "--perm temp:rwx"
        ),
        default=None,
    )
    chat_parser.add_argument(
        '--perm-hook',
        metavar='MODE',
        choices=PERM_HOOK_MODES,
        help=(
            "Permission hook behavior for missing file permission "
            "bits: ask to prompt, deny to refuse, or allow to "
            "approve transiently. Written to the session config, "
            "new or existing. Stored value kept when omitted."
        ),
        default=None,
    )
    chat_parser.add_argument(
        '--xml',
        action='store_true',
        help='Use XML workaround chat adapter'
    )
    chat_parser.add_argument(
        '--global-config',
        action='store_true',
        help='Use the global config directory instead of the local one',
    )
    chat_parser.add_argument(
        '--log-level',
        help='Log level for file logging',
        type=str.lower,
        choices=['debug', 'info', 'warning', 'error', 'critical'],
        default=None,
    )
    chat_parser.add_argument(
        '--session',
        metavar='ID',
        help=(
            "Session ID to use; prompts to create it if missing. "
            "A new session is created when omitted."
        ),
        default=None,
    )
    chat_parser.add_argument(
        '--max-context',
        type=int,
        metavar='TOKENS',
        help=(
            "Max context tokens for the session's context limits; "
            "written to the session config, new or existing."
        ),
        default=None,
    )
    chat_parser.add_argument(
        '--compaction-ratio',
        type=float,
        metavar='RATIO',
        help=(
            "Compaction target as a fraction of max context; written "
            "to the session config, new or existing."
        ),
        default=None,
    )
    chat_parser.add_argument(
        '--compaction-target',
        type=int,
        metavar='TOKENS',
        help=(
            "Absolute compaction target tokens, overriding the "
            "ratio; written to the session config, new or existing."
        ),
        default=None,
    )
    chat_parser.add_argument(
        '--list-sessions',
        action='store_true',
        help='Just list out sessions',
    )
    chat_parser.add_argument(
        '--conf',
        metavar='PATH',
        help=(
            'Path to a TOML configuration file; when omitted, '
            'conf/default.toml in the selected config directory is '
            'loaded automatically if it exists'
        ),
        default=None,
    )

    # Add subcommands
    subparsers.add_parser(
        'skill',
        parents=[skill_parser],
        help='skill [--output path] [-O path]: Output the hola agent skill '
            'to stdout or an output path',
        description=f'Output the hola agent skill'
    )

    subparsers.add_parser(
        'opencode',
        parents=[skill_parser],
        help='opencode: Install the hola agent skill compatibly with OpenCode',
        description=f'Output the hola agent skill for OpenCode'
    )

    subparsers.add_parser(
        'claude',
        parents=[skill_parser],
        help='claude: Install the hola agent skill compatibly with Claude Code',
        description=f'Output the hola agent skill for Claude Code'
    )

    subparsers.add_parser(
        'cursor',
        parents=[skill_parser],
        help='cursor: Install the hola agent skill compatibly with Cursor',
        description=f'Output the hola agent skill for Cursor'
    )

    subparsers.add_parser(
        'codex',
        parents=[skill_parser],
        help='codex: Install the hola agent skill compatibly with Codex',
        description=f'Output the hola agent skill for Codex'
    )

    subparsers.add_parser(
        'chat',
        parents=[chat_parser],
        help='chat: Run an asynchronous chat CUI against an '
             'OpenAI-compatible server',
        description=(
            'Run an asynchronous chat CUI against an OpenAI-compatible server'
        ),
    )

    run_parser = subparsers.add_parser(
        'run',
        parents=[chat_parser],
        help='run: Process a single prompt non-interactively and exit',
        description=(
            'Process a single prompt non-interactively: assistant '
            'content goes to stdout, thinking and tool calls to '
            'stderr, and tool results only when verbose'
        ),
    )
    run_parser.add_argument(
        'prompt',
        help='Prompt text; read from stdin when omitted',
        nargs='?',
        default=None,
    )
    run_parser.add_argument(
        '--verbose',
        action='store_true',
        help='Print tool results to stderr; written to the session config',
    )

    args = parser.parse_args()

    if args.command == 'skill':
        get_skill_command(args.output)
    elif args.command == 'opencode':
        opencode_skill_command()
    elif args.command == 'cursor':
        cursor_skill_command()
    elif args.command == 'claude':
        claude_skill_command()
    elif args.command == 'codex':
        codex_skill_command()
    elif args.command == 'chat':
        resolved, status = _resolve_chat_args(args)
        if resolved is None:
            sys.exit(status)
        if not sys.stdin.isatty():
            print(
                "error: chat needs an interactive terminal; pipe a "
                "prompt with `hola run` instead",
                file=sys.stderr,
            )
            sys.exit(2)
        try:
            asyncio.run(run_chat(**resolved))
        except KeyboardInterrupt:
            pass
    elif args.command == 'run':
        resolved, status = _resolve_chat_args(args)
        if resolved is None:
            sys.exit(status)
        prompt = args.prompt
        if prompt is None and not sys.stdin.isatty():
            prompt = sys.stdin.read()
        prompt = (prompt or "").strip()
        if not prompt:
            print(
                "error: no prompt given; pass one as an argument "
                "or pipe it in",
                file=sys.stderr,
            )
            sys.exit(2)
        try:
            code = asyncio.run(
                run_oneshot(prompt, verbose=args.verbose, **resolved)
            )
        except KeyboardInterrupt:
            sys.exit(130)
        sys.exit(code)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
