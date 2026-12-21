"""
Compaction logic for managing conversation context.
"""

from collections.abc import Awaitable, Callable
from hola.context import calculate_context_size
from hola.errors import retry_with_backoff, type_assert, value_assert
from hola.prompts.adapters import ADAPTERS
from hola.prompts.generators import generate_prompt
from hola.tools.types import ToolCall, ToolDefinition
from hola.types import (
    Adapter, ChatResponse, GenerateResponse, LLMClient, Message, Role,
    SessionProtocol, GenerateRequest,
)
import json
import logging


logger = logging.getLogger(__name__)

DEFAULT_MAX_CONTEXT: int = 4096
DEFAULT_CONTEXT_THRESHOLD_RATIO: float = 0.7
DEFAULT_COMPACTION_RATIO: float = 0.5
DEFAULT_COMPACTION_RESERVE_RATIO: float = 0.25
DEFAULT_COMPACTION_RETRIES: int = 2
DEFAULT_COMPACTION_RETRY_DELAY: float = 5.0
DEFAULT_COMPACTION_RETRY_DELAY_MULT: float = 2.0
DEFAULT_COMPACTION_MODEL: str = 'default-model'
SPLIT_BOUNDARY_WINDOW: int = 512
DIGEST_MAX_VALUE_CHARS: int = 100
DIGEST_MAX_TOTAL_CHARS: int = 1024
DIGEST_OMITTED_MARKER: str = '... (+{} more tool calls omitted)'
CONTINUED_MESSAGE_HEADER: str = '# Continued from Previous Message'
TOOL_CALLS_HEADER: str = '## Tool Calls'
COMPACTION_FAILED_MESSAGE: str = (
    "Compaction failed for older messages. "
    "Previous context was truncated. "
    "Useful information may be found in session memories."
)


def get_threshold(session: SessionProtocol, phase: str) -> int | float:
    """Returns the context size threshold for a phase."""
    threshold_ratio = session.config.get(
        'context_threshold_ratio', DEFAULT_CONTEXT_THRESHOLD_RATIO
    )
    max_context = session.config.get('max_context', {}).get(
        phase, DEFAULT_MAX_CONTEXT
    )
    return session.config.get(
        'context_threshold', threshold_ratio * max_context
    )


def get_target(session: SessionProtocol, phase: str) -> int | float:
    """Returns the compaction target size for a phase."""
    compaction_ratio = session.config.get(
        'context_compaction_ratio', DEFAULT_COMPACTION_RATIO
    )
    max_context = session.config.get('max_context', {}).get(
        phase, DEFAULT_MAX_CONTEXT
    )
    default_target = session.config.get(
        'context_compaction_target', {}
    ).get('default', compaction_ratio * max_context)
    return session.config.get('context_compaction_target', {}).get(
        phase, default_target
    )


def check_context_threshold(session: SessionProtocol, phase: str) -> bool:
    """Check if current phase context exceeds threshold. When a
        measured token baseline exists for the phase, it anchors the
        estimate: it already covers the system prompt and every
        message up to its sequence, so only later messages are added.
    """
    threshold = get_threshold(session, phase)
    messages = session.get_history(phase)
    base_tokens, base_sequence = session.get_token_baseline(phase)
    if base_tokens:
        context_size = base_tokens + calculate_context_size([
            m for m in messages if m.sequence > base_sequence
        ])
    else:
        context_size = calculate_context_size(messages)
    return context_size >= threshold


def get_messages_to_compact(
        session: SessionProtocol, phase: str
    ) -> list[Message]:
    """Returns the messages that should be compacted: everything
        older than the newest messages that fit within the compaction
        target for the phase. The pool is the phase history since its
        last compaction, including that compaction message, which may
        be folded into the new summary. The newest message is always
        retained, even when it alone exceeds the target.
    """
    target = get_target(session, phase)
    messages = session.get_history(phase)
    retained_total = 0
    keep_from = len(messages)
    for i in range(len(messages) - 1, -1, -1):
        size = calculate_context_size([messages[i]])
        if  (   retained_total + size > target
                and i != len(messages) - 1
            ):
            break
        retained_total += size
        keep_from = i
    return messages[:keep_from]


def _format_digest_value(value: object) -> str:
    """Renders an argument value for the tool call digest, abbreviating
        nested tool calls as placeholders and truncating long values.
    """
    if isinstance(value, ToolCall):
        return f'<nested: {value.function.name}>'
    if isinstance(value, list):
        return '[' + ', '.join(
            _format_digest_value(item) for item in value
        ) + ']'
    if isinstance(value, dict):
        return '{' + ', '.join(
            f'{_format_digest_value(k)}: {_format_digest_value(v)}'
            for k, v in value.items()
        ) + '}'
    rendered = str(value)
    if len(rendered) > DIGEST_MAX_VALUE_CHARS:
        rendered = rendered[:DIGEST_MAX_VALUE_CHARS] + '...'
    return rendered


def _cap_digest_lines(lines: list[str], call_count: int) -> str:
    """Truncates rendered digest lines at `DIGEST_MAX_TOTAL_CHARS`
        characters, keeping whole call lines where they fit,
        hard-truncating the first call line when it alone exceeds the
        cap, and noting how many calls were omitted.
    """
    kept = 1
    size = len(lines[0])
    for line in lines[1:]:
        if size + 1 + len(line) > DIGEST_MAX_TOTAL_CHARS:
            break
        size += 1 + len(line)
        kept += 1
    result = lines[:kept]
    if kept == 1 and call_count > 0:
        avail = max(1, DIGEST_MAX_TOTAL_CHARS - size - 4)
        result.append(lines[1][:avail] + '...')
        kept += 1
    if kept < len(lines):
        result.append(DIGEST_OMITTED_MARKER.format(len(lines) - kept))
    return '\n'.join(result)


def _format_tool_calls_digest(
        tool_calls: list[ToolCall] | None,
    ) -> str:
    """Formats tool calls as a compact textual digest with one line
        per top-level call, e.g. `- [name] [params]`, capped at
        `DIGEST_MAX_TOTAL_CHARS` characters. Returns an empty string
        when there are no tool calls.
    """
    if not tool_calls:
        return ''
    lines = [TOOL_CALLS_HEADER]
    for tc in tool_calls:
        params = ', '.join([
            f'{k}: {_format_digest_value(v)}'
            for k, v in tc.function.arguments.items()
        ])
        lines.append(f'- [{tc.function.name}] [{params}]')
    return _cap_digest_lines(lines, len(tool_calls))


def _snap_split_index(content: str, ideal: int) -> int:
    """Snaps a split index backward to a newline (then whitespace)
        within a small window so lines and words are not cut in half.
    """
    ideal = max(0, min(ideal, len(content)))
    window_start = max(0, ideal - SPLIT_BOUNDARY_WINDOW)
    idx = content.rfind('\n', window_start, ideal)
    if idx != -1:
        return idx + 1
    idx = content.rfind(' ', window_start, ideal)
    if idx != -1:
        return idx + 1
    return ideal


def _snap_split_index_forward(content: str, hard_limit: int) -> int:
    """Snaps a hard split limit forward to a newline (then whitespace)
        within a small window so lines and words are not cut in half;
        returns the limit unchanged when no boundary is nearby.
    """
    window_end = min(len(content), hard_limit + SPLIT_BOUNDARY_WINDOW)
    idx = content.find('\n', hard_limit, window_end)
    if idx != -1:
        return idx + 1
    idx = content.find(' ', hard_limit, window_end)
    if idx != -1:
        return idx + 1
    return hard_limit


def split_message(
        message: Message, retain_chars: int,
    ) -> tuple[Message, str]:
    """Splits a message into a head for summarization and a tail
        section for retention. The head keeps the original role,
        sequence, thinking, and real `tool_calls` for summarizer
        fidelity. `retain_chars` is a strict character budget for the
        entire tail section, header and tool-call digest included.
    """
    digest = _format_tool_calls_digest(message.tool_calls)
    digest_section = f'\n\n{digest}' if digest else ''
    overhead = len(CONTINUED_MESSAGE_HEADER) + 1 + len(digest_section)
    avail = max(0, retain_chars - overhead)
    ideal = len(message.content) - avail
    idx = _snap_split_index(message.content, ideal)
    hard_limit = len(message.content) - avail
    if idx < hard_limit:
        idx = _snap_split_index_forward(message.content, hard_limit)
    head = Message(
        role=message.role, content=message.content[:idx],
        tool_calls=message.tool_calls, thinking=message.thinking,
        model=message.model, sequence=message.sequence,
    )
    tail_section = (
        f'{CONTINUED_MESSAGE_HEADER}\n{message.content[idx:]}'
        f'{digest_section}'
    )
    return head, tail_section


def split_oversized_last_message(
        session: SessionProtocol, phase: str, to_compact: list[Message],
    ) -> tuple[list[Message], str | None]:
    """Splits the phase's most recent message when retaining it whole
        would keep the context over the threshold after compaction.
        Returns the updated compaction selection plus the tail section
        to append to the compaction message content, or `None` for the
        tail section when no split is needed.
    """
    history = session.get_history(phase)
    if not history:
        return to_compact, None
    last = history[-1]
    if last.is_compaction:
        return to_compact, None
    threshold = get_threshold(session, phase)
    reserve = session.config.get('context_compaction_reserve')
    if reserve is None:
        reserve = DEFAULT_COMPACTION_RESERVE_RATIO * get_target(
            session, phase
        )
    reserve = min(reserve, threshold / 2)
    selected = {m.sequence for m in to_compact}
    other_retained = sum(
        calculate_context_size([m]) for m in history
        if m.sequence not in selected and m.sequence != last.sequence
    )
    budget = threshold - reserve - other_retained
    last_size = calculate_context_size([last])
    if budget <= 0 or last_size <= budget:
        return to_compact, None
    chars = len(last.content) + last.extra_context_chars()
    density = min(max(chars / last_size, 0.5), 8.0)
    retain_chars = int(budget * density)
    head, tail_section = split_message(last, retain_chars)
    updated = [m for m in to_compact if m.sequence != last.sequence]
    updated.append(head)
    return updated, tail_section


def render_transcript(
        messages: list[Message], *,
        include_tool_content: bool = True,
        include_thinking: bool = True,
    ) -> str:
    """Render a transcript as a single blob of text. Merely sending the
        full conversation history results in confusion and continuation
        behavior rather than compaction. Optionally drop tool content
        and/or thinking tokens to help recover from errors due to
        context window exhaustion.
    """
    blocks = []
    for m in messages:
        if m.is_compaction:
            blocks.append(f'[previous summary] {m.content}')
        elif m.role is Role.USER:
            blocks.append(f'[user] {m.content}')
        elif m.role is Role.SYSTEM:
            blocks.append(f'[system] {m.content}')
        elif m.role is Role.ASSISTANT:
            block = ''
            if include_thinking and m.thinking:
                block = f'[thinking] {m.thinking}\n'
            if m.content:
                block += f'[assistant] {m.content}'
            for tc in m.tool_calls or []:
                args = json.dumps(tc.function.arguments)
                if  (   not include_tool_content
                        and len(args) > DIGEST_MAX_VALUE_CHARS
                    ):
                    args = args[:DIGEST_MAX_VALUE_CHARS] + '...'
                block += f'\n[called {tc.function.name}] {args}'
            blocks.append(block)
        elif m.role is Role.TOOL and include_tool_content:
            blocks.append(f'[tool: {m.tool_name}] {m.content}')
    return '\n\n'.join(blocks)


async def compact_messages(
        client: LLMClient, model: str, messages: list[Message],
        adapter: Adapter, tools: list[ToolDefinition] | None = None, **kwargs
    ) -> ChatResponse | GenerateResponse:
    instructions = generate_prompt("COMPACTION", **kwargs)
    transcript = render_transcript(messages)
    request = adapter(
        instructions, [Message(role=Role.USER, content=transcript)],
        tools, model,
    )
    request.stream = False
    if isinstance(request, GenerateRequest):
        return await client.generate(request)
    return await client.chat(request)


def _resolve_compaction_content(
        response: ChatResponse | GenerateResponse | None
    ) -> str:
    """Returns the usable text from a compaction response, preferring
        the response content and falling back to thinking output when
        the content is empty or whitespace-only.
    """
    if isinstance(response, GenerateResponse):
        content, thinking = response.response, response.thinking
    elif isinstance(response, ChatResponse):
        content = response.message.content
        thinking = response.message.thinking
    else:
        return ''
    if content and content.strip():
        return content
    if thinking and thinking.strip():
        logger.warning(
            'compaction response had empty content; using thinking output'
        )
        return thinking
    return ''


def _serialize_recent_user_messages(
        session: SessionProtocol, phase: str
    ) -> str | None:
    """Serialize the five most recent user messages for a phase as a
        JSON list of contents. Returns `None` when the phase has no
        user messages.
    """
    history = session.get_history(phase)
    contents = [
        m.content for m in history if m.role is Role.USER
    ][-5:]
    if not contents:
        return None
    return json.dumps(contents)


async def autocompact(
        session: SessionProtocol, client: LLMClient, phase: str, *,
        debug: bool = False, force: bool = False,
        on_threshold: Callable[[], Awaitable[None]] | None = None,
        **kwargs
    ) -> tuple[Message | None, Exception | None]:
    """Compact old messages for a phase, replacing them with a
        summary message. `force` skips the threshold check, e.g. for
        compaction at a phase transition. Returns a tuple of the
        compaction message and the error, if any. The message is
        `None` when nothing was compacted, and the error is `None`
        when no failure occurred; a failure still produces a
        fallback compaction message, alongside the exception. When
        `debug` is True the first compaction failure is raised
        immediately instead of being retried. `on_threshold` is
        awaited when compaction is about to start, i.e. when the
        threshold is reached or `force` is True.
    """
    if not force and not check_context_threshold(session, phase):
        return None, None

    history = session.get_history(phase)
    if len(history) == 1 and history[0].is_compaction:
        return history[0], None
    messages = get_messages_to_compact(session, phase)
    messages, tail_section = split_oversized_last_message(
        session, phase, messages
    )
    if not messages:
        return None, None
    if  (   tail_section is None
            and len(messages) == 1
            and messages[0].is_compaction
        ):
        return messages[0], None
    if not kwargs.get('request'):
        request = _serialize_recent_user_messages(session, phase)
        if request:
            kwargs['request'] = request
    models_config = session.config.get('models', {})
    model = models_config.get('COMPACTION') or models_config.get('DEFAULT')
    if model is None:
        logger.warning(
            "session config has no compaction model; using "
            f"'{DEFAULT_COMPACTION_MODEL}' placeholder"
        )
        model = DEFAULT_COMPACTION_MODEL
    type_assert(type(model) is str, 'compaction model must be a string')
    adapter_config = session.config.get('adapters', {})
    adapter_name = adapter_config.get(model, 'tool_enabled_chat_adapter')
    value_assert(
        adapter_name in ADAPTERS,
        f"unknown adapter '{adapter_name}' for model '{model}'; "
        f"valid names: {sorted(ADAPTERS)}"
    )
    adapter = ADAPTERS[adapter_name]
    if on_threshold is not None:
        await on_threshold()

    retries = session.config.get(
        'compaction_retries', DEFAULT_COMPACTION_RETRIES
    )
    attempts = max(0, retries) + 1
    _compact = retry_with_backoff(
        max_tries=1 if debug else attempts,
        base_delay=session.config.get(
            'compaction_retry_delay', DEFAULT_COMPACTION_RETRY_DELAY
        ),
        delay_mult=session.config.get(
            'compaction_retry_delay_mult', DEFAULT_COMPACTION_RETRY_DELAY_MULT
        ),
        logger=logger,
    )(compact_messages)
    error: Exception | None = None
    try:
        response = await _compact(client, model, messages, adapter, **kwargs)
    except Exception as e:
        if debug:
            raise
        error = e
        response = None

    content = _resolve_compaction_content(response)
    if not content:
        logger.error(
            'compaction failed after %d attempts; falling back to '
            'truncation message', attempts
        )
        if error is None:
            error = RuntimeError('compaction returned empty content')
        content = COMPACTION_FAILED_MESSAGE
    if tail_section is not None:
        content = f'{content}\n\n{tail_section}'

    sequences = [m.sequence for m in messages]
    session.insert_compaction(model, phase, content, sequences)
    session.reset_token_baseline(phase)
    return Message(
        role=Role.SYSTEM, content=content, model=model, is_compaction=True
    ), error
