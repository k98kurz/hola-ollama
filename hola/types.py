"""
Core types for LLM client interactions.
"""

from __future__ import annotations
from collections.abc import AsyncGenerator, Awaitable
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Protocol, runtime_checkable
from hola.errors import validated_dataclass, type_assert
from hola.permissions import Permission
from hola.tools.types import ToolCall, ToolDefinition
import packify


if TYPE_CHECKING:
    from flying_state_machines import AsyncFSM
    from hola.session.models import Message as DBMessage, Task


__all__ = [
    'Role', 'ResponseStats', 'Message', 'TokenEstimatable', 'SessionProtocol',
    'ResponseStats', 'ChatResponseChunk', 'ChatResponse',
    'ModelInfo', 'ModelMetadata',
    'GenerateChunk', 'GenerateResponse', 'GenerationOptions',
    'ChatRequest', 'GenerateRequest',
    'LLMClient', 'PromptGenerator', 'Adapter',
    'ToolCall', 'ToolDefinition',
]


class Role(Enum):
    """Message role enumeration."""
    SYSTEM = 'system'
    USER = 'user'
    ASSISTANT = 'assistant'
    TOOL = 'tool'


@validated_dataclass
class ResponseStats:
    total_duration: int | float = 0.0
    load_duration: int | float = 0.0
    prompt_tokens: int = 0
    prompt_duration: int | float = 0.0
    output_tokens: int = 0
    output_duration: int | float = 0.0
    prompt_tps: float = 0.0
    output_tps: float = 0.0
    cached_tokens: int = 0

    def __repr__(self) -> str:
        return (
            f"total_duration={self.total_duration:.2f} "
            f"load_duration={self.load_duration:.2f} "
            f"prompt_tokens={self.prompt_tokens} "
            f"cached_tokens={self.cached_tokens} "
            f"prompt_duration={self.prompt_duration:.2f} "
            f"output_tokens={self.output_tokens} "
            f"output_duration={self.output_duration:.2f} "
            f"prompt_tps={self.prompt_tps:.2f} "
            f"output_tps={self.output_tps:.2f}"
        )

    def __add__(self, other: ResponseStats) -> ResponseStats:
        type_assert(
            isinstance(other, ResponseStats),
            f'unsupported type for ResponseStats + {type(other)}'
        )
        return ResponseStats(
            self.total_duration + other.total_duration,
            self.load_duration + other.load_duration,
            self.prompt_tokens + other.prompt_tokens,
            self.prompt_duration + other.prompt_duration,
            self.output_tokens + other.output_tokens,
            self.output_duration + other.output_duration,
            self.prompt_tps or other.prompt_tps,
            self.output_tps or other.output_tps,
            self.cached_tokens + other.cached_tokens,
        )


@validated_dataclass
class Message:
    role: Role
    content: str
    tool_calls: list[ToolCall] | None = None
    thinking: str | None = None
    tokens: int = 0
    estimated_tokens: int = 0
    model: str = ''
    sequence: int = -1
    id: str | None = None
    is_compaction: bool = False
    compacted_by: str | None = None
    tool_name: str | None = None
    call_id: str | None = None
    stats: ResponseStats | None = None
    details: dict | None = None

    def extra_context_chars(self) -> int:
        thinking = len(self.thinking) if self.thinking else 0
        tc = len(packify.pack(self.tool_calls)) if self.tool_calls else 0
        return thinking + tc


@validated_dataclass
class RollbackEntry:
    """A set of messages removed by one rollback, buffered for a
        possible rollforward. `marks` maps each compaction message ID
        among `messages` to the IDs of the rows it had marked as
        compacted, so the exact marks can be restored instead of
        re-deriving them from sequences.
    """
    messages: list[Message]
    marks: dict[str, list[str]]


@runtime_checkable
class TokenEstimatable(Protocol):
    """Protocol for messages that consume context window space
        beyond their `content` string, e.g. thinking blocks or tool
        calls. Used by `hola.context.estimate_tokens`; implemented
        by `Message` and `hola.session.models.Message`.
    """
    @property
    def content(self) -> str:
        """The message content string."""
        ...

    def extra_context_chars(self) -> int:
        """Returns the number of characters of context consumed beyond
            `content`; token conversion is handled by
            `hola.context.estimate_tokens`.
        """
        ...


class SessionProtocol(Protocol):
    """Minimal session interface for tool execution."""
    @property
    def session_id(self) -> str:
        """The unique session identifier."""
        ...

    @property
    def portable(self) -> bool:
        """Whether the session uses portable (CWD-local) storage."""
        ...

    @property
    def name(self) -> str | None:
        """The session's display name."""
        ...

    @name.setter
    def name(self, val: str | None) -> None:
        ...

    @property
    def cwd(self) -> str:
        """Current working directory."""
        ...

    @property
    def file_permissions(self) -> dict[str, dict[str, bool]]:
        """Get all file permissions as a simple dict format."""
        ...

    @property
    def config(self) -> dict[str, object]:
        """Access the session config."""
        ...

    @property
    def state(self) -> AsyncFSM:
        """The session's workflow FSM."""
        ...

    def add_message(
            self, model: str, phase: str, message: Message,
            is_compaction: bool = False,
        ) -> DBMessage:
        """Add a message to conversation history for a phase and
            return the saved message.
        """
        ...

    def add_compaction(
            self, model: str, phase: str, content: str,
            message_ids: list[str],
        ) -> DBMessage:
        """Append a compaction message for `phase` and mark the
            given message rows as compacted by it. Returns the saved
            compaction message.
        """
        ...

    def get_history(
            self, phase: str | None = None, model: str | None = None,
            limit: int | None = None, only_since_last_compaction: bool = True
        ) -> list[Message]:
        """Get conversation history, optionally filtered by phase and
            model. `only_since_last_compaction` is only effective if
            `phase` is provided; by default, if `phase` is provided,
            `only_since_last_compaction` should be True and should
            return the most recent compaction for the phase and the
            messages that followed.
        """
        ...

    def clear_history(
            self, phase: str | None = None, after_sequence: int | None = None
        ) -> None:
        """Clear conversation history, optionally only for a specific
            phase or beyond a specific sequence number.
        """
        ...

    def restore_messages(
            self, phase: str, messages: list[Message]
        ) -> None:
        """Re-insert previously deleted message rows for `phase`,
            preserving their original ids, sequences, and compaction
            marks.
        """
        ...

    def clear_compacted_marks(self, compaction_id: str) -> None:
        """Clear the `compacted_by` column on every message marked
            as compacted by the given compaction message ID.
        """
        ...

    def get_compacted_marks(self, compaction_id: str) -> list[str]:
        """Return the IDs of the message rows marked as compacted
            by the given compaction message ID.
        """
        ...

    def set_compacted_marks(
            self, compaction_id: str, message_ids: list[str],
            phase: str | None = None,
        ) -> None:
        """Set the `compacted_by` column of the message rows with
            the given IDs to the compaction message ID. When `phase`
            is given, rows outside that phase are left untouched.
        """
        ...

    def add_tool_output(
            self, model: str, phase: str, call_id: str,
            tool_name: str, result: object
        ) -> Message:
        """Store a tool result for `call_id` as a `Role.TOOL` message
            of `phase` whose content is the rendered tool result.
            Returns the stored message with its sequence set.
        """
        ...

    def get_tool_output(self, call_id: str) -> Message | None:
        """Get the newest stored tool message for `call_id`, or
            `None`.
        """
        ...

    def list_tool_outputs(self) -> dict[str, Message]:
        """Get every stored tool message as a dict keyed by
            `call_id`, preferring the newest row per call.
        """
        ...

    def resolve_permission(self, path: Path | str) -> Permission:
        """Resolve the permission granted to a path without prompting."""
        ...

    async def get_file_permission(
            self, path: Path | str, requested: int = 7
        ) -> Permission:
        """Get effective permission for a path. Prompts via the
            permission hook for any of the `requested` bits that are
            not already granted.
        """
        ...

    def set_permission(self, path: str, permission: Permission) -> None:
        """Add or update the permission for a path pattern."""
        ...

    def remove_permission(self, path: str) -> bool:
        """Remove the permission entry for a path pattern. Returns
            True when an entry was actually deleted.
        """
        ...

    def set_permission_hook(
            self,
            func: Callable[
                [str, int, int], Awaitable[tuple[bool, list[str]]]
            ] | None,
        ) -> None:
        """Register or clear the permission hook."""
        ...

    def set_token_baseline(
            self, phase: str, tokens: int, sequence: int
        ) -> None:
        """Sets the measured token baseline for a given phase: the
            total prompt token count of a request whose prompt covered
            every persisted message up to `sequence`. Used in context
            management.
        """
        ...

    def get_token_baseline(self, phase: str) -> tuple[int, int]:
        """Gets the measured token baseline for a given phase as a
            `(tokens, sequence)` pair; `(0, 0)` when no baseline is
            set. Used in context management.
        """
        ...

    def reset_token_baseline(self, phase: str | None = None) -> None:
        """Removes the measured token baseline for a given phase, or
            for all phases when `phase` is None. Used in context
            management.
        """
        ...

    def track_measured_tokens(self, phase: str, measured: int) -> None:
        """Assigns a measured prompt token count to the phase's
            persisted messages, anchoring a token baseline on the
            first call for the phase. Used in context management.
        """
        ...

    def memorize(self, key: str, value: object) -> None:
        """Store a key-value pair in session memory."""
        ...

    def recall(self, key: str) -> object:
        """Retrieve a value from session memory by key."""
        ...

    def forget(self, key: str) -> bool:
        """Forget a memorized key-value pair.
            Returns `True` if deleted, `False` if no memory was found.
        """
        ...

    def list_memories(self) -> list[str]:
        """List all memorized key names."""
        ...

    def add_task(
            self, phase: str, description: str, notes: str | None = None
        ) -> Task:
        """Create a new task with pending status and return it."""
        ...

    def get_task(self, phase: str, sequence: int) -> Task | None:
        """Get a task by phase and sequence number."""
        ...

    def list_tasks(
            self, phase: str | None = None, status: str | None = None
        ) -> list[Task]:
        """List tasks, optionally filtered by phase and/or status."""
        ...

    def move_task(
            self, phase: str, old_sequence: int, new_sequence: int
        ) -> list[str]:
        """Move a task to a new sequence number, renumbering affected tasks."""
        ...

    def delete_task(self, phase: str, sequence: int) -> None:
        """Delete a task by phase and sequence number."""
        ...

    def complete_task(
            self, phase: str, sequence: int, result: str | None = None
        ) -> None:
        """Mark a task as completed, optionally storing result in memory."""
        ...

    def accept_task(self, phase: str, sequence: int) -> None:
        """Mark the task as accepted by the review agent."""
        ...

    def reject_task(self, phase: str, sequence: int, reason: str) -> None:
        """Mark the task as rejected with a reason by the review agent."""
        ...

    def accept(self) -> None:
        """Mark the workflow as accepted by the reviewer agent."""
        ...

    def reject(self, reason: str) -> None:
        """Mark the workflow as rejected with a reason by the review agent."""
        ...


@validated_dataclass
class ChatResponseChunk:
    model: str
    message: Message
    done: bool
    done_reason: str | None = None
    stats: ResponseStats | None = None


@validated_dataclass
class ChatResponse:
    model: str
    message: Message
    done: bool
    stats: ResponseStats | None = None

    @property
    def prompt_tokens(self) -> int:
        """The measured prompt token count from `stats`, or 0."""
        return self.stats.prompt_tokens if self.stats else 0

    @property
    def output_tokens(self) -> int:
        """The measured output token count from `stats`, or 0."""
        return self.stats.output_tokens if self.stats else 0


@validated_dataclass
class ModelInfo:
    name: str
    modified_at: str
    size: int
    digest: str


@validated_dataclass
class ModelMetadata:
    model_name: str
    context_length: int
    architecture: str | None = None
    parameter_count: int | None = None
    quantization_level: str | None = None
    family: str | None = None


@validated_dataclass
class GenerateChunk:
    model: str
    response: str
    done: bool
    thinking: str | None = None
    done_reason: str | None = None
    stats: ResponseStats | None = None


@validated_dataclass
class GenerateResponse:
    model: str
    response: str
    done: bool
    thinking: str | None = None
    stats: ResponseStats | None = None

    @property
    def prompt_tokens(self) -> int:
        """The measured prompt token count from `stats`, or 0."""
        return self.stats.prompt_tokens if self.stats else 0

    @property
    def output_tokens(self) -> int:
        """The measured output token count from `stats`, or 0."""
        return self.stats.output_tokens if self.stats else 0


@validated_dataclass
class GenerationOptions:
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    num_predict: int | None = None
    seed: int | None = None
    reasoning_effort: str | None = None


@validated_dataclass
class ChatRequest:
    model: str
    messages: list[Message]
    tools: list[ToolDefinition] | None = None
    stream: bool = True
    options: GenerationOptions | None = None
    keep_alive: str | None = None


@validated_dataclass
class GenerateRequest:
    model: str
    prompt: str
    system: str | None = None
    stream: bool = True
    options: GenerationOptions | None = None
    keep_alive: str | None = None


@runtime_checkable
class LLMClient(Protocol):
    """Protocol for LLM client implementations."""
    async def chat(
            self, request: ChatRequest
        ) -> AsyncGenerator[ChatResponseChunk, None] | ChatResponse:
        """Supports both streaming and non-streaming based on request.stream."""
        ...

    async def generate(
            self, request: GenerateRequest
        ) -> AsyncGenerator[GenerateChunk, None] | GenerateResponse:
        """Supports both streaming and non-streaming based on request.stream."""
        ...

    async def list_models(self) -> list[ModelInfo]:
        """List all available models."""
        ...

    async def get_model_info(self, model: str) -> ModelMetadata:
        """Get metadata about a specific model."""
        ...

    async def close(self) -> None:
        """Close the client and cleanup resources."""
        ...


PromptGenerator = Callable[[...], str] # **kwargs -> str

Adapter = Callable[
    [str, list[Message], list[ToolDefinition] | None, str, str | None],
    ChatRequest | GenerateRequest
]
