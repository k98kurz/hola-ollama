"""
Core agent runner and the semantic port through which it emits all
output and interaction events. The runner never touches a terminal; a
port implementation (console, web, A2A, logging) decides presentation.
"""

from collections.abc import AsyncGenerator
from enum import Enum
from typing import Literal, Protocol
from hola.client import BaseClient
from hola.context import calculate_context_size
from hola.errors import type_assert, value_assert, validated_dataclass
from hola.logger import get_logger, log_method_calls
from hola.permissions import PERM_HOOK_MODES, Permission
from hola.prompts.adapters import (
    tool_enabled_chat_adapter, xml_workaround_chat_adapter
)
from hola.response_fsm import ResponseFSM, ResponseEvent, ResponseState
from hola.session.compaction import autocompact
from hola.session.fsm import WorkflowEvent, WorkflowState
from hola.tools.compat import process_assistant_message
from hola.tools.core import execute_tool_call
from hola.tools.types import ToolCall, ToolDefinition
from hola.types import (
    ChatResponse, ChatResponseChunk, Message, ResponseStats, Role,
    SessionProtocol
)
from hola.workqueue import WorkQueue
import asyncio
import contextlib
import traceback


PermissionDecision = Literal[
    "allow", "allow_once", "deny", "deny_no_input", "deny_busy"
]


class CompactionKind(Enum):
    """What triggered a compaction, passed to port events."""
    THRESHOLD = "threshold"
    MANUAL = "manual"


@validated_dataclass
class CompactJob:
    """A manual compaction request queued for the worker. `request`
        is the optional compaction context argument; `session_id`
        and `phase` are captured at enqueue time so the worker can
        skip a stale job after a session switch.
    """
    request: str | None
    session_id: str
    phase: str


def write_default_model(
        session: SessionProtocol, model: str, *, overwrite: bool = False
    ) -> str:
    """Write `model` as `models.DEFAULT` in the session config and
        persist it. An existing default is kept unless `overwrite`
        is set. Returns the resulting default model name.
    """
    config = session.config
    models = config.get('models', {})
    if overwrite or not models.get('DEFAULT'):
        models['DEFAULT'] = model
    config['models'] = models
    session.config = config
    return models['DEFAULT']


class AgentPort(Protocol):
    """Semantic event surface for an agent runner. The runner decides
        whether something is emitted (policy); the port decides how it
        is presented.
    """
    async def response_start(self) -> None:
        """A streaming response is beginning."""
        ...

    async def thought_start(self) -> None:
        """A thinking block is opening."""
        ...

    async def assistant_thought(self, text: str) -> None:
        """A thinking delta."""
        ...

    async def thought_end(self) -> None:
        """The thinking block is closing."""
        ...

    async def content_start(self) -> None:
        """Assistant content is beginning."""
        ...

    async def assistant_content(self, text: str) -> None:
        """An assistant content delta."""
        ...

    async def tool_call(self, call: ToolCall) -> None:
        """The model issued a tool call."""
        ...

    async def tool_result(self, call: ToolCall, result: str) -> None:
        """A tool produced `result` (display only; verbose-gated)."""
        ...

    async def response_stats(self, stats: ResponseStats) -> None:
        """Final statistics for a completed response."""
        ...

    async def assistant_message(self, message: Message) -> None:
        """A complete sanitized assistant message (non-streaming)."""
        ...

    async def response_end(self) -> None:
        """The response stream is finished."""
        ...

    async def turn_error(self, error: object, detail: str | None) -> None:
        """A turn failed; `detail` is an optional traceback."""
        ...

    async def loop_limit(self, max_tool_calls: int) -> None:
        """The tool-call loop hit `max_tool_calls`."""
        ...

    async def compaction_start(self, kind: CompactionKind) -> None:
        """Compaction began; `kind` is the trigger."""
        ...

    async def compaction_complete(
            self, kind: CompactionKind, tail: int, approx_tokens: int,
            summary: str
        ) -> None:
        """Compaction finished; `summary` is the stored summary text."""
        ...

    async def compaction_error(
            self, kind: CompactionKind, error: str | None
        ) -> None:
        """Compaction failed; `error` is None when no detail exists."""
        ...

    async def compaction_skipped(self, reason: str) -> None:
        """Compaction was skipped for `reason`."""
        ...

    async def replay_history(
            self, system: str | None, messages: list[Message]
        ) -> None:
        """Present sanitized history (system prompt plus messages)."""
        ...

    async def permission_request(
            self, path: str, modes: str
        ) -> PermissionDecision:
        """Ask the user about missing permission bits on `path` and
            return the decision.
        """
        ...

    @property
    def pending(self) -> bool:
        """Whether a permission request is awaiting a decision."""
        ...

    def resolve_pending(self, decision: PermissionDecision) -> bool:
        """Resolve a pending permission request; returns False when
            none is pending.
        """
        ...


@log_method_calls
class AgentRunner:
    """Sequential chat loop fed by an asynchronous input queue,
        emitting semantic events through an `AgentPort`.
    """
    def __init__(
            self, client: BaseClient, port: AgentPort,
            session: SessionProtocol, phase: str, model: str,
            system: str | None = None,
            tools: list[ToolDefinition] | None = None,
            max_tool_calls: int = 999, use_xml: bool = False,
            effort: str | None = None, perm_hook: str | None = None,
        ) -> None:
        """Initialize the runner. A `system` prompt, when given, is
            written into the session config under `phase_instructions`
            for `phase`; when omitted the stored prompt is kept.
            History is loaded from the `session` database under
            `phase` at startup. `model` seeds `models.DEFAULT`.
        """
        self.client = client
        self.port = port
        self.history: list[Message] = []
        self.rollback_buffer: list[Message] = []
        self.queue: WorkQueue[Message | CompactJob] = WorkQueue()
        self._worker_task: asyncio.Task | None = None
        self._bg_tasks: set[asyncio.Task] = set()
        self._last_error: BaseException | None = None
        self.session = session
        self.phase = phase
        tools = tools or []
        type_assert(isinstance(tools, list), "tools must be list[ToolDefinition]")
        type_assert(
            all(isinstance(t, ToolDefinition) for t in tools),
            "tools must be list[ToolDefinition]"
        )
        self.tools = tools
        type_assert(isinstance(max_tool_calls, int), "max_tool_calls must be int")
        value_assert(max_tool_calls > 0, "max_tool_calls must be positive")
        self.max_tool_calls = max_tool_calls
        write_default_model(session, model)
        if system is not None:
            self.system = system
        if effort is not None:
            self.effort = effort
        if perm_hook is not None:
            self.perm_hook = perm_hook
        session.set_permission_hook(self.permission_hook)
        self._register_workflow_hooks()
        self.history.extend(session.get_history(phase))
        self.use_xml = use_xml
        self.response_fsm = ResponseFSM()
        self.steering = False
        self.processing = False

    @property
    def model(self) -> str:
        """The active model name, sourced from `models.DEFAULT` in
            the session config.
        """
        model = self.session.config.get('models', {}).get('DEFAULT')
        type_assert(
            type(model) is str, 'models.DEFAULT missing or not a string'
        )
        return model

    @property
    def system(self) -> str:
        """The system prompt for `phase`, sourced from
            `phase_instructions` in the session config and defaulting
            to the empty string.
        """
        instructions = self.session.config.get('phase_instructions', {})
        return instructions.get(self.phase, "")

    @system.setter
    def system(self, value: str) -> None:
        config = self.session.config
        instructions = config.get('phase_instructions', {})
        instructions[self.phase] = value
        config['phase_instructions'] = instructions
        self.session.config = config

    def _harness_config(self) -> dict[str, object]:
        """The `harness` config entry for `phase`."""
        harness = self.session.config.get('harness', {})
        entry = harness.get(self.phase, {}) if isinstance(harness, dict) else {}
        return entry if isinstance(entry, dict) else {}

    def _set_harness_config(self, key: str, value: object) -> None:
        """Write `key`/`value` into the `harness` config for
            `phase` and persist it.
        """
        config = self.session.config
        raw_harness = config.get('harness', {})
        harness = dict(raw_harness) if isinstance(raw_harness, dict) else {}
        raw_entry = harness.get(self.phase, {})
        entry = dict(raw_entry) if isinstance(raw_entry, dict) else {}
        entry[key] = value
        harness[self.phase] = entry
        config['harness'] = harness
        self.session.config = config

    def _harness_bool(self, key: str, default: bool) -> bool:
        """Read a boolean `harness` config value for `phase`,
            falling back to `default` when unset.
        """
        value = self._harness_config().get(key, default)
        type_assert(isinstance(value, bool), f"harness.{key} must be bool")
        return value

    @property
    def stream_response(self) -> bool:
        """Whether responses stream, sourced from `streaming` in
            the `harness` config for `phase` and defaulting to True.
        """
        return self._harness_bool('streaming', True)

    @stream_response.setter
    def stream_response(self, value: bool) -> None:
        type_assert(isinstance(value, bool), "stream_response must be bool")
        self._set_harness_config('streaming', value)

    @property
    def effort(self) -> str | None:
        """The reasoning effort level, sourced from `effort` in
            the `harness` config for `phase`.
        """
        value = self._harness_config().get('effort')
        type_assert(
            value is None or isinstance(value, str),
            "harness.effort must be str or None"
        )
        return value

    @effort.setter
    def effort(self, value: str | None) -> None:
        type_assert(
            value is None or isinstance(value, str),
            "effort must be str or None"
        )
        value_assert(
            value is None or value.strip() != "", "effort must be non-empty"
        )
        self._set_harness_config('effort', value)

    @property
    def perm_hook(self) -> str:
        """How missing permission bits are handled, sourced from
            `perm_hook` in the `harness` config for `phase` and
            defaulting to `ask`.
        """
        value = self._harness_config().get('perm_hook', 'ask')
        type_assert(isinstance(value, str), "harness.perm_hook must be str")
        value_assert(value in PERM_HOOK_MODES, f"invalid perm_hook: {value!r}")
        return value

    @perm_hook.setter
    def perm_hook(self, value: str) -> None:
        type_assert(isinstance(value, str), "perm_hook must be str")
        value_assert(value in PERM_HOOK_MODES, f"invalid perm_hook: {value!r}")
        self._set_harness_config('perm_hook', value)

    async def permission_hook(
            self, path: str, requested: int, current: int
        ) -> tuple[bool, list[str]]:
        """Handle missing permission bits according to `perm_hook`.
            `deny` refuses without prompting; `allow` approves
            transiently; `ask` delegates to the port, which prompts
            and returns the decision. A plain approval persists the
            new bits on the session.
        """
        if self.perm_hook == "deny":
            return (False, ["permission hook denies request"])
        if self.perm_hook == "allow":
            return (True, [])
        missing = requested & ~current
        modes = "".join(
            letter for letter, bit in (("r", 4), ("w", 2), ("x", 1))
            if missing & bit
        )
        decision = await self.port.permission_request(path, modes)
        if decision == "allow":
            self.session.set_permission(path, Permission(current | requested))
            return (True, [])
        if decision == "allow_once":
            return (True, [])
        if decision == "deny":
            return (False, ["user denied"])
        if decision == "deny_no_input":
            return (False, ["auto-denied: no interactive console"])
        if decision == "deny_busy":
            return (False, ["auto-denied: request already pending"])
        return (False, [f"unknown permission decision: {decision!r}"])

    async def _transition(self, event: ResponseEvent) -> None:
        """Feed one event to the response FSM and emit the port
            events implied by any resulting state change.
        """
        fsm = self.response_fsm
        prev = fsm.current
        await fsm.input(event)
        cur = fsm.current
        if prev is cur:
            return
        if prev is not ResponseState.THINKING:
            if cur is ResponseState.THINKING:
                await self.port.thought_start()
        else:
            await self.port.thought_end()
        if cur is ResponseState.WRITING_CONTENT:
            await self.port.content_start()

    def _register_workflow_hooks(self) -> None:
        """Register the autocompact event hook on the session's
            workflow FSM for the turn and tool-call boundary
            events.
        """
        self.session.state.add_event_hook(
            WorkflowEvent.START_AGENT, self._autocompact_event_hook
        )
        self.session.state.add_event_hook(
            WorkflowEvent.CONTINUE, self._autocompact_event_hook
        )

    async def _autocompact_event_hook(
            self, event, fsm, data: object
        ) -> None:
        """Compacts the phase history when it exceeds the context
            threshold, refreshing runner history when a new
            compaction happened.
        """
        try:
            result, error = await autocompact(
                self.session, self.client, self.phase,
                on_threshold=lambda: self.port.compaction_start(
                    CompactionKind.THRESHOLD
                )
            )
        except Exception:
            get_logger().error("autocompact event hook failed", exc_info=True)
            await self.port.compaction_error(CompactionKind.THRESHOLD, None)
            return
        if error is not None:
            get_logger().error("autocompact failed", exc_info=error)
            await self.port.compaction_error(
                CompactionKind.THRESHOLD, str(error)
            )
        if result is None:
            return
        self.history = self.session.get_history(self.phase)
        self.rollback_buffer.clear()
        await self.port.compaction_complete(
            CompactionKind.THRESHOLD, *self._compact_counts(), result.content
        )

    def _compact_counts(self) -> tuple[int, int]:
        """The (tail message count, approx context tokens) pair for
            compaction notices.
        """
        tail = sum(1 for m in self.history if not m.is_compaction)
        return tail, calculate_context_size(self.history)

    async def _run_compaction(self, job: CompactJob) -> None:
        """Run a queued manual compaction for `job`, skipping it
            when the session or phase changed since it was queued.
        """
        if  (   job.session_id != self.session.session_id
                or job.phase != self.phase
            ):
            await self.port.compaction_skipped(
                "compaction skipped; session changed"
            )
            return
        await self.port.compaction_start(CompactionKind.MANUAL)
        kwargs = {'request': job.request} if job.request else {}
        result, error = await autocompact(
            self.session, self.client, self.phase,
            force=True, **kwargs
        )
        if error is not None:
            await self.port.compaction_error(CompactionKind.MANUAL, str(error))
        if result is None:
            await self.port.compaction_skipped("nothing to compact")
            return
        self.history = self.session.get_history(self.phase)
        self.rollback_buffer.clear()
        await self.port.compaction_complete(
            CompactionKind.MANUAL, *self._compact_counts(), result.content
        )

    async def submit(self, text: str) -> None:
        """Queue a user message for the worker. A new prompt
            invalidates any pending rollback buffer.
        """
        self.rollback_buffer.clear()
        self.queue.put_nowait(Message(role=Role.USER, content=text))

    async def rebind_session(self, session: SessionProtocol) -> None:
        """Switch the active session, seed its default model from
            the current one when unset, reload the phase history
            from it, and reprint the conversation.
        """
        model = self.model
        write_default_model(session, model)
        self.session = session
        session.set_permission_hook(self.permission_hook)
        self._register_workflow_hooks()
        self.port.resolve_pending("deny")
        self.rollback_buffer.clear()
        self.history = session.get_history(self.phase)
        await self.reprint()

    async def run_once(self, text: str) -> BaseException | None:
        """Process one user message through the worker to completion,
            running the full tool loop, then shut the worker down.
            Returns the error that aborted the turn, or None on
            success.
        """
        self._last_error = None
        self.spawn_worker()
        try:
            self.rollback_buffer.clear()
            self.queue.put_nowait(Message(role=Role.USER, content=text))
            await self.queue.join()
        finally:
            await self.shutdown_worker()
        return self._last_error

    async def shutdown_worker(self) -> None:
        """Cancel the worker and any background tasks, then await
            their completion and clear the worker reference.
        """
        self._worker_task.cancel()
        for task in self._bg_tasks:
            task.cancel()

        await asyncio.gather(self._worker_task, return_exceptions=True)

        await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        self._worker_task = None

    def spawn_worker(self) -> asyncio.Task:
        task = asyncio.create_task(self._worker())
        self._worker_task = task

        def done(finished: asyncio.Task) -> None:
            if not finished.cancelled():
                error = finished.exception()
                if error is not None:
                    get_logger().error("Worker died: %s", error)

        task.add_done_callback(done)
        return task

    def cancel_turn(self) -> None:
        """Cancel the running worker and spawn a replacement."""
        self._worker_task.cancel()
        self.spawn_worker()

    def cancel_background(self) -> None:
        """Cancel all background tasks."""
        for task in self._bg_tasks:
            task.cancel()

    def spawn_background(self, coro) -> asyncio.Task:
        """Run `coro` as a tracked background task."""
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    async def _worker(self) -> None:
        """Process queued items one at a time so that history stays
            strictly ordered, streaming assistant output.
        """
        while True:
            item = await self.queue.get()
            self.processing = True
            try:
                if isinstance(item, CompactJob):
                    await self._run_compaction(item)
                else:
                    await self._process_message(item)
            except Exception as error:
                get_logger().error("Worker item failed: %s", error)
                self._last_error = error
                with contextlib.suppress(Exception):
                    await self.port.turn_error(error, None)
            finally:
                self.processing = False
                self.queue.task_done()

    async def _process_message(self, message: Message) -> None:
        """Process one queued user message through the chat and tool
            loop, persisting every message to the session database.
        """
        self.steering = False
        self.history.append(message)
        saved = self.session.add_message(
            self.model, self.phase, message
        )
        message.sequence = saved.sequence
        stream_response = self.stream_response

        i = 0
        while i < self.max_tool_calls:
            if self.steering and not self.queue.empty():
                self.steering = False
                break

            if self.use_xml:
                request = xml_workaround_chat_adapter(
                    phase_instructions=self.system or "",
                    messages=list(self.history),
                    tools=self.tools,
                    model_name=self.model,
                )
            else:
                request = tool_enabled_chat_adapter(
                    phase_instructions=self.system or "",
                    messages=list(self.history),
                    tools=self.tools,
                    model_name=self.model,
                )
            request.stream = stream_response
            request.options.reasoning_effort = self.effort

            try:
                response = await self.client.chat(request)

                if stream_response:
                    assistant = await self._stream_response(response)
                else:
                    assistant = await self._print_response(response)

            except asyncio.CancelledError:
                raise
            except Exception as error:
                get_logger().error("Chat request failed: %s", error)
                self._last_error = error
                self.history.pop()
                self.session.clear_history(
                    phase=self.phase,
                    after_sequence=saved.sequence - 1,
                )
                await self.port.turn_error(error, traceback.format_exc())
                break

            stats = assistant.stats
            self.session.track_measured_tokens(
                self.phase, stats.prompt_tokens if stats else 0
            )
            self.history.append(assistant)
            self.session.add_message(
                self.model, self.phase, assistant
            )

            if not assistant.tool_calls:
                break

            for tc in assistant.tool_calls:
                i += 1
                try:
                    result = await execute_tool_call(
                        tc, self.session, {t.name for t in self.tools}
                    )
                except Exception as error:
                    result = f"Tool execution error: {error}"
                await self.port.tool_result(tc, result)
                tool_message = self.session.add_tool_output(
                    self.model, self.phase, tc.call_id,
                    tc.function.name, result
                )
                self.history.append(tool_message)

            await self.session.state.input(WorkflowEvent.CONTINUE)

        self.steering = False

        if i >= self.max_tool_calls:
            await self.port.loop_limit(self.max_tool_calls)

        next_state = WorkflowEvent.CONTINUE
        if self.session.state.current is WorkflowState.INIT:
            next_state = WorkflowEvent.START_AGENT

        await self.session.state.input(next_state)

    async def _stream_response(
            self, stream: AsyncGenerator[ChatResponseChunk, None],
        ) -> Message:
        """Stream a chat response through the port, returning the
            assistant message. Thinking arrives before content; the
            first content chunk closes thinking and opens the
            assistant prefix.
        """
        await self.port.response_start()
        thinking_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        fsm = self.response_fsm
        fsm.reset()
        stats = ResponseStats()

        try:
            async for chunk in stream:
                thinking = chunk.message.thinking or None
                content = chunk.message.content or ""
                stats += chunk.stats

                if thinking:
                    thinking_parts.append(thinking)
                if thinking:
                    await self._transition(ResponseEvent.WRITE_THOUGHT)
                    if fsm.current is ResponseState.THINKING:
                        await self.port.assistant_thought(thinking)

                if chunk.message.tool_calls and not self.use_xml:
                    await self._transition(ResponseEvent.CALL_TOOL)
                    tool_calls = chunk.message.tool_calls

                    if fsm.current is ResponseState.CALLING_TOOLS:
                        for tc in tool_calls:
                            await self.port.tool_call(tc)

                if content:
                    await self._transition(ResponseEvent.WRITE_CONTENT)
                    if fsm.current is ResponseState.WRITING_CONTENT:
                        await self.port.assistant_content(content)
                        content_parts.append(content)

                if chunk.done:
                    break
        except Exception as e:
            get_logger().error("Streaming response failed: %s", e)
            self._last_error = e
            await self.port.turn_error(e, traceback.format_exc())
        finally:
            await self._transition(ResponseEvent.END_RESPONSE)
            await self.port.response_end()

        if stats.prompt_tokens and stats.prompt_duration:
            stats.prompt_tps = stats.prompt_tokens / stats.prompt_duration
        if stats.output_tokens and stats.output_duration:
            stats.output_tps = stats.output_tokens / stats.output_duration

        thinking = "".join(thinking_parts) or None
        content = "".join(content_parts)
        if self.use_xml:
            content, tool_calls = process_assistant_message(content, self.tools)
        if stats:
            await self.port.response_stats(stats)

        return Message(
            role=Role.ASSISTANT,
            content=content,
            thinking=thinking,
            tool_calls=tool_calls,
            stats=stats,
        )

    async def _print_response(self, response: ChatResponse) -> Message:
        """Emit a non-streaming chat response through the port,
            returning the assistant message.
        """
        thinking = response.message.thinking or None
        content = response.message.content or ""
        if self.use_xml:
            content, tool_calls = process_assistant_message(content, self.tools)
        else:
            tool_calls = response.message.tool_calls or []

        stats = response.stats
        message = Message(
            role=Role.ASSISTANT,
            content=content,
            thinking=thinking,
            tool_calls=tool_calls,
            stats=stats,
        )
        await self.port.assistant_message(message)
        return message

    async def reprint(self) -> None:
        """Replay the history through the port."""
        await self.port.replay_history(self.system or None, self.history)
