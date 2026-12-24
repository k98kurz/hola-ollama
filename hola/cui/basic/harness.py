from .ainput import (
    BlockRequest, Console, RED, MAGENTA, BLUE, GREEN, CYAN, RESET, YELLOW
)
from .commands import CompactJob, register_slash_commands, write_default_model
from .response_fsm import ResponseFSM, ResponseEvent, ResponseState
from .workqueue import WorkQueue
from collections.abc import AsyncGenerator
from logging import getLogger
from typing import Awaitable, Callable
from hola.client import BaseClient
from hola.context import calculate_context_size
from hola.errors import type_assert, value_assert
from hola.helpers import render_tool_call, render_tool_result
from hola.logger import get_logger, log_method_calls
from hola.permissions import PERM_HOOK_MODES, Permission
from hola.prompts.adapters import (
    tool_enabled_chat_adapter, xml_workaround_chat_adapter
)
from hola.session.compaction import autocompact
from hola.session.fsm import WorkflowEvent, WorkflowState
from hola.tools.compat import process_assistant_message
from hola.tools.core import execute_tool_call
from hola.tools.types import ToolCall, ToolDefinition
from hola.types import (
    ChatResponse, ChatResponseChunk, Message, ResponseStats, RollbackEntry,
    Role, SessionProtocol
)
import asyncio
import contextlib
import traceback


logger = getLogger(__name__)

AGENT_PHASE = "AGENT"


@log_method_calls
class ChatHarness:
    """Sequential chat loop fed by an asynchronous input queue."""
    def __init__(
            self, client: BaseClient, model: str, console: Console,
            system: str | None = None, show_thinking: bool | None = None,
            tools: list[ToolDefinition] | None = None,
            max_tool_calls: int = 999, *,
            session: SessionProtocol, use_xml: bool = False,
            phase: str = AGENT_PHASE, effort: str | None = None,
            perm_hook: str | None = None,
        ) -> None:
        """Initialize the harness. A `system` prompt, when given, is
            written into the session config under
            `phase_instructions` for `phase`, overwriting any stored
            value; when omitted the stored prompt is kept. History
            is loaded from the `session` database under `phase` at
            startup and every message is persisted as it is produced.
            `model` seeds `models.DEFAULT` in the session config when
            unset; the config is the single source of truth for the
            active model. `show_thinking`, `effort`, and `perm_hook`,
            when given, are written into the session's `harness`
            configuration for `phase`, overwriting any stored value;
            when omitted the stored values are kept.
        """
        self.client = client
        self.console = console
        self.history: list[Message] = []
        self.rollback_buffer: list[RollbackEntry] = []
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
        self._pending_approval: tuple[
            str, int, int, asyncio.Future
        ] | None = None
        write_default_model(session, model)
        if system is not None:
            self.system = system
        if show_thinking is not None:
            self.show_thinking = show_thinking
        if effort is not None:
            self.effort = effort
        if perm_hook is not None:
            self.perm_hook = perm_hook
        self.session.set_permission_hook(self._permission_hook)
        self._register_workflow_hooks()
        self.history.extend(self.session.get_history(self.phase))
        self.use_xml = use_xml
        self.response_fsm = ResponseFSM()
        self._register_response_hooks()
        self.slash_commands = {}
        register_slash_commands(self)
        self._steer = False
        self._processing = False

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
            to the empty string. Assigning to it writes the prompt
            back for `phase`.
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
    def show_thinking(self) -> bool:
        """Whether thinking is shown, sourced from `show_thinking`
            in the `harness` config for `phase` and defaulting to
            True. Assigning writes the value back for `phase`.
        """
        return self._harness_bool('show_thinking', True)

    @show_thinking.setter
    def show_thinking(self, value: bool) -> None:
        type_assert(isinstance(value, bool), "show_thinking must be bool")
        self._set_harness_config('show_thinking', value)

    @property
    def stream_response(self) -> bool:
        """Whether responses stream, sourced from `streaming` in
            the `harness` config for `phase` and defaulting to
            True. Assigning writes the value back for `phase`.
        """
        return self._harness_bool('streaming', True)

    @stream_response.setter
    def stream_response(self, value: bool) -> None:
        type_assert(isinstance(value, bool), "stream_response must be bool")
        self._set_harness_config('streaming', value)

    @property
    def verbose(self) -> bool:
        """Whether verbose output is shown, sourced from `verbose`
            in the `harness` config for `phase` and defaulting to
            False. Assigning writes the value back for `phase`.
        """
        return self._harness_bool('verbose', False)

    @verbose.setter
    def verbose(self, value: bool) -> None:
        type_assert(isinstance(value, bool), "verbose must be bool")
        self._set_harness_config('verbose', value)

    @property
    def show_stats(self) -> bool:
        """Whether stats are shown, sourced from `show_stats` in
            the `harness` config for `phase` and defaulting to
            True. Assigning writes the value back for `phase`.
        """
        return self._harness_bool('show_stats', True)

    @show_stats.setter
    def show_stats(self, value: bool) -> None:
        type_assert(isinstance(value, bool), "show_stats must be bool")
        self._set_harness_config('show_stats', value)

    @property
    def effort(self) -> str | None:
        """The reasoning effort level, sourced from `effort` in
            the `harness` config for `phase` and defaulting to
            None. Assigning writes the value back for `phase`.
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
            defaulting to `ask`. Assigning writes the value back
            for `phase`.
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

    def slash(self, command: str, description: str = ''):
        """Decorator for registering a slash command. Calls
            `register_slash_command` under the hood.
        """
        def wrap(fn: Callable):
            self.register_slash_command(command, fn, description)
            return fn
        return wrap

    def register_slash_command(
            self, command: str,
            fn: Callable[[str], bool | None | Awaitable[bool | None]],
            description: str = ''
        ) -> None:
        """Register an additional slash command. `command` is the name
            without the leading slash; `fn` receives the full command
            line text.
        """
        self.slash_commands[f"/{command}"] = (fn, description)

    async def handle_slash_command(self, text: str) -> bool | None:
        command = text.split()[0]
        if command not in self.slash_commands:
            await self.console.write_stream(
                f"unrecognized slash command: {command}\n" + "\n"
            )
            return
        res = self.slash_commands[command][0](text)
        if asyncio.iscoroutine(res):
            res = await res
        await self.console.write_stream("\n")
        return res

    def resolve_pending_approval(self, decision: str) -> bool:
        """Resolve a pending approval future with `decision`.
            Returns False when no request is pending.
        """
        if self._pending_approval is None:
            return False
        future = self._pending_approval[-1]
        if not future.done():
            future.set_result(decision)
        return True

    async def _permission_hook(
            self, path: str, requested: int, current: int
        ) -> tuple[bool, list[str]]:
        """Handle missing permission bits according to `perm_hook`.
            `deny` refuses without prompting; `allow` approves
            transiently without persisting; `ask` writes a prompt,
            then waits for `/allow`, `/allow once`, or `/deny`, and
            denies at once when the console cannot prompt. A plain
            approval persists the new bits on the session.
        """
        if self.perm_hook == "deny":
            return (False, ["permission hook denies request"])
        if self.perm_hook == "allow":
            return (True, [])
        if not hasattr(self.console, "ainput"):
            return (False, ["no interactive console to prompt"])
        if self._pending_approval is not None:
            return (False, ["another permission request is pending"])
        missing = requested & ~current
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        request = (path, requested, current, future)
        self._pending_approval = request
        try:
            modes = "".join(
                letter for letter, bit in (("r", 4), ("w", 2), ("x", 1))
                if missing & bit
            )
            await self.console.write_line(
                f"Permission request: {modes} on {path} "
                f"(/allow | /allow once | /deny)"
            )
            decision = await future
        finally:
            if self._pending_approval is request:
                self._pending_approval = None
        if decision == "allow":
            self.session.set_permission(path, Permission(current | requested))
            return (True, [])
        if decision == "deny":
            return (False, ["user denied"])
        return (True, [])

    def _register_response_hooks(self) -> None:
        """Register transition hooks on the response FSM for tag and
            prefix side effects.
        """
        for transition in self.response_fsm.rules:
            if transition.on_event == ResponseEvent.WRITE_THOUGHT:
                self.response_fsm.add_transition_hook(
                    transition, self._open_thought_hook
                )
            if transition.from_state is ResponseState.THINKING:
                self.response_fsm.add_transition_hook(
                    transition, self._close_thought_hook
                )
            if transition.on_event is ResponseEvent.WRITE_CONTENT:
                self.response_fsm.add_transition_hook(
                    transition, self._write_prefix_hook
                )
            if  (   transition.on_event is ResponseEvent.CALL_TOOL
                    and transition.from_state in (
                        ResponseState.THINKING, ResponseState.WRITING_CONTENT
                    )
                ):
                self.response_fsm.add_transition_hook(
                    transition, self._call_tool_hook
                )

    async def _open_thought_hook(
            self, transition, context: dict, data: object
        ) -> None:
        if context.get("show_thinking"):
            await context["console"].write_stream(f"{GREEN}<thought>{RESET}\n")

    async def _close_thought_hook(
            self, transition, context: dict, data: object
        ) -> None:
        if context.get("show_thinking"):
            await context["console"].write_stream(f"\n{GREEN}</thought>{RESET}\n")

    async def _write_prefix_hook(
            self, transition, context: dict, data: object
        ) -> None:
        await context["console"].write_stream(f"{GREEN}assistant>{RESET} ")

    async def _call_tool_hook(
            self, transition, context: dict, data: object
        ) -> None:
        if context.get("stream_response"):
            await context["console"].write_stream("\n")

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
            threshold, refreshing harness history when a new
            compaction happened.
        """
        try:
            result, error = await autocompact(
                self.session, self.client, self.phase,
                on_threshold=lambda: self.console.write_stream(
                    "[context] threshold reached; compacting...\n"
                )
            )
        except Exception:
            logger.error("autocompact event hook failed", exc_info=True)
            await self.console.write_stream(
                "[context] compaction error\n"
            )
            return
        if error is not None:
            logger.error("autocompact failed", exc_info=error)
            await self.console.write_stream(
                f"[context] compaction error: {error}\n"
            )
        if result is None:
            return
        self.history = self.session.get_history(self.phase)
        self.rollback_buffer.clear()
        await self.console.write_stream(
            f"[context] history compacted: "
            f"{self.compact_stats(self.history)}\n"
        )
        await self.console.write_stream(result.content, done=True)

    def compact_stats(self, history: list[Message]) -> str:
        """Render stats for a compaction-complete notice: the number
            of messages preserved in the tail after the compaction
            summary and an estimate of the resulting context size.
        """
        tail = sum(1 for m in history if not m.is_compaction)
        noun = "message" if tail == 1 else "messages"
        return (
            f"{tail} {noun} tail preserved, "
            f"~{calculate_context_size(history)} tokens of context"
        )

    async def _run_compaction(self, job: CompactJob) -> None:
        """Run a queued manual compaction for `job`, skipping it
            when the session or phase changed since it was queued.
        """
        if  (   job.session_id != self.session.session_id
                or job.phase != self.phase
            ):
            await self.console.write_stream(
                "compaction skipped; session changed" + "\n"
            )
            return
        await self.console.write_stream("Compacting..." + "\n")
        kwargs = {'request': job.request} if job.request else {}
        result, error = await autocompact(
            self.session, self.client, self.phase,
            force=True, **kwargs
        )
        if error is not None:
            await self.console.write_stream(
                f"compaction error: {error}" + "\n"
            )
        if result is None:
            await self.console.write_stream("nothing to compact" + "\n")
            return
        self.history = self.session.get_history(self.phase)
        self.rollback_buffer.clear()
        await self.console.write_stream(
            "History compacted: "
            + self.compact_stats(self.history) + "\n"
        )
        await self.console.write_stream(result.content + "\n")

    async def submit(self, text: str) -> None:
        """Queue a user message for the worker. A new prompt
            invalidates any pending rollback buffer.
        """
        self.rollback_buffer.clear()
        self.queue.put_nowait(Message(role=Role.USER, content=text))
        await self.console.write_line("\n")

    async def rebind_session(self, session: SessionProtocol) -> None:
        """Switch the active session, seed its default model from
            the current one when unset, reload the phase history
            from it, and reprint the conversation.
        """
        model = self.model
        write_default_model(session, model)
        self.session = session
        session.set_permission_hook(self._permission_hook)
        self._register_workflow_hooks()
        self.resolve_pending_approval("deny")
        self._pending_approval = None
        self.rollback_buffer.clear()
        self.history = session.get_history(self.phase)
        await self.reprint()

    async def run(self) -> None:
        """Read input until `/quit` or EOF. The worker is cancelled
            immediately when input ends. Restored database history
            is reprinted before the input loop starts.
        """
        if self.history:
            await self.reprint()
        self.spawn_worker()

        try:
            while True:
                line = await self.console.ainput()

                if line is None:
                    break

                if isinstance(line, BlockRequest):
                    if await self._handle_block_request():
                        break
                    continue

                line = line.strip()

                if len(line) and line[0] == "/":
                    if await self.handle_slash_command(line):
                        break
                    continue

                if line:
                    await self.submit(line)
        finally:
            await self._shutdown_worker()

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
            await self._shutdown_worker()
        return self._last_error

    async def _shutdown_worker(self) -> None:
        """Cancel the worker and any background tasks, then await
            their completion and clear the worker reference.
        """
        self._worker_task.cancel()
        for task in self._bg_tasks:
            task.cancel()

        await asyncio.gather(self._worker_task, return_exceptions=True)

        await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        self._worker_task = None

    async def _handle_block_request(self) -> bool | None:
        await self.console.write_line(
            "<Block input mode active; use Ctrl-D to submit>"
        )
        block_text = await self.console.ainput_block()
        if block_text is None:
            return
        block_text = block_text.strip()
        if not block_text: return
        if block_text[0] == "/":
            return await self.handle_slash_command(block_text)
        else:
            await self.submit(block_text)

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

    async def _worker(self) -> None:
        """Process queued items one at a time so that history stays
            strictly ordered, streaming assistant output.
        """
        while True:
            item = await self.queue.get()
            self._processing = True
            try:
                if isinstance(item, CompactJob):
                    await self._run_compaction(item)
                else:
                    await self._process_message(item)
            except Exception as error:
                get_logger().error("Worker item failed: %s", error)
                self._last_error = error
                with contextlib.suppress(Exception):
                    await self.console.write_stream(
                        f"{RED}[error] {error}{RESET}\n"
                    )
            finally:
                self._processing = False
                self.queue.task_done()

    async def _process_message(self, message: Message) -> None:
        """Process one queued user message through the chat and tool
            loop, persisting every message to the session database.
        """
        self._steer = False
        self.history.append(message)
        saved = self.session.add_message(
            self.model, self.phase, message
        )
        message.sequence = saved.sequence
        stream_response = self.stream_response

        i = 0
        while i < self.max_tool_calls:
            if self._steer and not self.queue.empty():
                self._steer = False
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
                await self.console.write_stream(
                    f"{RED}[error] {error}{RESET}\n"
                )
                if self.verbose:
                    await self.console.write_stream(
                        f"{MAGENTA}{traceback.format_exc()}{RESET}\n"
                    )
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
                if self.verbose:
                    await self.console.write_stream(
                        f"{YELLOW}"
                        f"<tool name={tc.function.name} "
                        f"callid={tc.call_id}>\n"
                        f"{render_tool_result(result)}\n</tool>{RESET}\n"
                    )
                tool_message = self.session.add_tool_output(
                    self.model, self.phase, tc.call_id,
                    tc.function.name, result
                )
                self.history.append(tool_message)

            await self.session.state.input(WorkflowEvent.CONTINUE)

        self._steer = False

        if i >= self.max_tool_calls:
            await self.console.write_line(
                "[loop]: max_tool_calls reached or exceeded"
            )

        next_state = WorkflowEvent.CONTINUE
        if self.session.state.current is WorkflowState.INIT:
            next_state = WorkflowEvent.START_AGENT

        await self.session.state.input(next_state)

    async def _stream_response(
            self, stream: AsyncGenerator[ChatResponseChunk, None],
        ) -> Message:
        """Stream a chat response to the console, returning the
            assistant message. Thinking arrives before content; the
            first content chunk closes thinking and opens the assistant
            prefix.
        """
        await self.console.write_line("")
        show_thinking = self.show_thinking
        thinking_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        last_chunk: ChatResponseChunk | None = None
        fsm = self.response_fsm
        fsm.context["console"] = self.console
        fsm.context["stream_response"] = self.stream_response
        fsm.context["show_thinking"] = show_thinking
        fsm.reset()
        stats = ResponseStats()

        try:
            async for chunk in stream:
                thinking = chunk.message.thinking or None
                content = chunk.message.content or ""
                stats += chunk.stats

                if thinking:
                    thinking_parts.append(thinking)
                if show_thinking and thinking:
                    await fsm.input(ResponseEvent.WRITE_THOUGHT)
                    if fsm.current is ResponseState.THINKING:
                        await self.console.write_stream(thinking)

                if chunk.message.tool_calls and not self.use_xml:
                    await fsm.input(ResponseEvent.CALL_TOOL)
                    tool_calls = chunk.message.tool_calls

                    tc_lines = []
                    for tc in tool_calls:
                        tc_lines.append(
                            f"{YELLOW}{render_tool_call(tc)}{RESET}"
                        )
                    if fsm.current is ResponseState.CALLING_TOOLS:
                        await self.console.write_stream("\n".join(tc_lines) + "\n")

                if content:
                    await fsm.input(ResponseEvent.WRITE_CONTENT)
                    if fsm.current is ResponseState.WRITING_CONTENT:
                        await self.console.write_stream(content)
                        content_parts.append(content)

                if chunk.done:
                    break
        except Exception as e:
            get_logger().error("Streaming response failed: %s", e)
            self._last_error = e
            await self.console.write_stream(f"{RED}[error] {e}{RESET}\n")
            if self.verbose:
                await self.console.write_stream(
                    f"{MAGENTA}{traceback.format_exc()}{RESET}\n"
                )
        finally:
            await fsm.input(ResponseEvent.END_RESPONSE)
            await self.console.write_stream("", done=True)

        if stats.prompt_tokens and stats.prompt_duration:
            stats.prompt_tps = stats.prompt_tokens / stats.prompt_duration
        if stats.output_tokens and stats.output_duration:
            stats.output_tps = stats.output_tokens / stats.output_duration

        thinking = "".join(thinking_parts) or None
        content = "".join(content_parts)
        if self.use_xml:
            content, tool_calls = process_assistant_message(content, self.tools)
        if self.show_stats and stats:
            await self.console.write_stream(f"[stats] {stats}", done=True)

        return Message(
            role=Role.ASSISTANT,
            content=content,
            thinking=thinking,
            tool_calls=tool_calls,
            stats=stats,
        )

    async def _print_response(self, response: ChatResponse) -> Message:
        """Print a non-streaming chat response to the console, returning
            the assistant message.
        """
        thinking = response.message.thinking or None
        content = response.message.content or ""
        if self.use_xml:
            content, tool_calls = process_assistant_message(content, self.tools)
        else:
            tool_calls = response.message.tool_calls or []

        lines = [""]
        if thinking and self.show_thinking:
            lines.append(
                f"{GREEN}<thought>{RESET}\n{thinking}\n{GREEN}</thought>{RESET}")
            lines.append("")

        if content:
            lines.append(f"{GREEN}assistant>{RESET} {content}")

        for tc in tool_calls:
            lines.append(f"{YELLOW}{render_tool_call(tc)}{RESET}")

        stats = response.stats
        if self.show_stats:
            lines.append(f"[stats] {stats}\n")

        await self.console.write_line("\n".join(lines))

        return Message(
            role=Role.ASSISTANT,
            content=content,
            thinking=thinking,
            tool_calls=tool_calls,
            stats=stats,
        )

    async def reprint(self):
        if self.system:
            await self.console.write_line(f"{BLUE}[system]{RESET} {self.system}\n")
        for m in self.history:
            if m.is_compaction:
                await self.console.write_line(
                    f"{MAGENTA}[compaction]{RESET} {m.content}\n"
                )
            elif m.role is Role.SYSTEM:
                await self.console.write_line(f"{BLUE}[system]{RESET} {m.content}\n")
            elif m.role is Role.USER:
                await self.console.write_line(f"{CYAN}[user]{RESET} {m.content}\n")
            elif m.role is Role.ASSISTANT:
                if m.thinking and self.show_thinking:
                    await self.console.write_line(
                        f"{GREEN}<thought>{RESET}\n{m.thinking}\n"
                        f"{GREEN}</thought>{RESET}\n"
                    )
                if m.content:
                    await self.console.write_line(
                        f"{GREEN}[assistant]{RESET} {m.content}\n"
                    )
                for tc in m.tool_calls or []:
                    await self.console.write_line(
                        f"{YELLOW}{render_tool_call(tc)}{RESET}"
                    )
                if m.stats and self.show_stats:
                    await self.console.write_line(f"[stats] {m.stats}\n")
            elif m.role is Role.TOOL and self.verbose:
                await self.console.write_line(
                    f"{YELLOW}<tool tool_name={m.tool_name} "
                    f"callid={m.call_id}>{m.content}</tool>{RESET}\n"
                )
