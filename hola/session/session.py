"""
Session class for Hola session management.
"""

from collections.abc import Awaitable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from hola.context import estimate_tokens
from hola.errors import type_assert, value_assert
from hola.helpers import get_memory_key, render_tool_result
from hola.permissions import Permission
from hola.session.exceptions import (
    SessionDeleteError,
    SessionError,
    TempFileNotFoundError,
)
from hola.session.models import (
    Message as DBMessage,
    Memory,
    Session as DBSession,
    Task,
    TaskStatus,
)
from hola.session.storage import _get_session_temp_dir, initialize, _get_config
from hola.session.fsm import (
    AsyncFSM as FSM,
    WorkflowFSM,
    WorkflowState,
    WorkflowEvent,
)
from hola.types import Message as OMessage, Role
import logging
import packify
import os
import fnmatch


logger = logging.getLogger(__name__)

MAX_TASK_DESCRIPTION_LENGTH = 200


def _match_path_with_glob(path: str, pattern: str) -> bool:
    """Match path against glob pattern, supporting ** for recursive matching."""
    path_parts = path.split('/')
    pattern_parts = pattern.split('/')

    i = 0
    j = 0

    while i < len(path_parts) and j < len(pattern_parts):
        if pattern_parts[j] == '**':
            if j + 1 == len(pattern_parts):
                return True
            while i < len(path_parts):
                if _match_segment(
                        path_parts[i], pattern_parts[j + 1]
                    ):
                    break
                i += 1
            if i == len(path_parts):
                return False
            i += 1
            j += 2
        elif _match_segment(path_parts[i], pattern_parts[j]):
            i += 1
            j += 1
        else:
            return False

    if j == len(pattern_parts) - 1 and pattern_parts[j] == '**':
        return True

    return i == len(path_parts) and j == len(pattern_parts)


def _match_segment(segment: str, pattern: str) -> bool:
    """Match a single path segment against a pattern."""
    return fnmatch.fnmatch(segment, pattern)


def _db_to_omessage(m: DBMessage) -> OMessage:
    """Convert a stored database message row into an in-memory
        `OMessage`.
    """
    return OMessage(
        m.role, m.content, thinking=m.thinking,
        tool_calls=m.details.get('tool_calls'),
        tokens=m.tokens, estimated_tokens=m.estimated_tokens,
        model=m.model or '', sequence=m.sequence,
        id=m.id, is_compaction=m.is_compaction,
        compacted_by=m.compacted_by, tool_name=m.tool_name,
        call_id=m.call_id, details=m.details,
    )


@dataclass(slots=True)
class Session:
    """Agent session with state management and persistence."""
    session_id: str
    portable: bool
    dbsession: DBSession = field(default=None)
    sequence: int = field(default=0)
    state: FSM | None = field(default=None)
    permissions_hook: Callable[
        [str, int, int], Awaitable[tuple[bool, list[str]]]
    ] | None = field(default=None)
    task_sequences: dict[str, int] = field(default_factory=dict)

    @property
    def name(self) -> str | None:
        """The session's display name."""
        return self.dbsession.name

    @name.setter
    def name(self, val: str | None) -> None:
        self.dbsession.name = val
        self.dbsession.save()

    @property
    def cwd(self) -> str:
        """Current working directory."""
        return self.dbsession.cwd

    def __post_init__(self) -> None:
        initialize(self.portable)

        self.dbsession = DBSession.find(self.session_id) or DBSession.insert({
            'id': self.session_id,
            'cwd': os.getcwd(),
        })
        last_m_list = self.dbsession.messages().query().order_by(
            'sequence', 'desc'
        ).select(['sequence']).take(1)
        if last_m_list:
            last_m = last_m_list[0]
            if last_m.sequence:
                self.sequence = last_m.sequence

        if self.dbsession.state:
            self.load_fsm_data()
        else:
            self.state = WorkflowFSM()
            auto_save = self._create_fsm_autosave_hook()
            for transition in self.state.rules:
                self.state.add_transition_hook(transition, auto_save)

        task_phases = Task.query().equal(
            'session_id', self.session_id
        ).group('phase').select(['phase']).get()

        for row in task_phases:
            last_task = Task.query().equal('session_id', self.session_id).equal(
                'phase', row.data['phase']
            ).order_by('sequence', 'desc').first()
            self.task_sequences[row.data['phase']] = 0
            if last_task:
                self.task_sequences[row.data['phase']] = last_task.sequence

    def add_message(
            self, model: str, phase: str, message: OMessage,
            is_compaction: bool = False,
        ) -> DBMessage:
        """Add a message to conversation history. Returns the saved
            database message.
        """
        self.sequence += 2
        m = DBMessage({
            'session_id': self.session_id,
            'sequence': self.sequence,
            'role': message.role.value,
            'model': model,
            'phase': phase,
            'tool_name': message.tool_name,
            'call_id': message.call_id,
            'content': message.content,
            'thinking': message.thinking,
            'is_compaction': is_compaction,
        })
        details = {}
        if message.tool_calls:
            details = {'tool_calls': message.tool_calls}
        if message.details:
            details = {**details, **message.details}
        m.details = details
        m.estimated_tokens = estimate_tokens(m)
        m.save()
        return m

    def ripple_renumber(self, start_sequence: int, increment: int = 2) -> None:
        """Pulls all messages with a sequence greater than or equal to
            `start_sequence`, adds `increment` to each sequence number,
            then saves them back to the database. Useful for resolving
            collisions during compactions. Updates the cached
            `self.sequence` so later appends cannot collide with the
            shifted messages.
        """
        type_assert(type(start_sequence) is int, 'start_sequence must be int')
        type_assert(type(increment) is int, 'increment must be int')
        messages = self.dbsession.messages().query().greater_or_equal(
            'sequence', start_sequence
        ).order_by('sequence', 'desc').get()
        for m in messages:
            m.sequence += increment
            m.save()
        self.sequence = max(
            self.sequence, max((m.sequence for m in messages), default=0)
        )

    def insert_compaction(
            self, model: str, phase: str, content: str,
            message_sequences: list[int],
        ) -> str:
        """Create a compaction message and mark the given message
            sequences as compacted by it. Returns the compaction
            message ID. The selection must contain at least one
            non-compaction message of the phase; otherwise a
            `ValueError` is raised. When the natural slot after the
            newest selected message is occupied, the messages at and
            above it are rippled forward by 2 to make room.
        """
        value_assert(message_sequences, 'message_sequences cannot be empty')
        non_compaction = self.dbsession.messages().query().equal(
            'phase', phase
        ).is_in(
            'sequence', message_sequences
        ).equal(
            'is_compaction', False
        ).first()
        value_assert(
            non_compaction is not None,
            f"cannot compact only compaction messages for phase "
            f"'{phase}': {message_sequences}"
        )
        candidate = max(message_sequences) + 1
        collision = self.dbsession.messages().query().equal(
            'sequence', candidate
        ).first()
        if collision is not None:
            self.ripple_renumber(candidate)
        m = DBMessage({
            'session_id': self.session_id,
            'sequence': candidate,
            'role': Role.SYSTEM.value,
            'model': model,
            'phase': phase,
            'content': content,
            'is_compaction': True,
        })
        m.estimated_tokens = estimate_tokens(m)
        m.save()

        self.dbsession.messages().query().equal(
            'phase', phase
        ).is_in(
            'sequence', message_sequences
        ).update({'compacted_by': m.id})

        return m.id

    def get_history(
            self, phase: str | None = None, model: str | None = None,
            limit: int | None = None, only_since_last_compaction: bool = True
        ) -> list[OMessage]:
        """Get conversation history, optionally filtered by phase and
            model. `only_since_last_compaction` is only effective if
            `phase` is provided; by default, if `phase` is provided,
            `only_since_last_compaction` should be True and should
            return the most recent compaction for the phase and the
            messages that followed.
        """
        sqb = self.dbsession.messages().query().order_by('sequence', 'desc')
        last_compaction = None
        if model is not None:
            sqb.equal('model', model)
        if phase is not None:
            sqb.equal('phase', phase)
            if only_since_last_compaction:
                sqb2 = self.dbsession.messages().query()
                sqb2.equal('phase', phase).order_by('sequence', 'desc')
                if model is not None:
                    sqb2.equal('model', model)
                last_compaction = sqb2.equal('is_compaction', True).first()
                if last_compaction:
                    sqb.greater('sequence', last_compaction.sequence)

        results = sqb.take(limit) if limit else sqb.get()
        if last_compaction:
            results.append(last_compaction)

        msgs = [_db_to_omessage(m) for m in results]
        msgs.reverse()
        return msgs

    def clear_history(
            self, phase: str | None = None, after_sequence: int | None = None
        ) -> None:
        """Clear conversation history, optionally only for a specific
            phase or beyond a specific sequence number.
        """
        sqb = self.dbsession.messages().query()
        if phase:
            sqb.equal('phase', phase)
        if after_sequence is not None:
            sqb.greater('sequence', after_sequence)
        sqb.delete()
        if phase is None and after_sequence is None:
            self.sequence = 0
        elif phase is None:
            self.sequence = after_sequence
        self.reset_token_baseline(phase)

    def restore_messages(
            self, phase: str, messages: list[OMessage]
        ) -> None:
        """Re-insert previously deleted message rows for `phase`,
            preserving their original ids, sequences, and compaction
            marks. Assumes nothing with a colliding sequence has been
            appended since the rows were deleted.
        """
        for m in messages:
            dbm = DBMessage({
                'id': m.id,
                'session_id': self.session_id,
                'sequence': m.sequence,
                'role': m.role.value,
                'model': m.model or None,
                'phase': phase,
                'tool_name': m.tool_name,
                'call_id': m.call_id,
                'estimated_tokens': m.estimated_tokens,
                'tokens': m.tokens,
                'content': m.content,
                'thinking': m.thinking,
                'compacted_by': m.compacted_by,
                'is_compaction': m.is_compaction,
            })
            details = {}
            if m.tool_calls:
                details = {'tool_calls': m.tool_calls}
            if m.details:
                details = {**details, **m.details}
            dbm.details = details
            dbm.save()
        self.sequence = max(
            self.sequence, max((m.sequence for m in messages), default=0)
        )

    def clear_compacted_marks(self, compaction_id: str) -> None:
        """Clear the `compacted_by` column on every message marked
            as compacted by the given compaction message ID.
        """
        value_assert(compaction_id, 'compaction_id cannot be empty')
        self.dbsession.messages().query().equal(
            'compacted_by', compaction_id
        ).update({'compacted_by': None})

    def get_compacted_marks(self, compaction_id: str) -> list[str]:
        """Return the IDs of the message rows marked as compacted
            by the given compaction message ID.
        """
        value_assert(compaction_id, 'compaction_id cannot be empty')
        rows = self.dbsession.messages().query().equal(
            'compacted_by', compaction_id
        ).select(['id']).get()
        return [row.id for row in rows]

    def set_compacted_marks(
            self, compaction_id: str, message_ids: list[str]
        ) -> None:
        """Set the `compacted_by` column of the message rows with
            the given IDs to the compaction message ID.
        """
        value_assert(compaction_id, 'compaction_id cannot be empty')
        value_assert(message_ids, 'message_ids cannot be empty')
        self.dbsession.messages().query().is_in(
            'id', message_ids
        ).update({'compacted_by': compaction_id})

    def add_tool_output(
            self, model: str, phase: str, call_id: str,
            tool_name: str, result: object
        ) -> OMessage:
        """Store a tool result for `call_id` as a `Role.TOOL` message
            of `phase` whose content is `render_tool_result(result)`.
            Returns the stored message with its sequence set.
        """
        message = OMessage(
            role=Role.TOOL, content=render_tool_result(result),
            tool_name=tool_name, call_id=call_id, details={'result': result}
        )
        saved = self.add_message(model, phase, message)
        message.sequence = saved.sequence
        message.id = saved.id
        return message

    def get_tool_output(self, call_id: str) -> OMessage | None:
        """Get the stored tool message for `call_id`, or `None`."""
        m = self.dbsession.messages().query().equal(
            'call_id', call_id
        ).first()
        return _db_to_omessage(m) if m else None

    def list_tool_outputs(self) -> dict[str, OMessage]:
        """Get every stored tool message as a dict keyed by
            `call_id`.
        """
        sqb = self.dbsession.messages().query().equal(
            'role', Role.TOOL.value
        )
        return {m.call_id: _db_to_omessage(m) for m in sqb.get()}

    def _create_fsm_autosave_hook(self) -> Callable:
        session = self
        def auto_save(transition, context, data):
            if session.dbsession is None:
                return
            session.dbsession.state = session.state.pack()
            session.dbsession.save()
        return auto_save

    def set_fsm(self, fsm: FSM) -> None:
        """Replace the current FSM instance with a new one."""
        self.state = fsm

        auto_save = self._create_fsm_autosave_hook()
        for transition in self.state.rules:
            self.state.add_transition_hook(transition, auto_save)

        self.dbsession.state = self.state.pack()
        self.dbsession.save()

    def load_fsm_data(
            self, fsm_class: type[FSM] = WorkflowFSM, inject: dict = {}
        ) -> None:
        """Load FSM from storage with provided inject dependencies."""
        if not self.dbsession.state:
            raise SessionError("No FSM data found in session")
        self.state = fsm_class.unpack(
            self.dbsession.state, inject={**globals(), **inject}
        )

        auto_save = self._create_fsm_autosave_hook()
        for transition in self.state.rules:
            self.state.add_transition_hook(transition, auto_save)

    def save_fsm_data(self) -> None:
        """Save FSM state to storage."""
        if not self.state:
            raise SessionError("No FSM instance to save")
        self.dbsession.state = self.state.pack()
        self.dbsession.save()

    def set_metadata(self, key: str, value: object) -> None:
        """Set metadata key-value pair."""
        metadata = self.dbsession.metadata
        metadata[key] = value
        self.dbsession.metadata = metadata
        self.dbsession.save()

    def unset_metadata(self, *keys: str) -> None:
        """Unset the specified metadata keys if they exist."""
        if not any([k in self.dbsession.metadata for k in keys]):
            return
        metadata = self.dbsession.metadata
        for k in set(keys):
            if k in metadata:
                del metadata[k]
        self.dbsession.metadata = metadata
        self.dbsession.save()

    def get_metadata(
            self, key: str, default: object = None
        ) -> object:
        """Get metadata value by key."""
        return self.dbsession.metadata.get(key, default)

    def list_metadata(self) -> dict[str, object]:
        """List all metadata."""
        return self.dbsession.metadata

    @property
    def config(self) -> dict[str, object]:
        """The config dict for the session."""
        return self.dbsession.config

    @config.setter
    def config(self, val: dict) -> None:
        config = self.dbsession.config
        for k, v in val.items():
            config[k] = v
        self.dbsession.config = config
        self.dbsession.save()

    def unset_config(self, *keys: str) -> None:
        """Unset the given config keys if they exist."""
        if not any([k in self.dbsession.config for k in keys]):
            return
        config = self.dbsession.config
        for k in set(keys):
            if k in config:
                del config[k]
        self.dbsession.config = config
        self.dbsession.save()

    def set_token_baseline(
            self, phase: str, tokens: int, sequence: int
        ) -> None:
        """Sets the measured token baseline for a given phase: the
            total prompt token count measured for a request whose
            prompt covered every persisted message up to `sequence`.
            Used in context management.
        """
        if 'token_baselines' not in self.state.context:
            self.state.context['token_baselines'] = {}
        self.state.context['token_baselines'][phase] = {
            'tokens': tokens, 'sequence': sequence,
        }
        self.save_fsm_data()

    def get_token_baseline(self, phase: str) -> tuple[int, int]:
        """Gets the measured token baseline for a given phase as a
            `(tokens, sequence)` pair; `(0, 0)` when no baseline is
            set. Used in context management.
        """
        token_baselines = self.state.context.get('token_baselines', {})
        baseline = token_baselines.get(phase) or {}
        return baseline.get('tokens', 0), baseline.get('sequence', 0)

    def reset_token_baseline(self, phase: str | None = None) -> None:
        """Removes the measured token baseline for a given phase, or
            for all phases when `phase` is None, e.g. after the
            history has been compacted or cleared. Used in context
            management.
        """
        token_baselines = self.state.context.get('token_baselines', {})
        if phase is None:
            if token_baselines:
                token_baselines.clear()
                self.save_fsm_data()
        elif phase in token_baselines:
            del token_baselines[phase]
            self.save_fsm_data()

    def track_measured_tokens(self, phase: str, measured: int) -> None:
        """Assigns a measured prompt token count to the phase's
            persisted messages. The first call for a phase anchors a
            token baseline; later calls distribute the difference
            between the measurement and the running tally across the
            messages with no measured `tokens` yet.
        """
        if not measured:
            return
        messages = self.get_history(phase)
        base_tokens, base_sequence = self.get_token_baseline(phase)
        if not base_tokens:
            latest = max((m.sequence for m in messages), default=0)
            self.set_token_baseline(phase, measured, latest)
            return
        tally = base_tokens + sum(
            m.tokens for m in messages if m.sequence > base_sequence
        )
        difference = measured - tally
        unassigned = [
            m for m in messages if m.sequence > base_sequence and not m.tokens
        ]
        if difference <= 0 or not unassigned:
            return
        total_estimated = sum(m.estimated_tokens for m in unassigned)
        remaining = difference
        for i, m in enumerate(unassigned):
            if i == len(unassigned) - 1:
                share = remaining
            elif total_estimated:
                share = round(difference * m.estimated_tokens / total_estimated)
            else:
                share = remaining // (len(unassigned) - i)
            share = min(share, max(0, remaining))
            remaining -= share
            dbm = self.dbsession.messages().query().equal('id', m.id).first()
            dbm.tokens = share
            dbm.save()

    def memorize(self, key: str, value: object) -> None:
        """Memorize a key-value pair."""
        value_assert('.' not in key, f"Cannot save memory with dot in key ({key}).")
        memory = self.dbsession.memories().query().equal('name', key).first()

        if memory:
            memory.content = value
            memory.save()
        else:
            memory = Memory({
                'id': Memory.generate_id(),
                'session_id': self.session_id,
                'name': key,
            })
            memory.content = value
            memory.save()

    def recall(self, key: str) -> object:
        """Recall a memorized value by key."""
        memory = self.dbsession.memories().query().equal('name', key).first()
        if memory:
            return memory.content
        return None

    def forget(self, key: str) -> bool:
        """Forget a memorized key-value pair.
            Returns `True` if deleted, `False` if no memory was found.
        """
        memory = self.dbsession.memories().query().equal('name', key).first()
        if memory:
            memory.delete()
            return True
        return False

    def list_memories(self) -> list[str]:
        """List all memorized key names."""
        return [
            mem.name
            for mem in self.dbsession.memories().query().get()
        ]

    def create_temp_file(
            self, filename: str, content: bytes | str
        ) -> Path:
        """Create a temporary file in the session's temp directory.
            Returns the full path to the created file.
        """
        temp_dir = _get_session_temp_dir(self.session_id, self.portable)
        temp_dir.mkdir(parents=True, exist_ok=True)

        file_path = temp_dir / filename
        try:
            if isinstance(content, str):
                file_path.write_text(content)
            else:
                file_path.write_bytes(content)
        except OSError as e:
            raise SessionError(f"Failed to create temp file: {e}")

        return file_path

    def read_temp_file(self, filename: str) -> bytes:
        """Read a temporary file as bytes."""
        temp_dir = _get_session_temp_dir(self.session_id, self.portable)
        file_path = temp_dir / filename

        if not file_path.exists():
            raise TempFileNotFoundError(f"Temp file not found: {filename}")

        try:
            return file_path.read_bytes()
        except OSError as e:
            raise SessionError(f"Failed to read temp file: {e}")

    def delete_temp_file(self, filename: str) -> None:
        """Delete a temporary file."""
        temp_dir = _get_session_temp_dir(self.session_id, self.portable)
        file_path = temp_dir / filename

        if not file_path.exists():
            raise TempFileNotFoundError(f"Temp file not found: {filename}")

        try:
            file_path.unlink()
        except OSError as e:
            raise SessionError(f"Failed to delete temp file: {e}")

    def list_temp_files(self) -> list[str]:
        """List all temporary files in the session's temp directory."""
        temp_dir = _get_session_temp_dir(self.session_id, self.portable)

        if not temp_dir.exists():
            return []

        return [f.name for f in temp_dir.iterdir() if f.is_file()]

    def delete(self) -> None:
        """Delete session and its storage."""
        from hola.session.storage import delete_session
        delete_session(self.session_id, self.portable)
        self.dbsession = None

    def resolve_permission(self, path: Path | str) -> Permission:
        """Resolve the permission granted to a path without prompting.
            Checks exact matches, glob patterns (most specific first),
            and parent inheritance, falling back to defaults: full
            access in the session temp dir, read-only in the cwd, and
            nothing elsewhere.
        """
        path_obj = Path(path).absolute()
        path_str = str(path_obj)
        files = self.dbsession.permissions.get('files', {})

        if path_str in files:
            return files[path_str]

        sorted_patterns = sorted(
            files.items(), key=lambda x: (-len(x[0]), x[0])
        )
        for pattern, perm in sorted_patterns:
            if _match_path_with_glob(path_str, pattern):
                return perm

        check_path = path_obj.parent
        while check_path != check_path.parent:
            check_str = str(check_path)
            if check_str in files:
                return files[check_str]
            for pattern, perm in sorted_patterns:
                if _match_path_with_glob(check_str, pattern):
                    return perm
            check_path = check_path.parent

        temp_dir_str = str(_get_config(self.portable).path(
            f"sessions/{self.session_id}/temp"
        ))
        if path_str.startswith(temp_dir_str):
            return Permission(7)
        if self.dbsession.cwd and path_str.startswith(self.dbsession.cwd):
            return Permission(4)
        return Permission(0)

    async def get_file_permission(
            self, path: Path | str, requested: int = 7
        ) -> Permission:
        """Get effective permission for a path. Resolves the granted
            permission statically via `resolve_permission`; if any of
            the `requested` bits are missing, the permission hook is
            awaited to approve them. On denial the granted permission
            is returned and the denial reasons are logged.
        """
        granted = self.resolve_permission(path)
        missing = requested & ~granted.value
        if missing == 0:
            return granted
        if self.permissions_hook is not None:
            path_str = str(Path(path).absolute())
            allowed, denial_reasons = await self.permissions_hook(
                path_str, requested, granted.value
            )
            if allowed:
                return Permission(granted.value | requested)
            logger.warning(
                "Permission denied for %s (missing bits %d): %s",
                path_str, missing, "; ".join(denial_reasons),
            )
        return granted

    def set_permission(self, path: str, permission: Permission) -> None:
        """Add or update permission for a path pattern."""
        normalized_path = str(Path(path).absolute())
        perms = self.dbsession.permissions
        if 'files' not in perms:
            perms['files'] = {}
        perms['files'][normalized_path] = permission
        self.dbsession.permissions = perms
        self.dbsession.save()

    def remove_permission(self, path: str) -> bool:
        """Remove permission entry for a path pattern. Returns True
            when an entry was actually deleted, False otherwise.
        """
        normalized_path = str(Path(path).absolute())
        perms = self.dbsession.permissions
        if 'files' in perms and normalized_path in perms['files']:
            del perms['files'][normalized_path]
            self.dbsession.permissions = perms
            self.dbsession.save()
            return True
        return False

    def set_permission_hook(
            self,
            func: Callable[
                [str, int, int], Awaitable[tuple[bool, list[str]]]
            ] | None,
        ) -> None:
        """Register or clear the permission hook."""
        self.permissions_hook = func

    @property
    def file_permissions(self) -> dict[str, dict[str, bool]]:
        """Get all file permissions as a simple dict format."""
        perms = self.dbsession.permissions.get('files', {})
        return {
            path: {
                'read': bool(perm.value & 4),
                'write': bool(perm.value & 2),
                'execute': bool(perm.value & 1),
            }
            for path, perm in perms.items()
        }

    def get_allowed_modules(self) -> list[str]:
        """Return list of allowed Python modules."""
        perms = self.dbsession.permissions
        return perms.get('modules', [])

    def set_allowed_modules(self, mods: list[str]) -> None:
        """Store allowed Python modules."""
        perms = self.dbsession.permissions
        perms['modules'] = mods
        self.dbsession.permissions = perms
        self.dbsession.save()

    def add_task(
            self, phase: str, description: str, notes: str | None = None
        ) -> Task:
        """Create a new task with pending status. Returns the created task."""
        phase = phase.upper()
        if not description or not description.strip():
            raise ValueError("Task description cannot be empty")
        if len(description) > MAX_TASK_DESCRIPTION_LENGTH:
            raise ValueError(
                f"Task description cannot exceed "
                f"{MAX_TASK_DESCRIPTION_LENGTH} characters "
                f"(got {len(description)}). Shorten the description, "
                f"move details into the notes, and call add_task again."
            )
        self.task_sequences[phase] = self.task_sequences.get(phase, 0) + 1
        sequence = self.task_sequences[phase]

        memory_key = None
        if notes is not None and notes.strip():
            memory_key = get_memory_key(f"{phase} {sequence}")
            self.memorize(memory_key, notes)

        task = Task({
            'id': Task.generate_id(),
            'session_id': self.session_id,
            'sequence': sequence,
            'status': TaskStatus.PENDING.value,
            'phase': phase,
            'description': description,
            'memory_key': memory_key,
        })
        task.save()
        return task

    def get_task(self, phase: str, sequence: int) -> Task | None:
        """Get a task by phase and sequence number."""
        phase = phase.upper()
        return Task.query().equal('session_id', self.session_id).equal(
            'phase', phase
        ).equal('sequence', sequence).first()

    def list_tasks(
            self, phase: str | None = None, status: str | None = None
        ) -> list[Task]:
        """List tasks, optionally filtered by phase and/or status."""
        qb = Task.query().equal('session_id', self.session_id)
        if phase:
            qb.equal('phase', phase.upper())
        if status:
            qb.equal('status', status.upper())
        return qb.order_by('sequence', 'asc').get()

    def move_task(
            self, phase: str, old_sequence: int, new_sequence: int
        ) -> list[str]:
        """Move a task to a new sequence number, renumbering affected tasks."""
        phase = phase.upper()
        if old_sequence == new_sequence:
            return []

        tasks = Task.query().equal('session_id', self.session_id).equal(
            'phase', phase
        ).order_by('sequence', 'asc').get()

        task_map = {t.sequence: t for t in tasks}
        if old_sequence not in task_map:
            return []

        moved_task = task_map[old_sequence]
        changes = []
        descriptions = {t.sequence: t.description for t in tasks}

        assignments = []
        if new_sequence < old_sequence:
            for seq in range(new_sequence, old_sequence):
                task = task_map.get(seq)
                if task:
                    old_seq = task.sequence
                    assignments.append((task, seq + 1))
                    changes.append(
                        f"{descriptions[old_seq]}: {old_seq}->{seq + 1}"
                    )
            assignments.append((moved_task, new_sequence))
            changes.append(
                f"{descriptions[old_sequence]}: "
                f"{old_sequence}->{new_sequence}"
            )
        else:
            for seq in range(old_sequence + 1, new_sequence + 1):
                task = task_map.get(seq)
                if task:
                    old_seq = task.sequence
                    assignments.append((task, seq - 1))
                    changes.append(
                        f"{descriptions[old_seq]}: {old_seq}->{seq - 1}"
                    )
            assignments.append((moved_task, new_sequence))
            changes.append(
                f"{descriptions[old_sequence]}: "
                f"{old_sequence}->{new_sequence}"
            )

        self._renumber_tasks(phase, assignments)

        self.task_sequences[phase] = max(max(task_map), new_sequence)

        return changes

    def _renumber_tasks(
            self, phase: str, assignments: list[tuple[Task, int]]
        ) -> None:
        """Apply new sequence numbers to tasks, migrating each task's
            memo entry to the key for its new sequence. Reads all memo
            values first so the shifts do not clobber one another, then
            writes all new keys before forgetting old ones so an
            interruption leaves orphaned duplicates, not lost data.
        """
        memos = {
            task.memory_key: self.recall(task.memory_key)
            for task, _ in assignments if task.memory_key
        }
        new_keys = set()
        for task, new_seq in assignments:
            if task.memory_key:
                old_key = task.memory_key
                value = memos[old_key]
                task.memory_key = get_memory_key(f"{phase} {new_seq}")
                new_keys.add(task.memory_key)
                if value is not None:
                    self.memorize(task.memory_key, value)
            task.sequence = new_seq
            task.save()
        for old_key in memos:
            if old_key not in new_keys:
                self.forget(old_key)

    def delete_task(self, phase: str, sequence: int) -> None:
        """Delete a task by phase and sequence number."""
        phase = phase.upper()
        task = self.get_task(phase, sequence)
        if task:
            if task.memory_key:
                self.forget(task.memory_key)
            task.delete()

    def complete_task(
            self, phase: str, sequence: int, result: str | None = None
        ) -> None:
        """Mark a task as completed, optionally storing result in memory."""
        phase = phase.upper()
        task = self.get_task(phase, sequence)
        if task:
            task.status = TaskStatus.COMPLETED
            if result is not None and result.strip():
                memory_key = get_memory_key(f"{phase} {sequence}")
                task.memory_key = memory_key
                memo = self.recall(memory_key)
                if not memo:
                    memo = {}
                if not isinstance(memo, dict):
                    memo = {"notes": memo}
                memo["completion"] = result
                self.memorize(memory_key, memo)
            task.save()

    def accept_task(self, phase: str, sequence: int) -> None:
        """Mark a task as accepted."""
        phase = phase.upper()
        task = self.get_task(phase, sequence)
        if task:
            task.status = TaskStatus.ACCEPTED
            task.save()

    def reject_task(self, phase: str, sequence: int, reason: str) -> None:
        """Mark a task as rejected and store reason in memory."""
        phase = phase.upper()
        task = self.get_task(phase, sequence)
        if task:
            task.status = TaskStatus.REJECTED
            if reason is not None and reason.strip():
                memory_key = get_memory_key(f"{phase} {sequence}")
                task.memory_key = memory_key
                memo = self.recall(memory_key)
                if not memo:
                    memo = {}
                if not isinstance(memo, dict):
                    memo = {"notes": memo}
                memo["rejection"] = reason
                self.memorize(memory_key, memo)
            task.save()

    def accept(self) -> None:
        """Mark the workflow as accepted by the reviewer agent."""
        self.state.context['status'] = 'accepted'
        if 'reject_reason' in self.state.context:
            del self.state.context['reject_reason']
        self.save_fsm_data()

    def reject(self, reason: str) -> None:
        """Mark the workflow as rejected with a reason by the review agent."""
        self.state.context['status'] = 'rejected'
        self.state.context['reject_reason'] = reason
        self.save_fsm_data()
