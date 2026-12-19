"""
Tests for session management functionality.
"""

from pathlib import Path
from hola.session import (
    Session,
    WorkflowEvent,
    WorkflowFSM,
    WorkflowState,
    create_session,
    delete_session,
    get_session,
    list_sessions,
    session_exists,
)
from hola.session.exceptions import (
    SessionAlreadyExistsError,
    SessionNotFoundError,
    TempFileError,
    TempFileNotFoundError,
)
from hola.session.manager import _generate_session_id
from hola.session.storage import initialize
from hola.types import Message as OMessage, Role, ToolCall
from hola.tools.types import ToolCallFunction
import os
import shutil
import time
import unittest
import asyncio
import packify


MODEL = "granite4.1:3b"

class TestSessionLifecycle(unittest.TestCase):
    """Test cases for session lifecycle management."""
    def setUp(self):
        """Set up test fixtures."""
        initialize(True)
        self.test_tag = f"test_{time.time_ns()}"
        self.test_dir = Path.cwd() / ".hola"

    def tearDown(self):
        """Clean up after tests."""
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)

    def test_session_creation(self):
        """Test session creation with basic params, custom ID, and tag."""
        session = Session("test_session_1", portable=True)
        assert session.session_id == "test_session_1", session.session_id
        assert session.portable is True, session.portable
        assert session.dbsession is not None, session.dbsession
        assert session.dbsession.id == "test_session_1", session.dbsession.id
        session.delete()

        session_id = "my_custom_id_123"
        session = create_session(session_id=session_id, portable=True)
        assert session.session_id == session_id, session.session_id
        session.delete()

        session = create_session(tag=self.test_tag, portable=True)
        session_id = session.session_id
        assert session_id.startswith("20"), session_id
        assert self.test_tag[:8] in session_id, session_id
        retrieved_session = get_session(session_id, portable=True)
        assert retrieved_session.session_id == session_id, (
            retrieved_session.session_id)
        session.delete()

        session_id = "init_test"
        session = Session(session_id, portable=True)
        assert session.dbsession is not None, session.dbsession
        assert session.dbsession.id == session_id, session.dbsession.id
        assert session.sequence == 0, session.sequence
        assert session.dbsession.cwd == os.getcwd(), session.dbsession.cwd
        session.delete()

    def test_session_retrieval(self):
        """Test retrieving existing session and handling not found."""
        session = create_session(portable=True)
        session_id = session.session_id
        retrieved_session = get_session(session_id, portable=True)
        assert retrieved_session.session_id == session_id, (
            retrieved_session.session_id
        )
        session.delete()

        with self.assertRaises(SessionNotFoundError):
            get_session("nonexistent_session", portable=True)

        session = create_session(portable=True)
        session_id = session.session_id
        assert session_exists(session_id, portable=True) is True
        session.delete()
        assert session_exists(session_id, portable=True) is False

    def test_session_listing(self):
        """Test listing sessions when empty and multiple."""
        sessions = list_sessions(portable=True)
        for session_id in sessions:
            delete_session(session_id, portable=True)
        sessions = list_sessions(portable=True)
        assert len(sessions) == 0, len(sessions)

        ids = []
        for i in range(3):
            session_id = f"list_test_{i}"
            create_session(session_id=session_id, portable=True)
            ids.append(session_id)

        sessions = list_sessions(portable=True)
        for session_id in ids:
            assert session_id in sessions, session_id

        for session_id in ids:
            delete_session(session_id, portable=True)

    def test_session_deletion(self):
        """Test deleting session via method and manager, with cleanup."""
        session = Session("del_method_test", portable=True)
        session.delete()
        assert session.dbsession is None, session.dbsession
        assert not session_exists("del_method_test", portable=True), (
            "Session still exists"
        )

        session = create_session(portable=True)
        session_id = session.session_id
        delete_session(session_id, portable=True)
        assert not session_exists(session_id, portable=True), "Session still exists"

        sessions = list_sessions(portable=True)
        assert session_id not in sessions, "Session in list"

        session_id = "temp_dir_test"
        session = Session(session_id, portable=True)
        session.create_temp_file("test.txt", "content")
        temp_dir = Path.cwd() / ".hola" / "sessions" / session_id / "temp"
        assert temp_dir.exists(), temp_dir
        session.delete()
        assert not temp_dir.exists(), temp_dir

        session = Session("temp_files_test", portable=True)
        session.create_temp_file("file1.txt", "content1")
        session.create_temp_file("file2.bin", b"bytes")
        session.delete()
        sessions = list_sessions(portable=True)
        assert "temp_files_test" not in sessions, sessions

    def test_session_errors(self):
        """Test session already exists and not found errors."""
        session_id = "duplicate_id_test"
        session = create_session(session_id=session_id, portable=True)

        with self.assertRaises(SessionAlreadyExistsError):
            create_session(session_id=session_id, portable=True)

        session.delete()

        with self.assertRaises(SessionNotFoundError):
            delete_session("nonexistent_session", portable=True)

    def test_generate_session_id_format(self):
        """Test session ID format matches expected pattern."""
        session_id = _generate_session_id()
        parts = session_id.split("-")

        assert len(parts) == 5, parts
        assert len(parts[0]) == 4, parts[0]
        assert len(parts[1]) == 2, parts[1]
        assert len(parts[2]) == 2, parts[2]
        assert ":" in parts[3], parts[3]
        assert len(parts[4]) == 8, parts[4]


class TestTempFiles(unittest.TestCase):
    """Test cases for temporary file operations."""
    def setUp(self):
        """Set up test fixtures."""
        initialize(True)
        self.session = Session("temp_test", portable=True)

    def tearDown(self):
        """Clean up after tests."""
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)

    def test_crud_operations(self):
        """Test create, read, list, delete with string/bytes content."""
        content_str = "Hello, World!"
        file_path = self.session.create_temp_file("test.txt", content_str)
        assert file_path.exists(), file_path
        assert file_path.read_text() == content_str, file_path.read_text()

        content_bytes = b"\x00\x01\x02\x03\x04\x05"
        file_path = self.session.create_temp_file("test.bin", content_bytes)
        assert file_path.exists(), file_path
        assert file_path.read_bytes() == content_bytes, file_path.read_bytes()

        content = "test content"
        self.session.create_temp_file("read_test.txt", content)
        read_content = self.session.read_temp_file("read_test.txt")
        assert read_content.decode() == content, read_content

        self.session.create_temp_file("file1.txt", "content1")
        self.session.create_temp_file("file2.txt", "content2")
        self.session.create_temp_file("file3.bin", b"bytes")
        files = self.session.list_temp_files()
        assert len(files) == 6, len(files)
        assert "file1.txt" in files, files
        assert "file2.txt" in files, files
        assert "file3.bin" in files, files

        file_path = self.session.create_temp_file("delete.txt", "content")
        self.session.delete_temp_file("delete.txt")
        assert not file_path.exists(), file_path

    def test_error_handling(self):
        """Test file not found errors."""
        with self.assertRaises(TempFileNotFoundError):
            self.session.read_temp_file("nonexistent.txt")

        with self.assertRaises(TempFileNotFoundError):
            self.session.delete_temp_file("nonexistent.txt")

    def test_overwrite_behavior(self):
        """Test overwriting existing file."""
        original = "original content"
        updated = "updated content"

        self.session.create_temp_file("overwrite.txt", original)
        file_path = self.session.create_temp_file("overwrite.txt", updated)

        assert file_path.read_text() == updated, file_path.read_text()

    def test_directory_structure(self):
        """Test lazy temp directory creation."""
        temp_dir = Path.cwd() / ".hola" / "sessions" / self.session.session_id
        self.session.create_temp_file("test.txt", "content")
        assert temp_dir.exists(), temp_dir

        self.session.create_temp_file("file.txt", "content")
        (temp_dir / "subdir").mkdir(parents=True, exist_ok=True)
        files = self.session.list_temp_files()
        assert len(files) == 2, len(files)
        assert "file.txt" in files, files
        assert "test.txt" in files, files

    def test_temp_file_exceptions_exported(self):
        """Test that TempFileNotFoundError and TempFileError are exported."""
        assert TempFileNotFoundError is not None, TempFileNotFoundError
        assert TempFileError is not None, TempFileError


class TestSessionDataStorage(unittest.TestCase):
    """Test cases for session data storage (messages, tool outputs,
        metadata, memory).
    """
    def setUp(self):
        """Set up test fixtures."""
        initialize(True)
        self.session = Session("data_test", portable=True)

    def tearDown(self):
        """Clean up after tests."""
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)

    def test_messages_crud(self):
        """Test message add, get, list, delete operations."""
        msg = OMessage(role=Role.USER, content="Hello")
        self.session.add_message(MODEL, "INIT", msg)

        history = self.session.get_history()
        assert len(history) == 1, len(history)
        assert history[0].model == MODEL, history[0].model
        assert history[0].content == "Hello", history[0].content
        assert history[0].tokens == 0, history[0].tokens
        assert history[0].estimated_tokens > 0, history[0].estimated_tokens

        initial_seq = self.session.sequence
        for i in range(5):
            self.session.add_message(
                MODEL, "INIT", OMessage(role=Role.USER, content=str(i))
            )
        assert self.session.sequence == initial_seq + 10, self.session.sequence

        msgs = [
            OMessage(role=Role.USER, content="Hello"),
            OMessage(role=Role.ASSISTANT, content="Hi there"),
            OMessage(role=Role.USER, content="How are you?"),
        ]
        for msg in msgs:
            self.session.add_message(MODEL, "INIT", msg)

        history = self.session.get_history()
        assert len(history) == 9, len(history)

    def test_messages_with_tool_calls(self):
        """Test storing and retrieving messages with tool calls."""
        call1 = ToolCall(
            function=ToolCallFunction(
                name="memorize",
                arguments={
                    "key": "file.txt",
                    "value": ToolCall(
                        function=ToolCallFunction(
                            name="read_file",
                            arguments={"path": "/tmp/file.txt"},
                        ),
                    )
                }
            )
        )
        call2 = ToolCall(
            function=ToolCallFunction(
                name="grep",
                arguments={"pattern": "test"},
            ),
        )

        msg = OMessage(
            role=Role.ASSISTANT,
            content="I'll help you with that",
            tool_calls=[call1, call2],
        )

        self.session.add_message(MODEL, "INIT", msg)

        history = self.session.get_history()
        assert len(history) == 1, len(history)
        assert history[0].model == MODEL, history[0].model
        retrieved_msg = history[0]
        assert retrieved_msg.content == "I'll help you with that", (
            retrieved_msg.content)
        assert retrieved_msg.tool_calls is not None, retrieved_msg.tool_calls
        assert len(retrieved_msg.tool_calls) == 2, len(retrieved_msg.tool_calls)
        assert retrieved_msg.tool_calls[0].function.name == "memorize", (
            retrieved_msg.tool_calls[0].function.name)
        assert retrieved_msg.tool_calls[0].function.arguments.get(
            "key"
        ) == "file.txt", retrieved_msg.tool_calls[0].function.arguments
        assert retrieved_msg.tool_calls[1].function.name == "grep", (
            retrieved_msg.tool_calls[1].function.name)
        assert retrieved_msg.tool_calls[1].function.arguments == {
            "pattern": "test"
        }, retrieved_msg.tool_calls[1].function.arguments

    def test_messages_filtering(self):
        """Test message history filtering by limit, model, and phase."""
        for i in range(5):
            self.session.add_message(
                MODEL, "EXECUTING",
                OMessage(role=Role.USER, content=f"Exec {i}")
            )
            self.session.add_message(
                MODEL, "PLANNING",
                OMessage(role=Role.USER, content=f"Plan {i}")
            )

        exec_history = self.session.get_history(phase='EXECUTING')
        assert len(exec_history) == 5, (
            f"Expected 5 EXECUTING messages, got {len(exec_history)}")
        plan_history = self.session.get_history(phase='PLANNING')
        assert len(plan_history) == 5, (
            f"Expected 5 PLANNING messages, got {len(plan_history)}")

        filtered = self.session.get_history(phase='EXECUTING', limit=2)
        assert len(filtered) == 2, f"Expected 2 messages, got {len(filtered)}"

        for i in range(20):
            self.session.add_message(
                MODEL, "INIT", OMessage(role=Role.USER, content=str(i))
            )

        history = self.session.get_history(limit=5)
        assert len(history) == 5, len(history)

        for i in range(10):
            model = "model_a" if i % 2 == 0 else "model_b"
            self.session.add_message(
                model, "INIT", OMessage(role=Role.USER, content=str(i))
            )

        history_a = self.session.get_history(phase='INIT', model="model_a")
        history_b = self.session.get_history(phase='INIT', model="model_b")
        assert len(history_a) == 5, len(history_a)
        assert len(history_b) == 5, len(history_b)

        for i in range(5):
            self.session.add_message(
                MODEL, "INIT", OMessage(role=Role.USER, content=f"Msg {i}")
            )

        history = self.session.get_history()
        contents = [msg.content for msg in history]
        assert contents[-5:] == [
            "Msg 0", "Msg 1", "Msg 2", "Msg 3", "Msg 4"
        ], contents

    def test_tool_outputs_crud(self):
        """`add_tool_output` stores a rendered `Role.TOOL` message;
            `get_tool_output` and `list_tool_outputs` read it back.
        """
        m = self.session.add_tool_output(
            MODEL, "TEST", "call_123", "lookup",
            {"status": "success", "data": [1, 2, 3]}
        )
        assert m.role is Role.TOOL, m
        assert m.content == '{"status": "success", "data": [1, 2, 3]}', m
        assert m.tool_name == "lookup", m
        assert m.call_id == "call_123", m
        assert m.sequence > 0, m

        retrieved = self.session.get_tool_output("call_123")
        assert retrieved is not None, retrieved
        assert retrieved.content == m.content, retrieved
        assert retrieved.sequence == m.sequence, retrieved

        for i in range(3):
            self.session.add_tool_output(
                MODEL, "TEST", f"call_{i}", "lookup", {"value": i}
            )
        outputs = self.session.list_tool_outputs()
        assert len(outputs) == 4, outputs
        assert outputs["call_123"].content == m.content, outputs

    def test_tool_outputs_filtering(self):
        """Tool outputs are keyed by call id and unknown ids read as
            `None`.
        """
        for i in range(3):
            self.session.add_tool_output(
                MODEL, "TEST", f"call_{'abc'[i]}", "t", {"value": i}
            )

        outputs = self.session.list_tool_outputs()
        assert sorted(outputs) == ["call_a", "call_b", "call_c"], outputs

        assert self.session.get_tool_output("nonexistent") is None

    def test_tool_output_history_mapping(self):
        """Tool outputs land in the phase history with `call_id`,
            `tool_name`, and rendered content mapped onto the message.
        """
        self.session.add_tool_output(
            MODEL, "EXEC", "call_phased", "doit", {"v": 1}
        )

        phased = self.session.get_history(
            "EXEC", only_since_last_compaction=False
        )
        assert len(phased) == 1, phased
        assert phased[0].call_id == "call_phased", phased
        assert phased[0].tool_name == "doit", phased
        assert phased[0].content == '{"v": 1}', phased

        other = self.session.get_history("OTHER")
        assert other == [], other

    def test_ripple_renumber(self):
        """`ripple_renumber` shifts messages at or above a sequence
            number and updates the cached sequence.
        """
        for i in range(4):
            self.session.add_message(
                MODEL, "TEST", OMessage(role=Role.USER, content=str(i))
            )
        # sequences now 2,4,6,8; cache is 8
        self.session.ripple_renumber(5)
        history = self.session.get_history(
            "TEST", only_since_last_compaction=False
        )
        assert sorted(m.sequence for m in history) == [2, 4, 8, 10], history
        assert self.session.sequence == 10, self.session.sequence

        self.session.ripple_renumber(100)
        history = self.session.get_history(
            "TEST", only_since_last_compaction=False
        )
        assert sorted(m.sequence for m in history) == [2, 4, 8, 10], history

    def test_insert_compaction_selection_validation(self):
        """`insert_compaction` rejects empty and all-compaction
            selections without partial writes, and accepts the normal
            autocompact shape of a prior compaction plus real messages.
        """
        for i in range(3):
            self.session.add_message(
                MODEL, "TEST", OMessage(role=Role.USER, content=str(i))
            )
        # sequences now 2,4,6
        self.session.insert_compaction(MODEL, "TEST", "summary one", [2, 4, 6])
        # compaction lands at 7; layout is 2,4,6,7
        with self.assertRaises(ValueError):
            self.session.insert_compaction(MODEL, "TEST", "dupe", [7])
        with self.assertRaises(ValueError):
            self.session.insert_compaction(MODEL, "TEST", "empty", [])
        history = self.session.get_history(
            "TEST", only_since_last_compaction=False
        )
        assert len([m for m in history if m.is_compaction]) == 1, history
        assert sorted(m.sequence for m in history) == [2, 4, 6, 7], history

        self.session.add_message(
            MODEL, "TEST", OMessage(role=Role.USER, content="new")
        )
        # real message at 8; mixed selection is valid and lands at 9
        self.session.insert_compaction(MODEL, "TEST", "summary two", [7, 8])
        history = self.session.get_history(
            "TEST", only_since_last_compaction=False
        )
        assert sorted(m.sequence for m in history) == [2, 4, 6, 7, 8, 9], (
            history)
        assert [m.sequence for m in history if m.is_compaction] == [7, 9]
        compacted = {m.sequence for m in history if m.compacted_by}
        assert {7, 8} <= compacted, compacted

    def test_insert_compaction_ripple_on_collision(self):
        """A collision at the natural compaction slot ripples the
            messages above it forward by 2. The mixed selection here is
            deliberately artificial: under the validated contract this
            is the only reachable way to force the collision, so this
            covers the safety net rather than a normal flow.
        """
        for i in range(5):
            self.session.add_message(
                MODEL, "TEST", OMessage(role=Role.USER, content=str(i))
            )
        # sequences now 2,4,6,8,10
        self.session.insert_compaction(MODEL, "TEST", "summary one", [2, 4, 6])
        # compaction lands at 7; layout is 2,4,6,7,8,10
        # selecting already-compacted 6 plus 7 collides at candidate 8
        self.session.insert_compaction(MODEL, "TEST", "summary two", [6, 7])
        history = self.session.get_history(
            "TEST", only_since_last_compaction=False
        )
        seqs = [m.sequence for m in history]
        assert sorted(seqs) == [2, 4, 6, 7, 8, 10, 12], seqs
        assert len(seqs) == len(set(seqs)), seqs
        assert [m.sequence for m in history if m.is_compaction] == [7, 8]
        compacted = {m.sequence for m in history if m.compacted_by}
        assert {6, 7} <= compacted, compacted

        self.session.add_message(
            MODEL, "TEST", OMessage(role=Role.USER, content="after ripple")
        )
        history = self.session.get_history(
            "TEST", only_since_last_compaction=False
        )
        seqs = [m.sequence for m in history]
        assert sorted(seqs) == [2, 4, 6, 7, 8, 10, 12, 14], seqs
        assert len(seqs) == len(set(seqs)), seqs

    def test_metadata_crud(self):
        """Test metadata set, get, list, delete operations."""
        self.session.set_metadata("key1", "value1")
        assert self.session.get_metadata("key1") == "value1", "Value not set"

        self.session.set_metadata("key", "original")
        self.session.set_metadata("key", "updated")
        assert self.session.get_metadata("key") == "updated", "Value not updated"

        data = {"key1": "val1", "key2": 123, "key3": [1, 2, 3]}
        for key, value in data.items():
            self.session.set_metadata(key, value)

        metadata = self.session.list_metadata()
        assert len(metadata) == 4, len(metadata)
        for key in data:
            assert key in metadata, key

        self.session.set_metadata("test_key", {"nested": "data"})
        value = self.session.get_metadata("test_key")
        assert value == {"nested": "data"}, value

        self.session.unset_metadata("test_key")
        assert self.session.get_metadata("test_key", "default") == "default"

    def test_metadata_filtering(self):
        """Test metadata listing and default values."""
        metadata = self.session.list_metadata()
        assert len(metadata) == 0, len(metadata)

        self.session.set_metadata("key1", "value1")
        self.session.set_metadata("key2", "value2")
        self.session.set_metadata("key3", "value3")

        metadata = self.session.list_metadata()
        assert len(metadata) == 3, len(metadata)

        value = self.session.get_metadata("nonexistent", default="default_value")
        assert value == "default_value", value

    def test_memory_crud(self):
        """Test memory memorize, recall, list, forget operations."""
        self.session.memorize("name", "Alice")
        assert self.session.recall("name") == "Alice", "Value not memorized"

        self.session.memorize("age", 25)
        self.session.memorize("age", 26)
        assert self.session.recall("age") == 26, "Value not updated"

        self.session.memorize("key", "value")
        value = self.session.recall("key")
        assert value == "value", value

        self.session.memorize("temp", "data")
        self.session.forget("temp")
        assert self.session.recall("temp") is None, "Key not forgotten"

        memories = {"name": "Bob", "city": "NYC", "age": 30}
        for key, value in memories.items():
            self.session.memorize(key, value)

        listed = self.session.list_memories()
        assert len(listed) == 4, len(listed)
        for key in memories:
            assert key in listed, key

    def test_memory_filtering(self):
        """Test memory listing for non-existent keys."""
        listed = self.session.list_memories()
        assert len(listed) == 0, len(listed)

        value = self.session.recall("nonexistent")
        assert value is None, value

        self.session.forget("nonexistent")

    def test_config_crud(self):
        """Test config get, set, unset operations and persistence."""
        config = self.session.config
        assert len(config) == 0, len(config)

        self.session.config = {"key1": "value1"}
        config = self.session.config
        assert config["key1"] == "value1", config["key1"]

        self.session.config = {"key2": 123, "key3": [1, 2, 3]}
        config = self.session.config
        assert config["key1"] == "value1", config["key1"]
        assert config["key2"] == 123, config["key2"]
        assert config["key3"] == [1, 2, 3], config["key3"]

        self.session.unset_config("key1")
        config = self.session.config
        assert "key1" not in config, "key1 still exists"
        assert config["key2"] == 123, config["key2"]

        self.session.unset_config("key2", "key3")
        config = self.session.config
        assert len(config) == 0, len(config)

        self.session.unset_config("nonexistent", "also_nonexistent")
        config = self.session.config
        assert len(config) == 0, len(config)

        session_id = self.session.session_id
        self.session.config = {"persisted": True, "value": "test"}
        reloaded = get_session(session_id, portable=True)
        config = reloaded.config
        assert config["persisted"] is True, config["persisted"]
        assert config["value"] == "test", config["value"]

    def test_clear_history(self):
        """Test clearing history and resetting sequence."""
        for i in range(5):
            self.session.add_message(
                MODEL, "INIT", OMessage(role=Role.USER, content=str(i))
            )

        self.session.clear_history()
        history = self.session.get_history()

        assert len(history) == 0, len(history)
        assert self.session.sequence == 0, self.session.sequence

        self.session.add_message(
            MODEL, "INIT",
            OMessage(role=Role.USER, content="Keep this")
        )
        self.session.add_message(
            MODEL, "EXECUTING",
            OMessage(role=Role.USER, content="Clear this")
        )

        self.session.clear_history(phase='EXECUTING')
        history = self.session.get_history()
        assert len(history) == 1, f"Expected 1, got {len(history)}"
        assert history[0].content == "Keep this", "Wrong message remained"

        seq_before = self.session.sequence
        self.session.add_message(
            MODEL, "INIT",
            OMessage(role=Role.USER, content="New")
        )
        self.session.clear_history(after_sequence=seq_before)
        history = self.session.get_history()
        assert len(history) == 1
        assert self.session.sequence != 0

    def test_compaction_aware_history(self):
        """Test compaction-aware history retrieval."""
        self.session.add_message(
            MODEL, "PLANNING",
            OMessage(role=Role.ASSISTANT, content="Lalala clanking up a plan")
        )
        for i in range(3):
            self.session.add_message(
                MODEL, "EXECUTING",
                OMessage(role=Role.USER, content=f"Before compaction {i}")
            )

        self.session.add_message(
            MODEL, "EXECUTING",
            OMessage(role=Role.SYSTEM, content="Summary of previous messages"),
            is_compaction=True
        )

        for i in range(2):
            self.session.add_message(
                MODEL, "EXECUTING",
                OMessage(role=Role.USER, content=f"After compaction {i}")
            )

        history = self.session.get_history(
            phase='EXECUTING', only_since_last_compaction=True
        )
        assert len(history) == 3, len(history)
        assert history[0].content == "Summary of previous messages"
        assert history[1].content == "After compaction 0"
        assert history[2].content == "After compaction 1"

        assert isinstance(history[0], OMessage)
        assert history[0].model == MODEL

        history_all = self.session.get_history(
            phase='EXECUTING', only_since_last_compaction=False
        )
        assert len(history_all) == 6, len(history_all)

        history_no_phase = self.session.get_history()
        assert len(history_no_phase) == 7, len(history_no_phase)

    def test_token_baseline_methods(self):
        """Test token baseline set/get/reset behavior including
            the default and overwrite cases.
        """
        assert self.session.get_token_baseline("EXECUTING") == (0, 0)

        self.session.set_token_baseline("EXECUTING", 2048, 10)
        baseline = self.session.get_token_baseline("EXECUTING")
        assert baseline == (2048, 10), baseline

        self.session.set_token_baseline("PLANNING", 4096, 4)
        baseline = self.session.get_token_baseline("PLANNING")
        assert baseline == (4096, 4), baseline

        self.session.set_token_baseline("EXECUTING", 1024, 12)
        baseline = self.session.get_token_baseline("EXECUTING")
        assert baseline == (1024, 12), baseline

        self.session.reset_token_baseline("EXECUTING")
        assert self.session.get_token_baseline("EXECUTING") == (0, 0)
        self.session.reset_token_baseline("EXECUTING")
        assert self.session.get_token_baseline("PLANNING") == (4096, 4)

    def test_track_measured_tokens_anchors_baseline(self):
        """The first measurement anchors the baseline at the latest
            message sequence without assigning tokens.
        """
        self.session.add_message(
            MODEL, "INIT", OMessage(role=Role.USER, content="hello")
        )
        self.session.track_measured_tokens("INIT", 250)
        base_tokens, base_sequence = self.session.get_token_baseline("INIT")
        history = self.session.get_history("INIT")
        assert base_tokens == 250, base_tokens
        assert base_sequence == history[-1].sequence, base_sequence
        assert not history[-1].tokens, history[-1]

    def test_track_measured_tokens_distributes_difference(self):
        """Later measurements distribute the difference over the
            unmeasured messages since the baseline, proportional to
            their estimates.
        """
        session = self.session
        session.add_message(
            MODEL, "INIT", OMessage(role=Role.USER, content="a" * 400)
        )
        session.add_message(
            MODEL, "INIT", OMessage(role=Role.USER, content="b" * 100)
        )
        session.track_measured_tokens("INIT", 100)
        base_sequence = session.get_token_baseline("INIT")[1]
        session.add_message(
            MODEL, "INIT", OMessage(role=Role.USER, content="c" * 400)
        )
        session.add_message(
            MODEL, "INIT", OMessage(role=Role.USER, content="d" * 100)
        )
        session.track_measured_tokens("INIT", 300)
        history = session.get_history("INIT")
        assert history[0].sequence < base_sequence, history
        assert not history[0].tokens, history[0]
        assert not history[1].tokens, history[1]
        c, d = history[2], history[3]
        assert c.sequence > base_sequence, c.sequence
        assert d.sequence > base_sequence, d.sequence
        assert c.tokens + d.tokens == 200, (c.tokens, d.tokens)
        assert c.tokens > d.tokens > 0, (c.tokens, d.tokens)

    def test_track_measured_tokens_small_difference_sum_exact(self):
        """Shares are clamped to the remaining difference, so when
            rounding would overshoot (a difference smaller than the
            unassigned message count) the assigned tokens still sum
            to exactly the measured difference.
        """
        session = self.session
        session.add_message(
            MODEL, "INIT", OMessage(role=Role.USER, content="anchor")
        )
        session.track_measured_tokens("INIT", 100)
        for _ in range(5):
            session.add_message(
                MODEL, "INIT", OMessage(role=Role.USER, content="aaaa")
            )
        session.track_measured_tokens("INIT", 103)
        history = session.get_history("INIT")
        assigned = [m.tokens for m in history[1:]]
        assert sum(assigned) == 3, assigned

    def test_track_measured_tokens_no_assignment(self):
        """Zero measurements never anchor, and measurements at or
            below the running tally assign nothing.
        """
        session = self.session
        session.track_measured_tokens("INIT", 0)
        assert session.get_token_baseline("INIT") == (0, 0)
        session.add_message(
            MODEL, "INIT", OMessage(role=Role.USER, content="a" * 400)
        )
        session.track_measured_tokens("INIT", 100)
        session.add_message(
            MODEL, "INIT", OMessage(role=Role.USER, content="b" * 400)
        )
        session.track_measured_tokens("INIT", 100)
        history = session.get_history("INIT")
        assert not history[-1].tokens, history[-1]

    def test_track_measured_tokens_after_baseline_reset(self):
        """After a compaction-style baseline reset, the new anchor
            covers messages that already carry assigned tokens; the
            tally must not double-count them.
        """
        session = self.session
        session.add_message(
            MODEL, "INIT", OMessage(role=Role.USER, content="a" * 400)
        )
        session.track_measured_tokens("INIT", 100)
        session.add_message(
            MODEL, "INIT", OMessage(role=Role.USER, content="c" * 400)
        )
        session.track_measured_tokens("INIT", 300)
        session.reset_token_baseline("INIT")
        session.track_measured_tokens("INIT", 300)
        session.add_message(
            MODEL, "INIT", OMessage(role=Role.USER, content="e" * 400)
        )
        session.track_measured_tokens("INIT", 400)
        history = session.get_history("INIT")
        assert history[-1].tokens == 100, history[-1]

    def test_clear_history_resets_baseline(self):
        """Clearing a phase's history clears its token baseline."""
        self.session.add_message(
            MODEL, "INIT", OMessage(role=Role.USER, content="hello")
        )
        self.session.track_measured_tokens("INIT", 250)
        self.session.clear_history(phase="INIT")
        assert self.session.get_token_baseline("INIT") == (0, 0)


class TestSessionFSMData(unittest.TestCase):
    """Test cases for FSM state management."""
    def setUp(self):
        """Set up test fixtures."""
        initialize(True)
        self.session = Session("fsm_test", portable=True)

    def tearDown(self):
        """Clean up after tests."""
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)

    def test_fsm_initialization(self):
        """Test session initializes with default WorkflowFSM."""
        assert self.session.state is not None, self.session.state
        assert self.session.state.current == WorkflowState.INIT, (
            self.session.state.current
        )

    def test_fsm_storage_and_retrieval(self):
        """Test FSM can be stored and retrieved from session."""
        async def test():
            await self.session.state.input(WorkflowEvent.START)
            await self.session.state.input(WorkflowEvent.EXECUTE)

            assert self.session.state.current == WorkflowState.EXECUTING, (
                self.session.state.current
            )

            reloaded = get_session(self.session.session_id, portable=True)
            reloaded.load_fsm_data(
                WorkflowFSM, inject={'WorkflowState': WorkflowState}
            )
            assert reloaded.state.current == WorkflowState.EXECUTING, (
                reloaded.state.current
            )
        asyncio.run(test())

    def test_fsm_persistence_across_session_reloads(self):
        """Test FSM state autosaves correctly across session reloads."""
        session_id = self.session.session_id
        async def test():
            await self.session.state.input(WorkflowEvent.START)
            await self.session.state.input(WorkflowEvent.EXECUTE)
            await self.session.state.input(WorkflowEvent.REVIEW)

            assert self.session.state.current == WorkflowState.REVIEWING, (
                self.session.state.current
            )

            reloaded = get_session(session_id, portable=True)
            reloaded.load_fsm_data(
                WorkflowFSM, inject={'WorkflowState': WorkflowState}
            )
            assert reloaded.state.current == WorkflowState.REVIEWING, (
                reloaded.state.current
            )

            await reloaded.state.input(WorkflowEvent.REJECT)
            reloaded = get_session(session_id, portable=True)
            reloaded.load_fsm_data(
                WorkflowFSM, inject={'WorkflowState': WorkflowState}
            )
            assert reloaded.state.current == WorkflowState.PLANNING, (
                reloaded.state.current
            )
        asyncio.run(test())

    def test_set_fsm_replaces_instance(self):
        """Test set_fsm replaces the current FSM instance."""
        new_fsm = WorkflowFSM()
        self.session.set_fsm(new_fsm)
        async def test():
            await self.session.state.input(WorkflowEvent.START)

            assert self.session.state.current == WorkflowState.PLANNING, (
                self.session.state.current
            )

            reloaded = get_session(self.session.session_id, portable=True)
            reloaded.load_fsm_data(
                WorkflowFSM, inject={'WorkflowState': WorkflowState}
            )
            assert reloaded.state.current == WorkflowState.PLANNING, (
                reloaded.state.current
            )
        asyncio.run(test())

    def test_load_fsm_data_custom_class(self):
        """Test loading FSM with custom inject dependencies."""
        async def test():
            await self.session.state.input(WorkflowEvent.START)

            new_session = Session("fsm_load_test", portable=True)
            await new_session.state.input(WorkflowEvent.START)
            assert new_session.state.current == WorkflowState.PLANNING, (
                new_session.state.current
            )
            new_session.delete()
        asyncio.run(test())

    def test_save_fsm_data_manual(self):
        """Test manual save of FSM data."""
        self.session.save_fsm_data()
        self.session.state.current = WorkflowState.EXECUTING

        reloaded = get_session(self.session.session_id, portable=True)
        reloaded.load_fsm_data(WorkflowFSM, inject={'WorkflowState': WorkflowState})
        assert reloaded.state.current == WorkflowState.INIT, reloaded.state.current

        self.session.save_fsm_data()
        reloaded = get_session(self.session.session_id, portable=True)
        reloaded.load_fsm_data(WorkflowFSM, inject={'WorkflowState': WorkflowState})
        assert reloaded.state.current == WorkflowState.EXECUTING, (
            reloaded.state.current
        )


class TestSessionIntegration(unittest.TestCase):
    """Test cases for integration scenarios."""
    def setUp(self):
        """Set up test fixtures."""
        self.test_dir = Path.cwd() / ".hola"

    def tearDown(self):
        """Clean up after tests."""
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)

    def test_full_lifecycle_workflow(self):
        """Test complete session workflow with lifecycle, persistence,
            and mixed operations.
        """
        initialize(True)
        session = create_session(tag="lifecycle", portable=True)
        session_id = session.session_id
        retrieved_session = get_session(session_id, portable=True)

        retrieved_session.add_message(
            MODEL, "INIT", OMessage(role=Role.USER, content="Hello")
        )
        retrieved_session.memorize("name", "TestUser")
        retrieved_session.set_metadata("version", "1.0")

        history = retrieved_session.get_history()
        assert len(history) == 1, len(history)

        name = retrieved_session.recall("name")
        assert name == "TestUser", name

        session1 = get_session(session_id, portable=True)
        session1.memorize("key", "value")
        session1.set_metadata("meta", "data")

        session2 = get_session(session_id, portable=True)
        value = session2.recall("key")
        meta = session2.get_metadata("meta")

        assert value == "value", value
        assert meta == "data", meta

        retrieved_session.delete()
        assert not session_exists(session_id, portable=True), "Session exists"

        session = Session("mixed_test", portable=True)
        session.add_message(
            MODEL, "INIT", OMessage(role=Role.USER, content="Hello")
        )
        session.create_temp_file("data.txt", "temp data")

        history = session.get_history()
        files = session.list_temp_files()

        assert len(history) == 1, len(history)
        assert len(files) == 1, len(files)

    def test_session_isolation(self):
        """Test that multiple sessions don't interfere with each other."""
        initialize(True)
        session1 = Session("iso_test_1", portable=True)
        session2 = Session("iso_test_2", portable=True)

        session1.memorize("key", "value1")
        session2.memorize("key", "value2")

        val1 = session1.recall("key")
        val2 = session2.recall("key")

        assert val1 == "value1", val1
        assert val2 == "value2", val2


if __name__ == "__main__":
    unittest.main()
