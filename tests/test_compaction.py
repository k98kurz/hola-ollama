"""
Tests for compaction logic.
"""

from math import ceil
from pathlib import Path
from time import perf_counter
from hola.client import ClientConfig
from hola.context import estimate_tokens, calculate_context_size
from hola.ollama.client import OllamaClient
from hola.session import Session
from hola.session.compaction import (
    check_context_threshold,
    format_user_messages,
    partition_history,
    render_transcript,
    split_message,
    autocompact,
    COMPACTION_FAILED_MESSAGE,
    CONTINUED_MESSAGE_HEADER,
    DIGEST_MAX_TOTAL_CHARS,
    DIGEST_OMITTED_MARKER,
    TOOL_CALLS_HEADER,
    _format_tool_calls_digest,
    _resolve_compaction_content,
    _serialize_recent_user_messages,
)
from hola.session.models import Message as DBMessage
from hola.session.storage import initialize
from hola.tools.types import ToolCall, ToolCallFunction
from hola.types import ChatResponse, GenerateResponse, Message, Role
import asyncio
import importlib.util
import json
import shutil
import unittest
import packify


_scripts = Path(__file__).resolve().parent.parent / 'scripts'
_spec = importlib.util.spec_from_file_location(
    'fake_server', _scripts / 'fake_server.py'
)
fake_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fake_server)


def _clean_hola():
    hola_dir = Path.cwd() / '.hola'
    if hola_dir.exists():
        shutil.rmtree(hola_dir)


def load_fixture(session, path):
    """Load a compaction test fixture from a JSON file into a
        session. Message models and model config keys are overridden
        with `MODEL` so the fixture stays model-agnostic.
    """
    with open(path) as f:
        data = json.load(f)
    config = data['config']
    config['models'] = {'DEFAULT': MODEL}
    config['adapters'] = {MODEL: 'tool_enabled_chat_adapter'}
    session.config = config
    for msg in data['messages']:
        session.add_message(
            MODEL, msg['phase'],
            Message(role=Role[msg['role'].upper()], content=msg['content']),
        )


FIXTURE_DIR = Path(__file__).parent / 'fixtures'
COMPACTION_FIXTURE = FIXTURE_DIR / 'compaction_conversation.json'


def _tail_content_of(tail_section: str) -> str:
    """Extracts the retained content from a tail section, stripping
        the continuation header and any tool call digest.
    """
    assert tail_section.startswith(
        CONTINUED_MESSAGE_HEADER + '\n'
    ), tail_section[:80]
    rest = tail_section[len(CONTINUED_MESSAGE_HEADER) + 1:]
    marker = f'\n\n{TOOL_CALLS_HEADER}\n'
    if marker in rest:
        rest = rest.split(marker)[0]
    return rest

ADAPTERS = [
    'tool_enabled_chat_adapter',
    'xml_workaround_chat_adapter',
    'generate_endpoint_adapter',
]

MODEL = 'granite4.1:3b'
# <n_sleep>,<n_thinking>,<n_content>,<n_turns>,<tool> for fake_server
COMPACT_CONTROL = '0,0,5,1,'
DEAD_URL = 'http://127.0.0.1:1'


class TestEstimateTokens(unittest.TestCase):
    """Tests for estimate_tokens."""
    def test_empty_content_has_zero_estimate(self):
        m = Message(role=Role.USER, content='')
        # no thinking or tool calls, so nothing beyond content
        assert estimate_tokens(m) == 0

    def test_content_scales_estimate_linearly(self):
        m = Message(role=Role.USER, content='a' * 10)
        assert estimate_tokens(m) == 3  # ceil(10 / 4)
        m2 = Message(role=Role.USER, content='a' * 20)
        assert estimate_tokens(m2) == 5  # ceil(20 / 4)

    def test_tool_calls_add_packed_size(self):
        tc = ToolCall(
            call_id='1',
            function=ToolCallFunction(name='test', arguments={}),
        )
        m = Message(role=Role.ASSISTANT, content='hi', tool_calls=[tc])
        result = estimate_tokens(m)
        expected = ceil((len('hi') + len(packify.pack([tc]))) / 4)
        assert result == expected, (result, expected)

    def test_thinking_counts_toward_estimate(self):
        m = Message(role=Role.ASSISTANT, content='hi', thinking='abc')
        # thinking counts its raw characters: ceil((2 + 3) / 4)
        assert estimate_tokens(m) == 2


class TestEstimateTokensDBMessage(unittest.TestCase):
    """Tests for estimate_tokens with DBMessage objects."""
    def setUp(self):
        initialize(True)

    def tearDown(self):
        _clean_hola()

    def test_dbmessage_counts_packed_tool_calls(self):
        tc = ToolCall(
            call_id='1',
            function=ToolCallFunction(name='test', arguments={}),
        )
        m = DBMessage({
            'session_id': 'test',
            'sequence': 1,
            'content': 'hi',
        })
        m.details = {'tool_calls': [tc]}
        result = estimate_tokens(m)
        expected = ceil((len('hi') + len(packify.pack([tc]))) / 4)
        assert result == expected, (result, expected)

    def test_dbmessage_without_details_has_no_extra_chars(self):
        m = DBMessage({
            'session_id': 'test',
            'sequence': 1,
            'content': 'hello',
        })
        result = estimate_tokens(m)
        expected = ceil(len('hello') / 4)
        assert result == expected, (result, expected)

    def test_dbmessage_details_result_not_counted(self):
        m = DBMessage({
            'session_id': 'test',
            'sequence': 1,
            'content': 'hi',
        })
        # tool results never re-enter prompts, so they don't count
        m.details = {'result': 'x' * 100}
        assert estimate_tokens(m) == ceil(len('hi') / 4)

    def test_dbmessage_counts_thinking_chars(self):
        m = DBMessage({
            'session_id': 'test',
            'sequence': 1,
            'content': 'hi',
            'thinking': 'abc',
        })
        result = estimate_tokens(m)
        # thinking is stored raw, so it contributes its character count
        expected = ceil((len('hi') + len('abc')) / 4)
        assert result == expected, (result, expected)

    def test_matches_in_memory_estimate(self):
        tc = ToolCall(
            call_id='1',
            function=ToolCallFunction(name='test', arguments={}),
        )
        m = Message(
            role=Role.ASSISTANT, content='hi', thinking='abc',
            tool_calls=[tc],
        )
        db = DBMessage({
            'session_id': 'test',
            'sequence': 1,
            'role': Role.ASSISTANT.value,
            'content': 'hi',
            'thinking': 'abc',
        })
        db.details = {'tool_calls': [tc]}
        db_tokens, m_tokens = estimate_tokens(db), estimate_tokens(m)
        assert db_tokens == m_tokens, (db_tokens, m_tokens)


class TestCalculateContextSize(unittest.TestCase):
    """Tests for calculate_context_size."""
    def test_empty_list_returns_zero(self):
        assert calculate_context_size([]) == 0

    def test_fallback_to_estimate_tokens(self):
        m = Message(role=Role.USER, content='hello world')
        result = calculate_context_size([m])
        assert result == ceil(len('hello world') / 4)

    def test_estimated_tokens_field_used_when_set(self):
        m = Message(role=Role.USER, content='ignored', estimated_tokens=42)
        assert calculate_context_size([m]) == 42

    def test_tokens_field_takes_highest_priority(self):
        m = Message(
            role=Role.USER, content='ignored',
            tokens=100, estimated_tokens=42,
        )
        assert calculate_context_size([m]) == 100

    def test_mixed_list_sums_correctly(self):
        m1 = Message(role=Role.USER, content='a', tokens=5)
        m2 = Message(role=Role.USER, content='hello world', estimated_tokens=8)
        m3 = Message(role=Role.USER, content='test')
        total = calculate_context_size([m1, m2, m3])
        assert total == 14, total


class SessionTestCase(unittest.TestCase):
    """Base class for tests that need a real portable session."""
    def setUp(self):
        initialize(True)
        self.session = Session('compaction_test', portable=True)

    def tearDown(self):
        _clean_hola()


class TestCheckContextThreshold(SessionTestCase):
    """Tests for check_context_threshold."""
    def test_below_threshold_returns_false(self):
        self.session.config = {'context_threshold': 10000}
        self.session.add_message(
            'm', 'TEST', Message(role=Role.USER, content='small')
        )
        assert check_context_threshold(self.session, 'TEST') is False

    def test_above_threshold_returns_true(self):
        self.session.config = {'context_threshold': 1}
        self.session.add_message(
            'm', 'TEST', Message(role=Role.USER, content='enough')
        )
        assert check_context_threshold(self.session, 'TEST') is True

    def test_empty_history_returns_false(self):
        self.session.config = {'context_threshold': 1}
        assert check_context_threshold(self.session, 'TEST') is False

    def test_custom_config_overrides_defaults(self):
        self.session.config = {
            'context_threshold_ratio': 0.1,
            'max_context': {'TEST': 100},
        }
        self.session.add_message(
            'm', 'TEST', Message(role=Role.USER, content='x' * 200)
        )
        assert check_context_threshold(self.session, 'TEST') is True

    def test_baseline_skips_messages_before_it(self):
        """A measured baseline replaces the estimate of everything
            up to its sequence, so old messages do not re-trigger.
        """
        self.session.config = {
            'context_threshold_ratio': 0.1,
            'max_context': {'TEST': 100},
        }
        self.session.add_message(
            'm', 'TEST', Message(role=Role.USER, content='x' * 200)
        )
        assert check_context_threshold(self.session, 'TEST') is True
        sequence = self.session.get_history('TEST')[0].sequence
        self.session.set_token_baseline('TEST', 5, sequence)
        assert check_context_threshold(self.session, 'TEST') is False

    def test_baseline_counts_messages_after(self):
        """Messages added after the baseline sequence count on top
            of the anchored baseline.
        """
        self.session.config = {
            'context_threshold_ratio': 0.1,
            'max_context': {'TEST': 100},
        }
        self.session.add_message(
            'm', 'TEST', Message(role=Role.USER, content='x' * 200)
        )
        sequence = self.session.get_history('TEST')[0].sequence
        self.session.set_token_baseline('TEST', 5, sequence)
        self.session.add_message(
            'm', 'TEST', Message(role=Role.USER, content='y' * 200)
        )
        assert check_context_threshold(self.session, 'TEST') is True


class TestPartitionHistory(SessionTestCase):
    """Tests for partition_history: fills the compaction target from
        the newest message backwards, splitting the oldest message in
        the tail when it does not fit whole.
    """
    def _add(self, content, role=Role.USER):
        return self.session.add_message('m', 'TEST', Message(
            role=role, content=content,
        ))

    def test_empty_history(self):
        to_compact, tail = partition_history(self.session, 'TEST')
        assert to_compact == []
        assert tail == []

    def test_all_messages_retained_when_they_fit(self):
        self.session.config = {
            'context_compaction_target': {'TEST': 100000}
        }
        self._add('first')
        self._add('second')
        to_compact, tail = partition_history(self.session, 'TEST')
        assert to_compact == []
        assert [m.content for m in tail] == ['first', 'second']

    def test_splits_oldest_message_in_tail(self):
        # Each message is 100 tokens; target 150 leaves a 112.5 tail
        # budget, keeping the newest message whole and splitting the
        # next one. The boundary message is sent for compaction whole;
        # only its continuation is retained in the tail.
        self.session.config = {'context_compaction_target': {'TEST': 150}}
        self._add('a' * 400)
        self._add('b' * 400)
        self._add('c' * 400)
        history = self.session.get_history('TEST')
        to_compact, tail = partition_history(self.session, 'TEST')
        assert [m.content for m in to_compact] == [
            'a' * 400, 'b' * 400
        ], to_compact
        assert to_compact[0].sequence == history[0].sequence
        assert to_compact[1].sequence == history[1].sequence
        assert tail[0].id is None, tail[0]
        assert tail[0].content.startswith(CONTINUED_MESSAGE_HEADER)
        assert _tail_content_of(tail[0].content) == 'b' * 16
        assert [m.content for m in tail[1:]] == ['c' * 400]

    def test_newest_message_split_when_alone_over_target(self):
        self.session.config = {'context_compaction_target': {'TEST': 50}}
        self._add('x' * 400)
        to_compact, tail = partition_history(self.session, 'TEST')
        assert [m.content for m in to_compact] == ['x' * 400], to_compact
        assert len(tail) == 1
        assert tail[0].id is None
        assert _tail_content_of(tail[0].content) == 'x' * 116

    def test_no_split_when_split_budget_exhausted_by_header(self):
        # Remaining budget converts to fewer retained chars than the
        # continuation header costs, so the message is compacted whole.
        self.session.config = {'context_compaction_target': {'TEST': 15}}
        self._add('a' * 40)
        self._add('b' * 40)
        self._add('c' * 40)
        to_compact, tail = partition_history(self.session, 'TEST')
        assert [m.content for m in to_compact] == ['a' * 40, 'b' * 40]
        assert [m.content for m in tail] == ['c' * 40]

    def test_compaction_message_folds_whole_when_boundary(self):
        self.session.config = {'context_compaction_target': {'TEST': 6}}
        self._add('first')
        self._add('second')
        self.session.add_compaction(
            MODEL, 'TEST', 'summary',
            [m.id for m in self.session.get_history('TEST')],
        )
        self._add('third')
        self._add('fourth')
        to_compact, tail = partition_history(self.session, 'TEST')
        # The tail budget is 4.5: `third` and `fourth` fit whole, and
        # the compaction message is the boundary. It is never split;
        # it folds into the new summary whole.
        assert [m.content for m in to_compact] == ['summary'], to_compact
        assert [m.content for m in tail] == ['third', 'fourth']

    def test_target_derived_from_compaction_ratio(self):
        self.session.config = {
            'context_compaction_ratio': 0.5,
            'max_context': {'TEST': 10},
        }
        self._add('first')
        self._add('second')
        self._add('third')
        # Target is 5 tokens; the 3.75 tail budget keeps only
        # `third` whole.
        to_compact, tail = partition_history(self.session, 'TEST')
        assert [m.content for m in to_compact] == ['first', 'second']
        assert [m.content for m in tail] == ['third']

    def test_measured_tokens_shrink_retained_suffix(self):
        self.session.config = {'context_compaction_target': {'TEST': 500}}
        self._add('hello world')
        self._add('\n'.join(
            f'line {i:03d}: ' + ('x' * 70) for i in range(50)
        ))
        _, plain_tail = partition_history(self.session, 'TEST')
        seq = self.session.get_history('TEST')[-1].sequence
        self.session.dbsession.messages().query().equal(
            'sequence', seq
        ).update({'tokens': 3000})
        _, dense_tail = partition_history(self.session, 'TEST')
        assert len(dense_tail[0].content) < len(plain_tail[0].content), (
            len(dense_tail[0].content), len(plain_tail[0].content)
        )

    def test_split_of_tool_call_message_keeps_digest_in_tail(self):
        self.session.config = {'context_compaction_target': {'TEST': 200}}
        tc = ToolCall(
            call_id='c1',
            function=ToolCallFunction(
                name='bigwrite', arguments={'content': 'y' * 2000},
            ),
        )
        self._add('x', Role.ASSISTANT)
        # Patch the most recent row to carry the tool call; zero out
        # the stored estimate so the packed size is re-derived.
        seq = self.session.get_history('TEST')[-1].sequence
        row = self.session.dbsession.messages().query().equal(
            'sequence', seq
        ).first()
        row.details = {'tool_calls': [tc]}
        row.estimated_tokens = 0
        row.save()
        to_compact, tail = partition_history(self.session, 'TEST')
        assert len(to_compact) == 1
        assert to_compact[0].content == 'x', to_compact
        assert len(tail) == 1
        assert '- [bigwrite]' in tail[0].content
        assert _tail_content_of(tail[0].content) == 'x'

    def test_split_of_tool_result_keeps_tool_identity(self):
        self.session.config = {'context_compaction_target': {'TEST': 200}}
        self._add('x', Role.ASSISTANT)
        self.session.add_message(
            MODEL, 'TEST',
            Message(role=Role.TOOL, content='y' * 4000,
                    tool_name='search', call_id='c1'),
        )
        to_compact, tail = partition_history(self.session, 'TEST')
        assert len(to_compact) == 2, to_compact
        assert len(tail) == 1, tail
        assert tail[0].role is Role.TOOL, tail
        assert tail[0].tool_name == 'search', tail
        assert tail[0].call_id == 'c1', tail

    def test_tool_group_compacted_whole_when_boundary(self):
        self.session.config = {'context_compaction_target': {'TEST': 200}}
        tc = ToolCall(
            call_id='c1',
            function=ToolCallFunction(name='search', arguments={'q': 'x'}),
        )
        self._add('a' * 400)
        self.session.add_message(
            MODEL, 'TEST',
            Message(role=Role.ASSISTANT, content='x', tool_calls=[tc]),
        )
        self.session.add_message(
            MODEL, 'TEST',
            Message(role=Role.TOOL, content='t' * 600,
                    tool_name='search', call_id='c1'),
        )
        self._add('z' * 40)
        to_compact, tail = partition_history(self.session, 'TEST')
        assert [m.content for m in tail] == ['z' * 40], tail
        assert [m.role for m in to_compact] == [
            Role.USER, Role.ASSISTANT, Role.TOOL
        ], to_compact
        assert not any(m.role is Role.TOOL for m in tail), tail

    def test_tool_group_retained_whole_when_it_fits(self):
        self.session.config = {'context_compaction_target': {'TEST': 500}}
        tc = ToolCall(
            call_id='c1',
            function=ToolCallFunction(name='search', arguments={'q': 'x'}),
        )
        self._add('a' * 400)
        self.session.add_message(
            MODEL, 'TEST',
            Message(role=Role.ASSISTANT, content='x', tool_calls=[tc]),
        )
        self.session.add_message(
            MODEL, 'TEST',
            Message(role=Role.TOOL, content='t' * 400,
                    tool_name='search', call_id='c1'),
        )
        self._add('z' * 40)
        to_compact, tail = partition_history(self.session, 'TEST')
        assert to_compact == [], to_compact
        assert [m.role for m in tail] == [
            Role.USER, Role.ASSISTANT, Role.TOOL, Role.USER
        ], tail
        assert tail[1].tool_calls[0].call_id == 'c1', tail[1]
        assert tail[2].call_id == 'c1', tail[2]

    def test_extra_reserve_shrinks_retained_tail(self):
        self.session.config = {'context_compaction_target': {'TEST': 150}}
        for c in ('a' * 400, 'b' * 400, 'c' * 400):
            self._add(c)
        _, plain_tail = partition_history(self.session, 'TEST')
        assert len(plain_tail) == 2, plain_tail
        assert _tail_content_of(plain_tail[0].content) == 'b' * 16
        _, reserved_tail = partition_history(
            self.session, 'TEST', extra_reserve=50
        )
        assert len(reserved_tail) == 1, reserved_tail
        assert reserved_tail[0].content.startswith(CONTINUED_MESSAGE_HEADER)


class TestSplitMessage(unittest.TestCase):
    """Tests for split_message."""
    def test_split_at_line_boundary(self):
        content = '\n'.join(
            f'line {i:03d}: some content for the fixture'
            for i in range(100)
        )
        m = Message(role=Role.USER, content=content)
        head, tail = split_message(m, 500)
        assert head.content + _tail_content_of(tail) == content
        assert head.content.endswith('\n'), head.content[-40:]
        assert len(tail) <= 500, len(tail)
        assert head.sequence == m.sequence
        assert head.role == Role.USER
        assert head.thinking is None

    def test_split_falls_back_to_space_boundary(self):
        content = ' '.join(['supercalifragilistic' * 3] * 100)
        m = Message(role=Role.USER, content=content)
        head, tail = split_message(m, 400)
        assert head.content + _tail_content_of(tail) == content
        assert head.content.endswith(' '), head.content[-40:]

    def test_split_exact_index_without_boundaries(self):
        content = 'a' * 1000
        m = Message(role=Role.USER, content=content)
        head, tail = split_message(m, 400)
        expected_tail = 400 - (len(CONTINUED_MESSAGE_HEADER) + 1)
        assert head.content == 'a' * (1000 - expected_tail)
        assert _tail_content_of(tail) == 'a' * expected_tail

    def test_tail_respects_budget_when_snap_overshoots(self):
        content = 'a' * 100 + '\n' + 'b' * 500
        m = Message(role=Role.USER, content=content)
        retain = len(CONTINUED_MESSAGE_HEADER) + 1 + 50
        head, tail = split_message(m, retain)
        body = _tail_content_of(tail)
        assert len(body) == 50, len(body)
        assert head.content + body == content

    def test_no_content_retained_when_budget_exhausted(self):
        m = Message(
            role=Role.USER, content='line one\nline two\nline three\nxx'
        )
        head, tail = split_message(m, len(CONTINUED_MESSAGE_HEADER) + 1)
        assert head.content == m.content
        assert _tail_content_of(tail) == ''

    def test_budget_exceeding_content_retains_all(self):
        content = 'hello world\nsecond line'
        m = Message(role=Role.USER, content=content)
        head, tail = split_message(m, 10**9)
        assert head.content == ''
        assert _tail_content_of(tail) == content

    def test_head_gets_fresh_token_estimate(self):
        content = '\n'.join(f'line {i}' for i in range(200))
        m = Message(
            role=Role.USER, content=content, estimated_tokens=99999,
        )
        head, tail = split_message(m, 500)
        assert head.estimated_tokens == 0
        assert head.tokens == 0
        assert head.id is None

    def test_no_digest_without_tool_calls(self):
        m = Message(role=Role.USER, content='abc\ndef')
        head, tail = split_message(m, 10**9)
        assert TOOL_CALLS_HEADER not in tail
        assert head.tool_calls is None

    def test_digest_lists_all_tool_calls(self):
        tc1 = ToolCall(
            call_id='c1',
            function=ToolCallFunction(
                name='search', arguments={'query': 'cats'},
            ),
        )
        tc2 = ToolCall(
            call_id='c2',
            function=ToolCallFunction(
                name='sum', arguments={'numbers': [1, 2, 3]},
            ),
        )
        content = 'part one\npart two\npart three\npart four'
        m = Message(
            role=Role.ASSISTANT, content=content, tool_calls=[tc1, tc2],
        )
        head, tail = split_message(m, 10**9)
        assert head.tool_calls is m.tool_calls
        assert len(head.tool_calls) == 2
        assert '- [search] [query: cats]' in tail
        assert '- [sum] [numbers: [1, 2, 3]]' in tail
        assert _tail_content_of(tail) == content

    def test_digest_renders_nested_tool_call_as_placeholder(self):
        inner = ToolCall(function=ToolCallFunction(
            name='get_number', arguments={},
        ))
        outer = ToolCall(function=ToolCallFunction(
            name='process', arguments={'data': inner},
        ))
        m = Message(
            role=Role.ASSISTANT, content='x', tool_calls=[outer],
        )
        head, tail = split_message(m, 10**9)
        assert '- [process] [data: <nested: get_number>]' in tail
        assert 'ToolCallFunction' not in tail
        assert head.tool_calls == [outer]

    def test_digest_truncates_long_argument_values(self):
        tc = ToolCall(function=ToolCallFunction(
            name='write', arguments={'content': 'y' * 500},
        ))
        m = Message(role=Role.ASSISTANT, content='x', tool_calls=[tc])
        head, tail = split_message(m, 10**9)
        digest_line = [
            line for line in tail.splitlines()
            if line.startswith('- [write]')
        ][0]
        assert len(digest_line) < 200, len(digest_line)
        assert digest_line.endswith('...]')
        assert head.tool_calls == [tc]

    def test_digest_caps_many_tool_calls(self):
        calls = [
            ToolCall(
                call_id=f'c{i}',
                function=ToolCallFunction(
                    name=f'op{i}', arguments={'x': i},
                ),
            )
            for i in range(200)
        ]
        digest = _format_tool_calls_digest(calls)
        assert len(digest) <= DIGEST_MAX_TOTAL_CHARS + 64, len(digest)
        omitted = len(calls) - digest.count('\n- [')
        assert omitted > 0
        assert digest.endswith(DIGEST_OMITTED_MARKER.format(omitted))

    def test_digest_hard_truncates_oversized_first_call(self):
        tc = ToolCall(
            call_id='c1',
            function=ToolCallFunction(
                name='big',
                arguments={f'p{i}': 'y' * 100 for i in range(20)},
            ),
        )
        digest = _format_tool_calls_digest([tc])
        assert len(digest) <= DIGEST_MAX_TOTAL_CHARS, len(digest)
        assert digest.startswith(TOOL_CALLS_HEADER + '\n- [big]')
        assert digest.endswith('...')

    def test_digest_unchanged_when_under_cap(self):
        tc = ToolCall(
            call_id='c1',
            function=ToolCallFunction(
                name='search', arguments={'query': 'cats'},
            ),
        )
        digest = _format_tool_calls_digest([tc])
        assert digest == f'{TOOL_CALLS_HEADER}\n- [search] [query: cats]'


class TestRenderTranscript(unittest.TestCase):
    """Tests for render_transcript."""
    def test_default_rendering(self):
        tc = ToolCall(function=ToolCallFunction(
            name='search', arguments={'query': 'cats'},
        ))
        messages = [
            Message(role=Role.USER, content='hi'),
            Message(
                role=Role.ASSISTANT, content='ok', thinking='hmm',
                tool_calls=[tc],
            ),
            Message(role=Role.TOOL, content='the result', tool_name='search'),
            Message(role=Role.SYSTEM, content='rules'),
            Message(
                role=Role.SYSTEM, content='old summary', is_compaction=True,
            ),
        ]
        result = render_transcript(messages)
        assert result == (
            '[user] hi\n\n[thinking] hmm\n[assistant] ok\n'
            '[called search] {"query": "cats"}\n\n'
            '[tool: search] the result\n\n[system] rules\n\n'
            '[previous summary] old summary'
        ), result

    def test_drop_thinking_and_tool_content(self):
        tc = ToolCall(function=ToolCallFunction(
            name='search', arguments={'query': 'q' * 200},
        ))
        messages = [
            Message(
                role=Role.ASSISTANT, content='ok', thinking='hmm',
                tool_calls=[tc],
            ),
            Message(role=Role.TOOL, content='the result', tool_name='search'),
        ]
        result = render_transcript(
            messages, include_tool_content=False, include_thinking=False
        )
        assert result == (
            '[assistant] ok\n[called search] {"query": "' + 'q' * 89 + '...'
        ), result


class TestResolveCompactionContent(unittest.TestCase):
    """Tests for _resolve_compaction_content."""
    def _chat(self, content, thinking):
        return ChatResponse(
            model=MODEL, done=True,
            message=Message(
                role=Role.ASSISTANT, content=content, thinking=thinking,
            ),
        )

    def test_prefers_chat_content(self):
        response = self._chat('summary', 'reasoning')
        assert _resolve_compaction_content(response) == 'summary'

    def test_falls_back_to_chat_thinking(self):
        response = self._chat('', 'reasoning')
        assert _resolve_compaction_content(response) == 'reasoning'
        response = self._chat('   \n', 'reasoning')
        assert _resolve_compaction_content(response) == 'reasoning'

    def test_falls_back_to_generate_thinking(self):
        response = GenerateResponse(
            model=MODEL, response='', done=True, thinking='reasoning',
        )
        assert _resolve_compaction_content(response) == 'reasoning'
        response = GenerateResponse(
            model=MODEL, response='summary', done=True,
            thinking='reasoning',
        )
        assert _resolve_compaction_content(response) == 'summary'

    def test_returns_empty_without_usable_text(self):
        assert _resolve_compaction_content(None) == ''
        response = self._chat('', None)
        assert _resolve_compaction_content(response) == ''
        response = self._chat('  ', '  ')
        assert _resolve_compaction_content(response) == ''


class TestAutocompactAdapterResolution(unittest.TestCase):
    """Autocompact adapter lookup resolves via the ADAPTERS registry
        and rejects unknown names. No Ollama calls.
    """
    def setUp(self):
        initialize(True)
        self.session = Session('adapter_test', portable=True)

    def tearDown(self):
        _clean_hola()

    def test_unknown_adapter_raises_value_error(self):
        self.session.add_message(
            MODEL, 'TEST', Message(role=Role.USER, content='compact me')
        )
        self.session.add_message(
            MODEL, 'TEST', Message(role=Role.USER, content='keep me')
        )
        self.session.config = {
            'models': {'DEFAULT': MODEL},
            'adapters': {MODEL: 'not_a_real_adapter'},
            'context_compaction_target': {'TEST': 1},
        }
        with self.assertRaises(ValueError):
            asyncio.run(autocompact(
                self.session, None, 'TEST', force=True, request="Test"
            ))


class TestAutocompactDefaults(unittest.TestCase):
    """Offline autocompact behavior when session config lacks model
        entries and when no request is given. No Ollama calls: the
        `None` client fails every attempt, producing the truncation
        fallback.
    """
    def setUp(self):
        initialize(True)
        self.session = Session('defaults_test', portable=True)

    def tearDown(self):
        _clean_hola()

    def _add_turns(self, count):
        for i in range(count):
            self.session.add_message(
                MODEL, 'TEST', Message(role=Role.USER, content=f'msg {i}')
            )
            self.session.add_message(
                MODEL, 'TEST',
                Message(role=Role.ASSISTANT, content=f'reply {i}')
            )

    def test_missing_models_config_uses_default_model(self):
        self.session.config = {
            'compaction_retries': 0,
            'context_compaction_target': {'TEST': 1},
        }
        self._add_turns(1)
        with self.assertLogs('hola.session.compaction', level='WARNING'):
            result, error = asyncio.run(autocompact(
                self.session, None, 'TEST', force=True, request="Test"
            ))
        assert result is not None
        assert result.model == 'default-model', result.model
        history = self.session.get_history(
            'TEST', only_since_last_compaction=False
        )
        compaction = [m for m in history if m.is_compaction]
        assert len(compaction) == 1, history
        assert compaction[0].model == 'default-model', compaction[0].model

    def test_missing_request_derives_from_user_messages(self):
        self.session.config = {
            'compaction_retries': 0,
            'context_compaction_target': {'TEST': 1},
        }
        self._add_turns(3)
        with self.assertLogs('hola.session.compaction', level='WARNING'):
            result, error = asyncio.run(autocompact(
                self.session, None, 'TEST', force=True
            ))
        assert result is not None
        assert result.content.startswith(
            '<context>\n[user]: msg 0\n\n[user]: msg 1\n\n'
            '[user]: msg 2\n</context>\n\n'
        ), result.content
        assert COMPACTION_FAILED_MESSAGE in result.content, result.content
        assert isinstance(error, Exception), error

    def test_format_user_messages(self):
        assert format_user_messages([]) == ''
        assert format_user_messages(['only']) == '[user]: only'
        assert format_user_messages(['first', 'second']) == (
            '[user]: first\n\n[user]: second'
        )

    def test_existing_compaction_rolls_into_new_summary(self):
        self.session.config = {
            'compaction_retries': 0,
            'models': {'DEFAULT': MODEL},
            'adapters': {MODEL: 'tool_enabled_chat_adapter'},
            'context_compaction_target': {'TEST': 1},
        }
        for i in range(2):
            self.session.add_message(
                MODEL, 'TEST', Message(role=Role.USER, content=f'msg {i}')
            )
        self.session.add_compaction(
            MODEL, 'TEST', 'old summary',
            [m.id for m in self.session.get_history('TEST')],
        )
        for i in range(2, 4):
            self.session.add_message(
                MODEL, 'TEST', Message(role=Role.USER, content=f'msg {i}')
            )
        with self.assertLogs('hola.session.compaction', level='WARNING'):
            result, error = asyncio.run(autocompact(
                self.session, None, 'TEST', force=True, request="Test"
            ))
        assert result is not None
        assert COMPACTION_FAILED_MESSAGE in result.content, result.content
        assert isinstance(error, Exception), error
        # Target 1 token retains nothing, so the new summary
        # replaces the whole window, old summary included.
        history = self.session.get_history('TEST')
        assert len(history) == 1, history
        assert history[0].is_compaction is True, history
        all_history = self.session.get_history(
            'TEST', only_since_last_compaction=False
        )
        old = [m for m in all_history if m.content == 'old summary']
        assert len(old) == 1, all_history
        assert old[0].compacted_by == history[0].id, old[0]

    def test_on_threshold_called_when_compacting(self):
        self.session.config = {
            'compaction_retries': 0, 'models': {'DEFAULT': MODEL},
            'adapters': {MODEL: 'tool_enabled_chat_adapter'},
            'context_compaction_target': {'TEST': 1},
            'context_threshold': 1,
        }
        self._add_turns(1)
        calls = 0
        async def on_threshold() -> None:
            nonlocal calls
            calls += 1
        result, error = asyncio.run(autocompact(
            self.session, None, 'TEST', request="Test",
            on_threshold=on_threshold,
        ))
        assert calls == 1, calls
        assert result is not None
        assert isinstance(error, Exception), error

    def test_on_threshold_not_called_below_threshold(self):
        self.session.add_message(
            MODEL, 'TEST', Message(role=Role.USER, content='tiny')
        )
        calls = 0
        async def on_threshold() -> None:
            nonlocal calls
            calls += 1
        result, error = asyncio.run(autocompact(
            self.session, None, 'TEST', request="Test",
            on_threshold=on_threshold,
        ))
        assert calls == 0, calls
        assert result is None
        assert error is None

    def test_serialize_recent_user_messages(self):
        self._add_turns(7)
        serialized = _serialize_recent_user_messages(self.session, 'TEST')
        assert serialized is not None
        assert serialized == '\n\n'.join(
            f'[user]: msg {i}' for i in range(2, 7)
        ), serialized

    def test_serialize_recent_user_messages_empty(self):
        for i in range(3):
            self.session.add_message(
                MODEL, 'TEST', Message(role=Role.ASSISTANT, content=f'r{i}')
            )
        assert _serialize_recent_user_messages(self.session, 'TEST') is None


class TestAutocompactRetries(unittest.TestCase):
    """Autocompact retry and backoff behavior, exercised offline with a
        `None` client so no Ollama calls are made. The `None` client
        raises `AttributeError` on every attempt.
    """
    def setUp(self):
        initialize(True)
        self.session = Session('retry_test', portable=True)

    def tearDown(self):
        _clean_hola()

    def _configure(self, **overrides):
        config = {
            'models': {'DEFAULT': MODEL},
            'context_compaction_target': {'TEST': 1},
        }
        config.update(overrides)
        self.session.config = config
        self.session.add_message(
            MODEL, 'TEST', Message(role=Role.USER, content='compact me')
        )
        self.session.add_message(
            MODEL, 'TEST', Message(role=Role.USER, content='keep me')
        )

    def test_retries_then_falls_back(self):
        self._configure(
            compaction_retries=1, compaction_retry_delay=0,
            compaction_retry_delay_mult=2.0,
        )
        with self.assertLogs(
            'hola.session.compaction', level='WARNING'
        ) as cm:
            result, error = asyncio.run(autocompact(
                self.session, None, 'TEST', force=True, request="Test"
            ))
        assert result is not None
        assert COMPACTION_FAILED_MESSAGE in result.content, result.content
        assert isinstance(error, Exception), error
        warnings = [
            r.getMessage() for r in cm.records if r.levelname == 'WARNING'
        ]
        assert len(warnings) == 2, warnings
        assert 'attempt 1/2' in warnings[0], warnings
        assert 'attempt 2/2' in warnings[1], warnings
        assert all(
            w.split('): ', 1)[-1].strip() for w in warnings
        ), warnings
        history = self.session.get_history(
            'TEST', only_since_last_compaction=False
        )
        assert any(m.is_compaction for m in history), history

    def test_backoff_respects_delay_and_multiplier(self):
        self._configure(
            compaction_retries=3, compaction_retry_delay=0.05,
            compaction_retry_delay_mult=3.0,
        )
        start = perf_counter()
        with self.assertLogs('hola.session.compaction', level='WARNING'):
            asyncio.run(autocompact(
                self.session, None, 'TEST', force=True, request="Test"
            ))
        elapsed = perf_counter() - start
        # two sleeps: 0.05 + 0.15; a multiplier of 1 would total 0.10
        assert elapsed >= 0.18, elapsed

    def test_debug_reraises_without_retry(self):
        self._configure(compaction_retries=3, compaction_retry_delay=0.05)
        with self.assertLogs(
            'hola.session.compaction', level='WARNING'
        ) as cm:
            with self.assertRaises(AttributeError):
                asyncio.run(autocompact(
                    self.session, None, 'TEST', force=True, debug=True,
                    request="Test",
                ))
        warnings = [r for r in cm.records if r.levelname == 'WARNING']
        assert len(warnings) == 1, [r.getMessage() for r in cm.records]


class TestAutocompact(unittest.IsolatedAsyncioTestCase):
    """Real autocompact tests using a fixture and the fake inference
        server. Failure-path tests use a dead-URL client instead.
    """
    @classmethod
    def setUpClass(cls):
        cls.server, cls.thread = fake_server.start_server(
            port=0, server_format="ollama"
        )
        host, port = cls.server.server_address[:2]
        cls.url = f"http://{host}:{port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        initialize(True)
        self.session = Session('autocompact_test', portable=True)
        self.client = OllamaClient(base_url=self.url)
        dead_config = ClientConfig(base_url=DEAD_URL, retry_delay=0.0)
        self.dead_client = OllamaClient(config=dead_config)

    async def asyncTearDown(self):
        await self.client.close()
        await self.dead_client.close()
        _clean_hola()

    async def test_below_threshold_returns_none(self):
        self.session.add_message(
            MODEL, 'TEST', Message(role=Role.USER, content='tiny')
        )
        result, error = await autocompact(
            self.session, None, 'TEST', debug=True, request="Test"
        )
        assert result is None

    async def test_force_compacts_below_threshold(self):
        self.session.config = {
            'models': {'DEFAULT': MODEL},
            'context_compaction_target': {'TEST': 1},
        }
        self.session.add_message(
            MODEL, 'TEST', Message(role=Role.USER, content='first')
        )
        self.session.add_message(
            MODEL, 'TEST', Message(role=Role.USER, content='second')
        )
        result, error = await autocompact(
            self.session, self.client, 'TEST', debug=True, force=True,
            request="Test", compaction_prompt_template=COMPACT_CONTROL,
        )
        assert result is not None
        assert result.role == Role.SYSTEM, result.role
        assert 'Compaction failed' not in result.content, result.content
        history = self.session.get_history(
            'TEST', only_since_last_compaction=True
        )
        assert len(history) == 1, history
        assert history[0].is_compaction is True
        assert history[0].content == result.content
        all_history = self.session.get_history(
            'TEST', only_since_last_compaction=False
        )
        compacted_by = {m.compacted_by for m in all_history if m.compacted_by}
        assert history[0].id in compacted_by

    async def test_force_respects_compaction_target(self):
        self.session.config = {
            'models': {'DEFAULT': MODEL},
            'context_compaction_target': {'TEST': 1},
        }
        for i in range(3):
            self.session.add_message(
                MODEL, 'TEST', Message(role=Role.USER, content=f'number {i}')
            )
        result, error = await autocompact(
            self.session, self.client, 'TEST', debug=True, force=True,
            request="Test", compaction_prompt_template=COMPACT_CONTROL,
        )
        assert result is not None
        all_history = self.session.get_history(
            'TEST', only_since_last_compaction=False
        )
        compacted = [m for m in all_history if m.compacted_by]
        unmarked = [
            m for m in all_history
            if not m.compacted_by and not m.is_compaction
        ]
        # Target 1 token is too small to retain any message, even
        # split, so all three are compacted.
        assert [m.content for m in compacted] == [
            'number 0', 'number 1', 'number 2'
        ], [m.content for m in compacted]
        assert unmarked == [], [m.content for m in unmarked]

    async def test_force_with_empty_history_returns_none(self):
        result, error = await autocompact(
            self.session, self.client, 'TEST', debug=True, force=True,
            request="Test",
        )
        assert result is None

    async def test_force_returns_none_when_only_compaction(self):
        self.session.config = {'models': {'DEFAULT': MODEL}}
        self.session.add_message(
            MODEL, 'TEST', Message(role=Role.USER, content='original')
        )
        ids = [
            m.id for m in self.session.get_history(
                'TEST', only_since_last_compaction=False
            )
        ]
        self.session.add_compaction(
            MODEL, 'TEST', 'existing summary', ids
        )
        result, error = await autocompact(
            self.session, None, 'TEST', debug=True, force=True,
            request="Test",
        )
        assert result is None, result
        assert error is None, error
        all_history = self.session.get_history(
            'TEST', only_since_last_compaction=False
        )
        compactions = [m for m in all_history if m.is_compaction]
        assert len(compactions) == 1, len(compactions)

    async def test_force_returns_none_when_only_candidate_is_compaction(
            self):
        self.session.config = {
            'models': {'DEFAULT': MODEL},
            'context_compaction_target': {'TEST': 15},
        }
        self.session.add_message(
            MODEL, 'TEST', Message(role=Role.USER, content='original')
        )
        ids = [
            m.id for m in self.session.get_history(
                'TEST', only_since_last_compaction=False
            )
        ]
        self.session.add_compaction(
            MODEL, 'TEST', 'existing summary', ids
        )
        self.session.add_message(
            MODEL, 'TEST', Message(role=Role.USER, content='retained')
        )
        result, error = await autocompact(
            self.session, None, 'TEST', debug=True, force=True,
            request="Test",
        )
        assert result is None, result
        assert error is None, error
        all_history = self.session.get_history(
            'TEST', only_since_last_compaction=False
        )
        compactions = [m for m in all_history if m.is_compaction]
        assert len(compactions) == 1, len(compactions)

    def _add_oversized_history(self) -> str:
        self.session.add_message(
            MODEL, 'TEST',
            Message(role=Role.USER, content='Plan the work carefully.'),
        )
        huge = '\n'.join([
            f'chapter {i:03d}: ' + ('detail ' * 11) for i in range(240)
        ])
        self.session.add_message(
            MODEL, 'TEST', Message(role=Role.USER, content=huge),
        )
        return huge

    async def test_autocompact_splits_oversized_last_message(self):
        self.session.config = {'models': {'DEFAULT': MODEL}}
        self._add_oversized_history()
        result, error = await autocompact(
            self.session, self.client, 'TEST', debug=True, force=True,
            request="Test", compaction_prompt_template=COMPACT_CONTROL,
        )
        assert result is not None
        assert result.role == Role.SYSTEM, result.role
        assert 'Compaction failed' not in result.content, result.content
        # Context is prepended to the stored summary, but the
        # retained tail is a separate DB message, not part of it.
        assert result.content.startswith(
            '<context>\nTest\n</context>\n\n'
        ), result.content
        assert CONTINUED_MESSAGE_HEADER not in result.content
        history = self.session.get_history('TEST')
        assert len(history) == 2, history
        assert history[0].is_compaction is True
        assert history[0].content == result.content
        assert history[1].sequence == history[0].sequence + 2
        assert history[1].content.startswith(CONTINUED_MESSAGE_HEADER)
        assert 'chapter 239:' in history[1].content, history[1].content
        assert 'chapter 000:' not in history[1].content
        assert 'chapter 200:' in history[1].content
        assert 'chapter 100:' not in history[1].content
        all_history = self.session.get_history(
            'TEST', only_since_last_compaction=False
        )
        compacted = {
            m.compacted_by for m in all_history if m.compacted_by
        }
        assert history[0].id in compacted
        assert len(compacted) == 1, len(compacted)
        post_size = calculate_context_size(history)
        assert post_size < 4096, post_size

    async def test_autocompact_fallback_retains_tail(self):
        self.session.config = {
            'models': {'DEFAULT': 'nonexistent-model'},
            'adapters': {'nonexistent-model': 'tool_enabled_chat_adapter'},
        }
        self._add_oversized_history()
        result, error = await autocompact(
            self.session, self.dead_client, 'TEST', debug=False,
            force=True, request="Test",
        )
        assert result is not None
        assert result.role == Role.SYSTEM, result.role
        assert result.content.startswith(
            '<context>\nTest\n</context>\n\n' + COMPACTION_FAILED_MESSAGE
        ), result.content
        assert CONTINUED_MESSAGE_HEADER not in result.content
        history = self.session.get_history('TEST')
        assert len(history) == 2, history
        assert history[0].is_compaction is True
        assert history[0].content == result.content
        assert history[1].sequence == history[0].sequence + 2
        assert history[1].content.startswith(CONTINUED_MESSAGE_HEADER)
        assert 'chapter 239:' in history[1].content
        assert 'chapter 000:' not in history[1].content
        all_history = self.session.get_history(
            'TEST', only_since_last_compaction=False
        )
        compacted = {
            m.compacted_by for m in all_history if m.compacted_by
        }
        assert history[0].id in compacted

    async def test_autocompact_tail_keeps_whole_messages_after_split(self):
        self.session.config = {
            'models': {'DEFAULT': MODEL},
            'context_compaction_target': {'TEST': 100},
        }
        self.session.add_message(
            MODEL, 'TEST', Message(role=Role.USER, content='a' * 400)
        )
        self.session.add_message(
            MODEL, 'TEST', Message(role=Role.USER, content='b' * 400)
        )
        self.session.add_message(
            MODEL, 'TEST', Message(role=Role.USER, content='c' * 40)
        )
        result, error = await autocompact(
            self.session, self.client, 'TEST', debug=True, force=True,
            request="Test", compaction_prompt_template=COMPACT_CONTROL,
        )
        assert result is not None
        history = self.session.get_history('TEST')
        # Split suffix of `b` sits immediately after the compaction;
        # the whole `c` message follows in its appended row.
        assert len(history) == 3, history
        assert history[1].sequence == history[0].sequence + 2
        assert history[1].content.startswith(CONTINUED_MESSAGE_HEADER)
        assert _tail_content_of(history[1].content) == 'b' * 198
        assert history[2].content == 'c' * 40
        assert history[2].sequence > history[1].sequence
        full = self.session.get_history(
            'TEST', only_since_last_compaction=False
        )
        originals = [m for m in full if m.compacted_by == history[0].id]
        assert len(originals) == 3, originals
        assert {m.content for m in originals} == {
            'a' * 400, 'b' * 400, 'c' * 40
        }, originals
        assert len({m.content for m in history}) == len(history), history

    async def _run_autocompact(
            self, adapter_name, *,
            request="Outline a new software system.",
            debug=False, fail=False,
        ) -> tuple[Session, Message | None, Exception | None]:
        initialize(True)
        session = Session('autocompact_test', portable=True)
        load_fixture(session, COMPACTION_FIXTURE)
        config = session.config
        if fail:
            config['compaction_retry_delay'] = 0
        config['adapters'] = {MODEL: adapter_name}
        session.config = config
        result, error = await autocompact(
            session, self.dead_client if fail else self.client,
            'EXECUTING', debug=debug, request=request,
            compaction_prompt_template=COMPACT_CONTROL,
        )
        return session, result, error

    async def test_autocompact_basic(self):
        for name in ADAPTERS:
            with self.subTest(adapter=name):
                try:
                    start = perf_counter()
                    session, result, error = await self._run_autocompact(
                        name, debug=True
                    )
                    end = perf_counter()
                    assert result is not None, f'{name} returned None'
                    assert result.role == Role.SYSTEM, result.role
                    assert 'Compaction failed' not in result.content, result
                    print(f"\nCompaction result ({name}: {end-start:.2f}s):")
                    print(result.content)

                    history = session.get_history(
                        'EXECUTING', only_since_last_compaction=True
                    )
                    assert len(history) >= 1
                    compact_msg = history[0]
                    assert compact_msg.content == result.content
                    assert compact_msg.is_compaction is True

                    all_history = session.get_history(
                        'EXECUTING', only_since_last_compaction=False
                    )
                    compacted = {
                        m.compacted_by for m in all_history if m.compacted_by
                    }
                    assert compact_msg.id in compacted
                finally:
                    _clean_hola()

    async def test_autocompact_fallback(self):
        for name in ADAPTERS:
            with self.subTest(adapter=name):
                with self.assertLogs(
                    'hola.session.compaction', level='WARNING'
                ) as cm:
                    session, result, error = await self._run_autocompact(
                        name, fail=True,
                    )
                try:
                    assert result is not None, f'{name} returned None'
                    assert result.role == Role.SYSTEM, result.role
                    assert COMPACTION_FAILED_MESSAGE in result.content
                    assert isinstance(error, Exception), error

                    history = session.get_history(
                        'EXECUTING', only_since_last_compaction=True
                    )
                    assert len(history) >= 1
                    assert history[0].is_compaction is True
                    assert COMPACTION_FAILED_MESSAGE in history[0].content

                    messages = [r.getMessage() for r in cm.records]
                    assert any('compaction' in m.lower() for m in messages), (
                        messages)
                    warnings = [
                        m for m in messages if 'failed (attempt' in m
                    ]
                    assert len(warnings) >= 2, messages
                    assert all(
                        m.split('): ', 1)[-1].strip() for m in warnings
                    ), warnings
                finally:
                    _clean_hola()


if __name__ == "__main__":
    unittest.main()
