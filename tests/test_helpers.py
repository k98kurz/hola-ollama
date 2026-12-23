"""
Tests for hola.helpers.
"""

from hola.helpers import render_tool_call, render_tool_result
from hola.tools.types import ToolCall, ToolCallFunction
import unittest


class TestRenderToolResult(unittest.TestCase):
    def test_string_passthrough(self):
        assert render_tool_result("hello") == "hello"

    def test_list_of_strings_joined(self):
        assert render_tool_result(["a", "b", "c"]) == "a\nb\nc"

    def test_none_renders_empty(self):
        assert render_tool_result(None) == ""

    def test_dict_renders_json(self):
        assert render_tool_result({"key": "value"}) == '{"key": "value"}'
        assert render_tool_result({"k": "ü"}) == '{"k": "ü"}'

    def test_exception_renders_message(self):
        assert render_tool_result(ValueError("boom")) == "boom"

    def test_mixed_list_renders_json(self):
        assert render_tool_result(["a", 1]) == '["a", 1]'

    def test_circular_dict_falls_back_to_repr(self):
        d: dict = {}
        d["self"] = d
        assert render_tool_result(d) == repr(d)


class TestRenderToolCall(unittest.TestCase):
    @staticmethod
    def make_call(name: str, arguments: dict, call_id: str = "call_abc"):
        return ToolCall(function=ToolCallFunction(name=name,
            arguments=arguments), call_id=call_id)

    def test_edit_renders_prefixed_diff_body(self):
        call = self.make_call("edit", {"path": "test.txt", "count": 1,
            "old_string": "Hello\nworld", "new_string": "Wullo\nhurld"})
        assert render_tool_call(call) == (
            '<call name="edit" path="test.txt" count="1" id="call_abc">\n'
            "< Hello\n< world\n"
            "> Wullo\n> hurld\n</call>"
        ), render_tool_call(call)

    def test_write_renders_content_body(self):
        call = self.make_call("write", {"path": "a.txt", "content": "hi\nthere"})
        assert render_tool_call(call) == (
            '<call name="write" path="a.txt" id="call_abc">\nhi\nthere\n</call>'
        ), render_tool_call(call)

    def test_python_renders_code_body(self):
        call = self.make_call("python", {"code": "print(1)", "timeout": 5})
        assert render_tool_call(call) == (
            '<call name="python" timeout="5" id="call_abc">\nprint(1)\n</call>'
        ), render_tool_call(call)

    def test_unbundled_tool_has_empty_body(self):
        call = self.make_call("read", {"path": "x.txt"})
        assert render_tool_call(call) == (
            '<call name="read" path="x.txt" id="call_abc"></call>'
        ), render_tool_call(call)

    def test_attribute_values_are_escaped(self):
        call = self.make_call("grep", {"pattern": 'a"b&c<d>', "data": ["x"]})
        assert render_tool_call(call) == (
            '<call name="grep" pattern="a&quot;b&amp;c&lt;d&gt;" '
            'id="call_abc">\n["x"]\n</call>'
        ), render_tool_call(call)

    def test_multiline_attribute_value_stays_on_one_line(self):
        call = self.make_call("websearch", {"query": "l1\nl2"})
        assert render_tool_call(call) == (
            '<call name="websearch" query="l1\\nl2" id="call_abc"></call>'
        ), render_tool_call(call)

    def test_memorize_string_value_renders_body(self):
        call = self.make_call("memorize", {"key": "k", "value": "l1\nl2"})
        assert render_tool_call(call) == (
            '<call name="memorize" key="k" id="call_abc">\nl1\nl2\n</call>'
        ), render_tool_call(call)

    def test_memorize_non_string_value_renders_json_body(self):
        call = self.make_call("memorize", {"key": "k", "value": {"a": 1}})
        assert render_tool_call(call) == (
            '<call name="memorize" key="k" id="call_abc">\n{"a": 1}\n</call>'
        ), render_tool_call(call)

    def test_grep_renders_data_body_and_keeps_pattern_attr(self):
        call = self.make_call("grep", {"pattern": "p", "data": ["a", "b"]})
        assert render_tool_call(call) == (
            '<call name="grep" pattern="p" id="call_abc">\n["a", "b"]\n</call>'
        ), render_tool_call(call)

    def test_grep_without_data_has_empty_body(self):
        call = self.make_call("grep", {"pattern": "p"})
        assert render_tool_call(call) == (
            '<call name="grep" pattern="p" id="call_abc"></call>'
        ), render_tool_call(call)

    def test_add_task_renders_labeled_bodies(self):
        call = self.make_call("add_task", {"phase": "p", "description": "d1",
            "notes": "n1"})
        assert render_tool_call(call) == (
            '<call name="add_task" phase="p" id="call_abc">\n'
            "description:\nd1\n"
            "notes:\nn1\n</call>"
        ), render_tool_call(call)

    def test_add_task_skips_missing_optional_body(self):
        call = self.make_call("add_task", {"phase": "p", "description": "d1"})
        assert render_tool_call(call) == (
            '<call name="add_task" phase="p" id="call_abc">\n'
            "description:\nd1\n</call>"
        ), render_tool_call(call)

    def test_reject_renders_reason_body(self):
        call = self.make_call("reject", {"reason": "fix it\nnow"})
        assert render_tool_call(call) == (
            '<call name="reject" id="call_abc">\nfix it\nnow\n</call>'
        ), render_tool_call(call)

    def test_complete_task_skips_none_body(self):
        call = self.make_call("complete_task", {"phase": "p", "sequence": 1,
            "result": None})
        assert render_tool_call(call) == (
            '<call name="complete_task" phase="p" sequence="1" '
            'id="call_abc"></call>'
        ), render_tool_call(call)


if __name__ == "__main__":
    unittest.main()
