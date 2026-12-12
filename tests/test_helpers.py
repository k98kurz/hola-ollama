"""
Tests for hola.helpers.
"""

from hola.helpers import render_tool_result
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


if __name__ == "__main__":
    unittest.main()
