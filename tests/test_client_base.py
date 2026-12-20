"""
Tests for OpenAI-compatible BaseClient request and response mapping.
"""

from http.server import BaseHTTPRequestHandler, HTTPServer
from logging import ERROR
from pathlib import Path
from hola import logger
from hola.client import BaseClient, ClientConfig
from hola.client.exceptions import ClientRequestError
from hola.prompts.adapters import tool_enabled_chat_adapter
from hola.tools.types import ToolCall, ToolCallFunction
from hola.types import (
    ChatRequest,
    GenerateRequest,
    GenerationOptions,
    Message,
    Role,
    ToolDefinition,
)
import importlib.util
import json
import os
import shutil
import tempfile
import threading
import unittest


_scripts = Path(__file__).resolve().parent.parent / 'scripts'
_spec = importlib.util.spec_from_file_location(
    'fake_server', _scripts / 'fake_server.py'
)
fake_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fake_server)


class TestOpenAIClient(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = BaseClient(
            ClientConfig(base_url="http://localhost:1")
        )

    async def asyncTearDown(self):
        await self.client.close()

    async def test_chat_request_serialization(self):
        tool_call = ToolCall(
            function=ToolCallFunction(name="lookup", arguments={"q": "x"}),
        )
        request = ChatRequest(
            model="test-model",
            messages=[
                Message(
                    role=Role.ASSISTANT,
                    content="",
                    tool_calls=[tool_call],
                ),
                Message(
                    role=Role.TOOL,
                    content="result",
                    call_id=tool_call.call_id,
                    tool_name="lookup",
                ),
            ],
            tools=[
                ToolDefinition(
                    name="lookup",
                    description="Look something up.",
                    parameters={"type": "object"},
                ),
            ],
            stream=False,
            options=GenerationOptions(
                temperature=0.25,
                top_p=0.9,
                top_k=5,
                num_predict=32,
                seed=7,
            ),
            keep_alive="1h",
        )
        data = self.client._serialize_chat_request(request)
        assert data["temperature"] == 0.25
        assert data["top_p"] == 0.9
        assert data["top_k"] == 5
        assert data["max_tokens"] == 32
        assert data["seed"] == 7
        assert "options" not in data
        assert "keep_alive" not in data
        assert data["tools"][0]["type"] == "function"
        serialized_call = data["messages"][0]["tool_calls"][0]
        assert serialized_call["id"] == tool_call.call_id
        assert serialized_call["type"] == "function"
        assert json.loads(
            serialized_call["function"]["arguments"]
        ) == {"q": "x"}
        assert data["messages"][1]["tool_call_id"] == tool_call.call_id
        assert data["messages"][1]["name"] == "lookup"

    async def test_adapter_tool_result_roundtrip(self):
        tool_call = ToolCall(
            function=ToolCallFunction(name="lookup", arguments={"q": "x"}),
        )
        request = tool_enabled_chat_adapter(
            "phase instructions",
            [
                Message(role=Role.USER, content="lookup x"),
                Message(
                    role=Role.ASSISTANT, content="",
                    tool_calls=[tool_call],
                ),
                Message(
                    role=Role.TOOL, content="result",
                    call_id=tool_call.call_id, tool_name="lookup",
                ),
            ],
            [],
            model_name="test-model",
        )
        data = self.client._serialize_chat_request(request)
        assert data["messages"][2]["tool_calls"][0]["id"] == tool_call.call_id
        assert data["messages"][3]["tool_call_id"] == tool_call.call_id
        assert data["messages"][3]["name"] == "lookup"

    async def test_tool_message_without_call_id_raises(self):
        with self.assertRaises(ValueError):
            self.client._serialize_message(
                Message(role=Role.TOOL, content="result")
            )

    async def test_nonstream_chat_parsing(self):
        data = {
            "model": "test-model",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "hello",
                        "reasoning_content": "thinking",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "lookup",
                                    "arguments": "{\"q\": \"x\"}",
                                },
                            },
                        ],
                    },
                },
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 6},
        }
        response = self.client._parse_chat_response(data, "fallback")
        assert response.model == "test-model"
        assert response.message.content == "hello"
        assert response.message.thinking == "thinking"
        assert response.message.tool_calls[0].call_id == "call_1"
        assert response.message.tool_calls[0].function.name == "lookup"
        assert response.message.tool_calls[0].function.arguments == {"q": "x"}
        assert response.prompt_tokens == 5
        assert response.output_tokens == 6

    async def test_stream_tool_call_accumulation(self):
        accumulator: dict[int, dict] = {}
        self.client._accumulate_tool_calls(
            accumulator,
            [
                {
                    "index": 0,
                    "id": "call_1",
                    "function": {
                        "name": "lookup",
                        "arguments": "{\"q\":",
                    },
                },
            ],
        )
        self.client._accumulate_tool_calls(
            accumulator,
            [{"index": 0, "function": {"arguments": " \"x\"}"}}],
        )
        calls = self.client._parse_tool_calls(list(accumulator.values()))
        assert calls[0].call_id == "call_1"
        assert calls[0].function.name == "lookup"
        assert calls[0].function.arguments == {"q": "x"}

    async def test_generate_request_and_response(self):
        request = GenerateRequest(
            model="test-model",
            prompt="hello",
            system="be nice",
            stream=False,
            options=GenerationOptions(num_predict=4, temperature=0.1),
        )
        data = self.client._serialize_generate_request(request)
        assert data["prompt"] == "be nice\n\nhello"
        assert data["max_tokens"] == 4
        assert data["temperature"] == 0.1
        assert "options" not in data
        response = self.client._parse_generate_response(
            {
                "model": "test-model",
                "choices": [{"text": "hi", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3},
            },
            "fallback",
        )
        assert response.response == "hi"
        assert response.done is True
        assert response.prompt_tokens == 2
        assert response.output_tokens == 3


class TestOpenAIClientFakeServer(unittest.IsolatedAsyncioTestCase):
    """BaseClient against the fake server in its default llama.cpp
        format, proving the finish/usage chunk merge over real HTTP.
    """
    @classmethod
    def setUpClass(cls):
        cls.server, cls.thread = fake_server.start_server(port=0)
        host, port = cls.server.server_address[:2]
        cls.url = f"http://{host}:{port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.client = BaseClient(ClientConfig(base_url=self.url))

    async def asyncTearDown(self):
        await self.client.close()

    def make_request(self, control: str = "0,2,3,0", stream: bool = True):
        return ChatRequest(
            model="fake",
            messages=[
                Message(role=Role.SYSTEM, content=control),
                Message(role=Role.USER, content="hi"),
            ],
            stream=stream,
        )

    async def test_streaming_usage_merge(self):
        """The trailing usage chunk merges into the held-back finish
            chunk, which carries the resolved stats.
        """
        chunks = [
            c async for c in await self.client.chat(self.make_request())
        ]
        assert chunks[-1].done, chunks[-1]
        assert chunks[-1].done_reason == "stop"
        content = "".join(c.message.content for c in chunks)
        thinking = "".join(c.message.thinking or "" for c in chunks)
        assert content == "content " * 3, content
        assert thinking == "thought " * 2, thinking
        stats = chunks[-1].stats
        assert stats.prompt_tokens > 0, stats
        assert stats.cached_tokens == stats.prompt_tokens // 2, stats
        assert stats.output_tokens == 5, stats

    async def test_streaming_tool_call(self):
        """Tool call deltas parse from OpenAI-style chunks, carrying
            the fake server's call id.
        """
        request = self.make_request(control='0,0,1,2,fake_tool {"q": "x"}')
        chunks = [c async for c in await self.client.chat(request)]
        tool_calls = chunks[-1].message.tool_calls
        assert tool_calls, chunks[-1]
        assert tool_calls[0].function.name == "fake_tool"
        assert tool_calls[0].function.arguments == {"q": "x"}
        assert tool_calls[0].call_id == "call_fake_0"

    async def test_nonstream_usage_parsing(self):
        """Non-streaming responses resolve stats from the usage
            block.
        """
        response = await self.client.chat(self.make_request(stream=False))
        assert response.message.content == "content " * 3
        assert response.message.thinking == "thought " * 2
        stats = response.stats
        assert stats.prompt_tokens > 0, stats
        assert stats.cached_tokens == stats.prompt_tokens // 2, stats
        assert stats.output_tokens == 5, stats


class _BadRequestHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = b'{"error": "bad request detail"}'
        self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args): pass


class TestHttpStatusErrorLogging(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.mkdtemp()
        self._orig_cwd = os.getcwd()
        os.chdir(self._tmp)
        self._reset_loggers()
        self.server = HTTPServer(("127.0.0.1", 0), _BadRequestHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.client = BaseClient(
            ClientConfig(base_url=f"http://127.0.0.1:{self.server.server_port}")
        )

    def _reset_loggers(self):
        for lg in logger._LOGGERS.values():
            for handler in lg.handlers[:]:
                lg.removeHandler(handler)
                handler.close()
        logger._LOGGERS.clear()
        logger._ACTIVE_PORTABLE = None
        logger._LOG_LEVEL = ERROR

    async def asyncTearDown(self):
        await self.client.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self._reset_loggers()
        os.chdir(self._orig_cwd)
        shutil.rmtree(self._tmp, ignore_errors=True)

    async def test_400_logged_to_file(self):
        with self.assertRaises(ClientRequestError):
            await self.client._with_retries(
                lambda: self.client._post("/v1/chat/completions", {})
            )
        contents = (Path.cwd() / ".hola" / "hola.log").read_text()
        assert "HTTP status error 400" in contents, contents
        assert "bad request detail" in contents, contents


if __name__ == "__main__":
    unittest.main()
