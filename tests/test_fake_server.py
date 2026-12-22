"""
Tests for the fake Ollama inference server in scripts/fake_server.py.
"""

from hola.ollama.client import OllamaClient
from hola.types import (
    ChatRequest, ChatResponse, GenerateRequest, GenerateResponse, Message,
    Role,
)
from pathlib import Path
import importlib.util
import time
import unittest


_scripts = Path(__file__).resolve().parent.parent / 'scripts'
_spec = importlib.util.spec_from_file_location(
    'fake_server', _scripts / 'fake_server.py'
)
fake_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fake_server)


# <n_sleep>,<n_thinking>,<n_content>,<n_turns>,<tool>
PROMPT = "0,2,3,2,fake_tool {\"city\": \"London\"}"


class TestParseTurnConfig(unittest.TestCase):
    """Bundle parsing tests."""
    def test_parses_all_config_values(self):
        config = fake_server.parse_turn_config(PROMPT)
        assert config.n_sleep == 0.0
        assert config.n_thinking == 2
        assert config.n_content == 3
        assert config.tool_name == "fake_tool"
        assert config.tool_arguments == {"city": "London"}
        assert config.n_turns == 2

    def test_defaults_without_config(self):
        config = fake_server.parse_turn_config("just some text")
        assert config == fake_server.TurnConfig()

    def test_malformed_values_use_defaults(self):
        config = fake_server.parse_turn_config("abc,-2,3,4,t {bad")
        assert config.n_sleep == 1.0
        assert config.n_thinking == 10
        assert config.n_content == 3
        assert config.n_turns == 4
        assert config.tool_name == "t"
        assert config.tool_arguments == {}

    def test_tool_arguments_with_commas(self):
        config = fake_server.parse_turn_config(
            "0,1,1,1,t {\"a\": 1, \"b\": 2}"
        )
        assert config.tool_name == "t"
        assert config.tool_arguments == {"a": 1, "b": 2}


class TestFakeServer(unittest.IsolatedAsyncioTestCase):
    """Bundle end-to-end tests against a live fake server."""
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
        self.client = OllamaClient(base_url=self.url)

    async def asyncTearDown(self):
        await self.client.close()

    async def ask_stream(
            self, history: list[Message] | None = None,
            prompt: str = PROMPT
        ):
        """Ask the fake server, returning accumulated thinking,
            content, tool calls, and whether a done chunk arrived.
        """
        request = ChatRequest(
            model="fake",
            messages=[
                Message(role=Role.SYSTEM, content=prompt),
                Message(role=Role.USER, content="do the thing"),
                *(history or []),
            ],
            stream=True,
        )
        thinking = []
        content = []
        tool_calls = []
        done = False
        async for chunk in await self.client.chat(request):
            if chunk.message.thinking:
                thinking.append(chunk.message.thinking)
            if chunk.message.content:
                content.append(chunk.message.content)
            if chunk.message.tool_calls:
                tool_calls.extend(chunk.message.tool_calls)
            if chunk.done:
                done = True
                break
        return "".join(thinking), "".join(content), tool_calls, done

    async def ask_plain(
            self, history: list[Message] | None = None,
            prompt: str = PROMPT
        ) -> ChatResponse:
        """Ask the fake server without streaming."""
        request = ChatRequest(
            model="fake",
            messages=[
                Message(role=Role.SYSTEM, content=prompt),
                Message(role=Role.USER, content="do the thing"),
                *(history or []),
            ],
            stream=False,
        )
        return await self.client.chat(request)

    async def test_streaming_tool_loop_terminates(self):
        history: list[Message] = []
        for turn in range(3):
            thinking, content, tool_calls, done = await self.ask_stream(
                history
            )
            assert thinking == "thought " * 2
            assert content == "content " * 3
            assert done
            if turn < 2:
                assert len(tool_calls) == 1
                assert tool_calls[0].function.name == "fake_tool"
                assert tool_calls[0].function.arguments == {"city": "London"}
                history.append(Message(
                    role=Role.ASSISTANT,
                    content="",
                    tool_calls=tool_calls,
                ))
                history.append(Message(
                    role=Role.TOOL,
                    content="tool result",
                    tool_name="fake_tool",
                    call_id=tool_calls[0].call_id,
                ))
            else:
                assert tool_calls == []

    async def test_nonstream_tool_loop_terminates(self):
        history: list[Message] = []
        for turn in range(3):
            response = await self.ask_plain(history)
            assert isinstance(response, ChatResponse)
            assert response.message.thinking == "thought " * 2
            assert response.message.content == "content " * 3
            assert response.done
            assert response.stats.prompt_tokens > 0
            if turn < 2:
                assert response.message.tool_calls
                history.append(Message(
                    role=Role.ASSISTANT,
                    content="",
                    tool_calls=response.message.tool_calls,
                ))
                history.append(Message(
                    role=Role.TOOL,
                    content="tool result",
                    tool_name="fake_tool",
                    call_id=response.message.tool_calls[0].call_id,
                ))
            else:
                assert response.message.tool_calls is None

    async def test_n_sleep_delays_response(self):
        start = time.monotonic()
        await self.ask_stream(prompt="0.2")
        elapsed = time.monotonic() - start
        assert elapsed >= 0.2, elapsed

    async def test_generate_endpoint_returns_completion(self):
        request = GenerateRequest(
            model="fake", prompt="do the thing", system=PROMPT,
            stream=False,
        )
        response = await self.client.generate(request)
        assert isinstance(response, GenerateResponse), response
        assert response.response == "content " * 3, response
        assert response.thinking == "thought " * 2, response
        assert response.done
        assert response.prompt_tokens > 0, response

    async def test_generate_endpoint_without_system_prompt(self):
        request = GenerateRequest(
            model="fake", prompt="do the thing", stream=False,
        )
        response = await self.client.generate(request)
        assert isinstance(response, GenerateResponse), response
        # no control line, so TurnConfig defaults apply
        assert response.response == "content " * 10, response
        assert response.thinking == "thought " * 10, response

    async def test_empty_messages_request(self):
        await self.client.load_model("fake")


if __name__ == "__main__":
    unittest.main()
