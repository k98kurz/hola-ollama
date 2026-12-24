"""
Fake inference server for harness testing. Serves two
response formats: OpenAI-compatible llama.cpp style by
default (`POST /v1/chat/completions`, SSE chunks ending
with a finish chunk, a usage chunk, and `[DONE]`), and
Ollama style with `--ollama` (`POST /api/chat`, NDJSON
chunks; `POST /api/generate` serves non-streamed
completion responses). Each request is parsed for control configuration
in the system prompt: one CSV line of
`n_sleep,n_thinking,n_content,n_turns,<tool>`, where the
tool field is `name` or `name {json}`. Each turn sleeps
`n_sleep` seconds, emits `n_thinking` "thought " thinking
chunks, then `n_content` "content " chunks, then the tool
call. The tool call is included for the first `n_turns`
turns; later turns emit thinking and content only, so
harness tool loops terminate. An optional `fail_after=N`
line on a later prompt line truncates the stream after N
chunks, leaving the body unterminated so clients observe a
mid-stream failure. The server is stateless:
the current turn is the number of assistant messages
already in the request's messages array. Stdlib only; no
dependencies beyond Python itself.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import json
import sys
import threading
import time


THOUGHT = "thought "
CONTENT = "content "

FORMAT_LLAMACPP = "llamacpp"
FORMAT_OLLAMA = "ollama"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 12345

DEFAULT_N_SLEEP = 1.0
DEFAULT_N_THINKING = 10
DEFAULT_N_CONTENT = 10
DEFAULT_N_TURNS = 3
TIME_BETWEEN_CHUNKS = 0.05

PROMPT_FORMAT = "<n_sleep>,<n_thinking>,<n_content>,<n_turns>,<tool>"
FAIL_AFTER_PREFIX = "fail_after="


@dataclass
class TurnConfig:
    """Control settings governing one fake turn."""
    n_sleep: float = DEFAULT_N_SLEEP
    n_thinking: int = DEFAULT_N_THINKING
    n_content: int = DEFAULT_N_CONTENT
    tool_name: str | None = None
    tool_arguments: dict = field(default_factory=dict)
    n_turns: int = DEFAULT_N_TURNS
    fail_after: int = 0


def warn(message: str) -> None:
    """Report a malformed control value on stderr."""
    print(f"[fake] {message}", file=sys.stderr)


def _number(
        raw: str | None, name: str,
        cast: Callable[[str], int | float], default: int | float
    ) -> int | float:
    """Parse `raw` with `cast`, falling back to `default`."""
    if raw is None:
        return default
    try:
        value = cast(raw)
    except ValueError:
        warn(f"invalid {name} value {raw!r}; using {default}")
        return default
    if value < 0:
        warn(f"negative {name} value {raw!r}; using {default}")
        return default
    return value


def _parse_tool_line(raw: str | None) -> tuple[str | None, dict]:
    """Parse a `name {json}` tool field into a name and arguments
        dict. Malformed arguments fall back to `{}`.
    """
    if not raw:
        return None, {}
    parts = raw.split(None, 1)
    arguments: dict = {}
    if len(parts) > 1:
        try:
            parsed = json.loads(parts[1])
        except json.JSONDecodeError:
            warn(f"invalid tool_call arguments {parts[1]!r}; using {{}}")
        else:
            if isinstance(parsed, dict):
                arguments = parsed
            else:
                warn("tool_call arguments must be a JSON object; using {}")
    return parts[0], arguments


def _fail_after(lines: list[str]) -> int:
    """Read the `fail_after=N` directive from the control prompt's
        later lines, defaulting to 0, which never truncates.
    """
    for line in lines[1:]:
        if line.startswith(FAIL_AFTER_PREFIX):
            return _number(
                line[len(FAIL_AFTER_PREFIX):], "fail_after", int, 0
            )
    return 0


def parse_turn_config(system_prompt: str) -> TurnConfig:
    """Parse the one-line control prompt, a CSV of
        `n_sleep,n_thinking,n_content,n_turns,<tool>` where the
        tool field is `name` or `name {json}`. Missing or
        malformed values fall back to `TurnConfig` defaults; extra
        fields are ignored, and a `fail_after=N` line on a later
        line truncates the Ollama-format stream after N chunks.
    """
    lines = [ln.strip() for ln in system_prompt.splitlines() if ln.strip()]
    fields = (lines[0].split(",", 4) if lines else []) + [None] * 5
    tool_name, arguments = _parse_tool_line(fields[4])
    return TurnConfig(
        n_sleep=_number(fields[0], "n_sleep", float, DEFAULT_N_SLEEP),
        n_thinking=_number(fields[1], "n_thinking", int, DEFAULT_N_THINKING),
        n_content=_number(fields[2], "n_content", int, DEFAULT_N_CONTENT),
        tool_name=tool_name,
        tool_arguments=arguments,
        n_turns=_number(fields[3], "n_turns", int, DEFAULT_N_TURNS),
        fail_after=_fail_after(lines),
    )


def extract_system_prompt(messages: list) -> str:
    """Return the content of the first system message, or `""`."""
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "system":
            content = message.get("content")
            if isinstance(content, str) and content:
                return content
    return ""


def count_turns(messages: list) -> int:
    """Number of assistant messages, i.e. turns already served."""
    return sum(
        1 for message in messages
        if isinstance(message, dict) and message.get("role") == "assistant"
    )


def _tool_payload(config: TurnConfig) -> dict:
    """Build the Ollama `tool_calls` entry for `config`."""
    return {
        "function": {
            "name": config.tool_name,
            "arguments": config.tool_arguments,
        },
    }


def _estimate_prompt_tokens(messages: list) -> int:
    """Rough `prompt_eval_count` from the serialized message list."""
    return max(1, len(json.dumps(messages)) // 4)


def build_stats(
        config: TurnConfig, with_tool: bool,
        prompt_eval_count: int, eval_duration: int
    ) -> dict:
    """Stats fields shared by streamed and non-streamed responses."""
    prompt_duration = prompt_eval_count * 1_000_000
    return {
        "prompt_eval_count": prompt_eval_count,
        "prompt_eval_duration": prompt_duration,
        "eval_count": config.n_thinking + config.n_content + int(with_tool),
        "eval_duration": eval_duration,
        "total_duration": prompt_duration + eval_duration,
        "load_duration": 0,
    }


def build_message_chunks(
        config: TurnConfig, model: str, created_at: str,
        with_tool: bool
    ) -> list[dict]:
    """Build the ordered stream chunks (excluding the final done
        chunk) for one fake turn.
    """
    messages = (
        [{"role": "assistant", "thinking": THOUGHT}] * config.n_thinking
        + [{"role": "assistant", "content": CONTENT}] * config.n_content
    )
    if with_tool:
        messages.append({"role": "assistant", "tool_calls": [
            _tool_payload(config)
        ]})
    return [{"model": model, "created_at": created_at, "message": m,
             "done": False} for m in messages]


def build_openai_usage(
        config: TurnConfig, with_tool: bool, prompt_tokens: int
    ) -> dict:
    """OpenAI-style usage block for one fake turn. Half of the
        measured prompt tokens are reported as cached.
    """
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": (
            config.n_thinking + config.n_content + int(with_tool)
        ),
        "prompt_tokens_details": {"cached_tokens": prompt_tokens // 2},
    }


def build_openai_message_chunks(
        config: TurnConfig, model: str, created: str,
        with_tool: bool
    ) -> list[dict]:
    """Build the ordered OpenAI-style stream chunks (excluding the
        finish and usage chunks) for one fake turn.
    """
    deltas = (
        [{"reasoning_content": THOUGHT}] * config.n_thinking
        + [{"content": CONTENT}] * config.n_content
    )
    chunks = [
        {"model": model, "created": created,
         "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        for delta in deltas
    ]
    if with_tool:
        chunks.append({
            "model": model, "created": created,
            "choices": [{"index": 0, "finish_reason": None, "delta": {
                "tool_calls": [{
                    "index": 0, "id": "call_fake_0", "type": "function",
                    "function": {
                        "name": config.tool_name,
                        "arguments": json.dumps(config.tool_arguments),
                    },
                }],
            }}],
        })
    return chunks


def _now() -> str:
    """UTC timestamp string in Ollama's `created_at` style."""
    return datetime.now(timezone.utc).isoformat()


class FakeServer(ThreadingHTTPServer):
    """Threading HTTP server with an optional request log."""
    daemon_threads = True

    def __init__(
            self, address: tuple[str, int],
            handler: type[BaseHTTPRequestHandler],
            verbose: bool = False,
            server_format: str = FORMAT_LLAMACPP
        ) -> None:
        super().__init__(address, handler)
        self.verbose = verbose
        self.server_format = server_format


class FakeHandler(BaseHTTPRequestHandler):
    """Serves the fake Ollama chat API, deriving each turn from
        the request itself.
    """
    protocol_version = "HTTP/1.1"
    server: FakeServer

    def log_message(self, fmt: str, *args) -> None:
        """Silence the default stderr access log."""

    def handle_one_request(self) -> None:
        """Serve one request line, silently closing when the client
            resets the connection instead of sending one.
        """
        try:
            super().handle_one_request()
        except (ConnectionResetError, BrokenPipeError):
            self.close_connection = True

    def do_POST(self) -> None:
        """Route POST requests to the chat handler for the active
            response format, or to the generate handler in Ollama
            mode.
        """
        ollama = self.server.server_format == FORMAT_OLLAMA
        expected = "/api/chat" if ollama else "/v1/chat/completions"
        if self.path == expected:
            self.handle_chat()
        elif ollama and self.path == "/api/generate":
            self.handle_generate()
        else:
            self.drain_body()
            self.send_json(404, {"error": f"unknown path {self.path}"})

    def handle_chat(self) -> None:
        """Serve one fake chat turn, streamed or not, in the
            server's response format. The server is stateless: the
            turn index is the number of assistant messages already
            present in the request.
        """
        body = self.json_body()
        if body is None:
            return
        messages = body.get("messages") or []
        config = parse_turn_config(extract_system_prompt(messages))
        turn = count_turns(messages)
        with_tool = config.tool_name is not None and turn < config.n_turns
        if self.server.verbose:
            print(
                f"[fake] turn {turn + 1}: sleep={config.n_sleep} "
                f"thinking={config.n_thinking} content={config.n_content} "
                f"tool={config.tool_name or '-'} turns={config.n_turns} "
                f"tool_call={with_tool}",
                flush=True,
            )
        if config.n_sleep > 0:
            time.sleep(config.n_sleep)
        ollama = self.server.server_format == FORMAT_OLLAMA
        if body.get("stream", True):
            if ollama:
                self.stream_turn(body, config, with_tool, messages)
            else:
                self.stream_turn_openai(body, config, with_tool, messages)
        else:
            if ollama:
                self.send_single_turn(body, config, with_tool, messages)
            else:
                self.send_single_turn_openai(
                    body, config, with_tool, messages
                )

    def stream_turn(
            self, body: dict, config: TurnConfig, with_tool: bool,
            messages: list
        ) -> None:
        """Write one turn as chunked NDJSON, flushing per chunk;
            `config.fail_after` truncates the stream after that many
            chunks, leaving the body unterminated.
        """
        model = body.get("model", "fake")
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        created_at = _now()
        start = time.perf_counter_ns()
        chunks = build_message_chunks(config, model, created_at, with_tool)
        try:
            for index, chunk in enumerate(chunks):
                time.sleep(TIME_BETWEEN_CHUNKS)
                self.write_chunk(chunk)
                if config.fail_after and index + 1 >= config.fail_after:
                    self.close_connection = True
                    return
            eval_duration = time.perf_counter_ns() - start
            prompt_eval_count = _estimate_prompt_tokens(messages)
            self.write_chunk({
                "model": model,
                "created_at": _now(),
                "done": True,
                "done_reason": "stop",
                **build_stats(
                    config, with_tool, prompt_eval_count, eval_duration
                ),
            })
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_single_turn(
            self, body: dict, config: TurnConfig, with_tool: bool,
            messages: list
        ) -> None:
        """Send one non-streaming chat response."""
        message: dict = {"role": "assistant"}
        if config.n_thinking:
            message["thinking"] = THOUGHT * config.n_thinking
        if config.n_content:
            message["content"] = CONTENT * config.n_content
        if with_tool:
            message["tool_calls"] = [_tool_payload(config)]
        self.send_json(200, {
            "model": body.get("model", "fake"),
            "created_at": _now(),
            "message": message,
            "done": True,
            "done_reason": "stop",
            **build_stats(
                config, with_tool, _estimate_prompt_tokens(messages), 0
            ),
        })

    def handle_generate(self) -> None:
        """Serve one non-streamed completion response, deriving the
            turn from the `system` prompt's control line. Streaming
            is not simulated; requests are answered as plain JSON.
        """
        body = self.json_body()
        if body is None:
            return
        system = body.get("system") or ""
        config = parse_turn_config(system if isinstance(system, str) else "")
        model = body.get("model", "fake")
        if config.n_sleep > 0:
            time.sleep(config.n_sleep)
        payload: dict = {
            "model": model,
            "created_at": _now(),
            "response": CONTENT * config.n_content,
            "done": True,
            "done_reason": "stop",
        }
        if config.n_thinking:
            payload["thinking"] = THOUGHT * config.n_thinking
        payload.update(build_stats(
            config, False,
            _estimate_prompt_tokens([body.get("prompt") or ""]), 0
        ))
        self.send_json(200, payload)

    def stream_turn_openai(
            self, body: dict, config: TurnConfig, with_tool: bool,
            messages: list
        ) -> None:
        """Write one turn as OpenAI-style SSE: message chunks, a
            finish chunk, a usage chunk with empty choices, and
            `[DONE]`.
        """
        model = body.get("model", "fake")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        created = _now()
        prompt_tokens = _estimate_prompt_tokens(messages)
        chunks = build_openai_message_chunks(
            config, model, created, with_tool
        )
        chunks.append({
            "model": model, "created": created,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        })
        chunks.append({
            "model": model, "created": created, "choices": [],
            "usage": build_openai_usage(config, with_tool, prompt_tokens),
        })
        try:
            for chunk in chunks:
                time.sleep(TIME_BETWEEN_CHUNKS)
                self.write_sse(f"data: {json.dumps(chunk)}\n\n")
            self.write_sse("data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_single_turn_openai(
            self, body: dict, config: TurnConfig, with_tool: bool,
            messages: list
        ) -> None:
        """Send one non-streaming OpenAI-style chat response."""
        message: dict = {
            "role": "assistant",
            "content": CONTENT * config.n_content,
        }
        if config.n_thinking:
            message["reasoning_content"] = THOUGHT * config.n_thinking
        if with_tool:
            message["tool_calls"] = [{
                "id": "call_fake_0", "type": "function",
                "function": {
                    "name": config.tool_name,
                    "arguments": json.dumps(config.tool_arguments),
                },
            }]
        self.send_json(200, {
            "model": body.get("model", "fake"),
            "created": _now(),
            "choices": [{
                "index": 0, "message": message, "finish_reason": "stop",
            }],
            "usage": build_openai_usage(
                config, with_tool, _estimate_prompt_tokens(messages)
            ),
        })

    def write_sse(self, text: str) -> None:
        """Write one chunk-encoded SSE payload, e.g. a `data:` line,
            and flush.
        """
        data = text.encode()
        self.wfile.write(f"{len(data):X}\r\n".encode("ascii"))
        self.wfile.write(data)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    def write_chunk(self, payload: dict) -> None:
        """Write one HTTP chunk-encoded NDJSON line and flush. The
            newline belongs to the chunk payload; the trailing CRLF
            is chunked-transfer framing, which the decoder strips.
        """
        data = json.dumps(payload).encode() + b"\n"
        self.wfile.write(f"{len(data):X}\r\n".encode("ascii"))
        self.wfile.write(data)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    def send_json(self, status: int, payload: dict) -> None:
        """Send a framed JSON response with `status`."""
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def json_body(self) -> dict | None:
        """Read and decode the request body as a JSON object,
            replying 400 when that fails.
        """
        data = self.drain_body()
        if data is None:
            self.send_json(400, {"error": "invalid JSON body"})
            return None
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError:
            self.send_json(400, {"error": "invalid JSON body"})
            return None
        if not isinstance(parsed, dict):
            self.send_json(400, {"error": "body must be a JSON object"})
            return None
        return parsed

    def drain_body(self) -> bytes | None:
        """Consume the request body, returning `None` on a bad
            `Content-Length` header.
        """
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            return None
        return self.rfile.read(length) if length else b""


def start_server(
        host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
        verbose: bool = False, server_format: str = FORMAT_LLAMACPP,
    ) -> tuple[FakeServer, threading.Thread]:
    """Start the fake server on a daemon thread and return it with
        its thread. Pass `port=0` to bind an ephemeral port; the
        actual port is `server.server_address[1]`. `server_format`
        selects the response shape: `llamacpp` (default) or
        `ollama`.
    """
    server = FakeServer(
        (host, port), FakeHandler, verbose=verbose,
        server_format=server_format,
    )
    thread = threading.Thread(
        target=server.serve_forever, name="fake-inference-server", daemon=True
    )
    thread.start()
    return server, thread


def main() -> None:
    """Run the fake server until interrupted."""
    parser = argparse.ArgumentParser(
        description="Fake Ollama inference server for harness testing"
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--ollama", action="store_true",
        help="serve Ollama-style responses instead of llama.cpp",
    )
    args = parser.parse_args()
    server_format = FORMAT_OLLAMA if args.ollama else FORMAT_LLAMACPP
    server = FakeServer(
        (args.host, args.port), FakeHandler, verbose=True,
        server_format=server_format,
    )
    host, port = server.server_address[:2]
    print(f"Fake inference server listening on http://{host}:{port}",
          flush=True)
    print(f"Response format: {server_format}", flush=True)
    print(f"System prompt format: {PROMPT_FORMAT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
