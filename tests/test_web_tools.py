"""
Tests for the websearch and webfetch tools.
"""

from hola.errors import ToolExecutionError
from hola.session.session import Session
from hola.session.storage import initialize
from hola.tools.core import execute_tool_call, list_tools
from hola.tools.types import ToolCall, ToolCallFunction
from hola.tools.webfetch import (
    BEYOND_END_TEMPLATE, DEFAULT_LIMIT_KB, EXHAUSTED_MESSAGE, KB,
    MAX_CURSORS_PER_DOC, UNLIMITED, _CleanHTMLParser, _DocEntry,
    _FETCH_CACHE, decode_body, fetch_document, format_trailer,
    parse_content_type, slice_page, webfetch,
)
from hola.tools.websearch import MAX_RESULTS, websearch
import http.server
import re
import threading
import unittest


LARGE_URL = "https://www.iana.org/domains/reserved"
SMALL_URL = "https://example.com"
SEEDED_URL = "http://seeded.boundary.test"
SEEDED_TEXT = "x" * (2 * KB)
CURSOR_RE = re.compile(r"cursor='([0-9a-f]+)'")


class TestWebtoolsBase(unittest.IsolatedAsyncioTestCase):
    """Base class giving each test a session and an empty fetch cache."""

    def setUp(self):
        initialize(True)
        session_id = self.__class__.__name__.lower()
        self.session = Session(session_id, portable=True)
        _FETCH_CACHE.clear()


class TestWebfetchHelpers(unittest.TestCase):
    def test_slice_page(self):
        text = "x" * 5000
        assert slice_page(text, 1, 0) == (text[:KB], 0, KB)
        assert slice_page(text, 1, KB) == (text[KB:2 * KB], KB, 2 * KB)
        assert slice_page(text, UNLIMITED, 0) == (text, 0, 5000)
        assert slice_page(text, 2, 4000) == ("x" * 1000, 4000, 5000)
        assert slice_page(text, 1, 5000) == ("", 5000, 5000)

    def test_format_trailer(self):
        trailer = format_trailer(0, 1024, 8998, "ab12")
        assert "0-1023" in trailer
        assert "8998" in trailer
        assert "cursor='ab12'" in trailer

    def test_parse_content_type(self):
        got = parse_content_type("text/html; charset=UTF-8")
        assert got == ("text/html", "UTF-8")
        assert parse_content_type("text/plain") == ("text/plain", None)
        assert parse_content_type("nonsense") == ("text/plain", None)

    def test_decode_body(self):
        payload = "héllo".encode("utf-8")
        assert decode_body(payload, "utf-8") == "héllo"
        assert decode_body(payload, None) == "héllo"
        assert decode_body(payload, "not-a-codec") == "héllo"
        assert decode_body(b"h\xc3llo", "utf-8") == "h\ufffdllo"
        assert decode_body(b"\xff\xfe", None) == "\ufffd\ufffd"


class TestCleanHTML(unittest.TestCase):
    def test_head_and_script_removed(self):
        html_in = (
            "<html><head><title>T</title><meta charset='utf-8'></head>"
            "<body><p>hi</p><script>alert(1)</script></body></html>"
        )
        parser = _CleanHTMLParser(verbose=False)
        parser.feed(html_in)
        result = parser.get_result()
        assert "hi" in result
        assert "<title" not in result
        assert "alert" not in result
        assert "<head" not in result
        assert "<script" not in result

    def test_stray_end_tag_inside_head_does_not_leak(self):
        html_in = (
            "<html><head><meta charset='utf-8'></div>"
            "<title>secret</title></head><body>ok</body></html>"
        )
        parser = _CleanHTMLParser(verbose=False)
        parser.feed(html_in)
        result = parser.get_result()
        assert "secret" not in result
        assert "ok" in result

    def test_attributes_stripped(self):
        html_in = (
            "<html><body><a href='http://x' class='c' id='link1'>l</a>"
            "<img src='http://i.png' class='img'></body></html>"
        )
        parser = _CleanHTMLParser(verbose=False)
        parser.feed(html_in)
        result = parser.get_result()
        assert 'id="link1"' in result
        assert 'href="http://x"' in result
        assert 'src="http://i.png"' in result
        assert "class" not in result

    def test_relative_urls_resolved_against_base(self):
        parser = _CleanHTMLParser(
            verbose=False, base_url="https://site.test/a/b"
        )
        parser.feed("<a href='/x'>l</a><img src='img/i.png'>")
        result = parser.get_result()
        assert 'href="https://site.test/x"' in result
        assert 'src="https://site.test/a/img/i.png"' in result

    def test_boolean_attribute_preserved(self):
        parser = _CleanHTMLParser(verbose=False)
        parser.feed("<img src><a href='/d' download>l</a>")
        result = parser.get_result()
        assert "<img src>" in result
        assert "download" not in result

    def test_verbose_includes_head(self):
        html_in = (
            "<html><head><title>T</title></head>"
            "<body><p>hi</p></body></html>"
        )
        parser = _CleanHTMLParser(verbose=True)
        parser.feed(html_in)
        result = parser.get_result()
        assert "<title>" in result
        assert "T" in result


class TestWebfetchValidation(unittest.IsolatedAsyncioTestCase):
    async def test_bad_arguments(self):
        with self.assertRaises(ToolExecutionError) as e:
            await webfetch("ftp://example.com")
        assert "unsupported scheme" in str(e.exception)

        with self.assertRaises(ToolExecutionError) as e:
            await webfetch(SMALL_URL, limit=0)
        assert "limit must be" in str(e.exception)

        with self.assertRaises(ToolExecutionError) as e:
            await webfetch(SMALL_URL, limit=True)
        assert "limit must be" in str(e.exception)

        with self.assertRaises(ToolExecutionError) as e:
            await webfetch(SMALL_URL, offset=-1)
        assert "offset must be" in str(e.exception)

        with self.assertRaises(ToolExecutionError) as e:
            await webfetch(SMALL_URL, offset=True)
        assert "offset must be" in str(e.exception)

    async def test_cursor_and_refresh_are_exclusive(self):
        with self.assertRaises(ToolExecutionError) as e:
            await webfetch(SMALL_URL, cursor="abcd", refresh=True)
        assert "mutually exclusive" in str(e.exception)

    async def test_unknown_cursor(self):
        with self.assertRaises(ToolExecutionError) as e:
            await webfetch(SMALL_URL, cursor="ffff")
        assert "unknown or expired cursor" in str(e.exception)


class TestWebfetchPaging(TestWebtoolsBase):
    async def test_paged_walk_matches_document(self):
        first = await webfetch(LARGE_URL, limit=1)
        match = CURSOR_RE.search(first)
        assert match is not None
        assert len(first) > KB

        cursor = match.group(1)
        pages = [first[:KB]]
        for _ in range(64):
            page = await webfetch(LARGE_URL, cursor=cursor)
            found = CURSOR_RE.search(page)
            if found is None:
                pages.append(page)
                break
            cursor = found.group(1)
            pages.append(page[:KB])

        entry = _FETCH_CACHE.peek((LARGE_URL, False))
        assert len(entry.text) > 2 * KB
        assert "".join(pages) == entry.text
        assert all(c.done for c in entry.cursors.values())
        exhausted = await webfetch(LARGE_URL, cursor=cursor)
        assert exhausted == EXHAUSTED_MESSAGE

    async def test_offset_at_or_beyond_document_end(self):
        await webfetch(LARGE_URL, limit=1)
        document = _FETCH_CACHE.peek((LARGE_URL, False)).text
        for offset in (len(document), len(document) + 5):
            message = await webfetch(LARGE_URL, offset=offset)
            assert message == BEYOND_END_TEMPLATE.format(
                start=offset, total=len(document)
            )

    async def test_unlimited_limit_returns_everything(self):
        document = await webfetch(LARGE_URL, limit=UNLIMITED)
        cached = _FETCH_CACHE.peek((LARGE_URL, False)).text
        assert document == cached
        assert CURSOR_RE.search(document) is None


class TestWebfetchBoundaries(unittest.IsolatedAsyncioTestCase):
    """Boundary behavior on seeded (pre-cached) documents, no network."""

    def setUp(self):
        _FETCH_CACHE.clear()

    def seed(self, text: str) -> None:
        _FETCH_CACHE.put((SEEDED_URL, False), _DocEntry(text=text))

    async def test_offset_at_end_returns_message_not_empty(self):
        self.seed(SEEDED_TEXT)
        result = await webfetch(SEEDED_URL, offset=len(SEEDED_TEXT))
        assert result == BEYOND_END_TEMPLATE.format(
            start=len(SEEDED_TEXT), total=len(SEEDED_TEXT)
        )
        assert _FETCH_CACHE.peek((SEEDED_URL, False)).cursors == {}

    async def test_empty_document_returns_message(self):
        self.seed("")
        result = await webfetch(SEEDED_URL)
        assert result == BEYOND_END_TEMPLATE.format(start=0, total=0)
        assert _FETCH_CACHE.peek((SEEDED_URL, False)).cursors == {}

    async def test_character_offset_mid_document(self):
        self.seed(SEEDED_TEXT)
        page = await webfetch(SEEDED_URL, limit=1, offset=512)
        assert page[:KB] == SEEDED_TEXT[512:512 + KB]
        assert f"characters 512-{511 + KB}" in page
        assert CURSOR_RE.search(page) is not None

    async def test_active_cursor_survives_pruning(self):
        self.seed("q" * (40 * KB))
        first = await webfetch(SEEDED_URL, limit=1)
        cursor = CURSOR_RE.search(first).group(1)
        for _ in range(2 * MAX_CURSORS_PER_DOC):
            await webfetch(SEEDED_URL, cursor=cursor)
            await webfetch(SEEDED_URL, limit=1)
        page = await webfetch(SEEDED_URL, cursor=cursor)
        assert len(page[:KB]) == KB


class TestWebfetchCaching(TestWebtoolsBase):
    async def test_cache_reuse_and_refresh(self):
        first = await webfetch(SMALL_URL)
        entry = _FETCH_CACHE.peek((SMALL_URL, False))
        assert len(entry.cursors) == 1
        assert list(entry.cursors.values())[0].done

        again = await webfetch(SMALL_URL)
        assert again == first
        entry = _FETCH_CACHE.peek((SMALL_URL, False))
        assert len(entry.cursors) == 2

        refreshed = await webfetch(SMALL_URL, refresh=True)
        entry = _FETCH_CACHE.peek((SMALL_URL, False))
        assert len(entry.cursors) == 1
        assert len(refreshed) > 0

    async def test_cursors_are_pruned(self):
        for _ in range(MAX_CURSORS_PER_DOC + 4):
            await webfetch(SMALL_URL)
        entry = _FETCH_CACHE.peek((SMALL_URL, False))
        assert len(entry.cursors) == MAX_CURSORS_PER_DOC

    async def test_verbose_is_a_separate_document(self):
        clean = await webfetch(SMALL_URL)
        verbose = await webfetch(SMALL_URL, verbose=True)
        assert len(_FETCH_CACHE.keys()) == 2
        assert "<title>" not in clean
        assert "<title>" in verbose

    async def test_oversized_response_is_rejected(self):
        with self.assertRaises(ToolExecutionError) as e:
            await fetch_document(SMALL_URL, max_bytes=64)
        assert "64 byte limit" in str(e.exception)


class _RedirectHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(302)
        self.send_header("Location", "file:///etc/hostname")
        self.end_headers()

    def log_message(self, *args):
        pass


class TestWebfetchRedirects(unittest.IsolatedAsyncioTestCase):
    """httpx must refuse to follow redirects out of the http scheme."""

    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), _RedirectHandler
        )
        cls.thread = threading.Thread(
            target=cls.server.serve_forever, daemon=True
        )
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    async def test_redirect_to_file_scheme_rejected(self):
        host, port = self.server.server_address
        with self.assertRaises(ToolExecutionError) as e:
            await fetch_document(f"http://{host}:{port}/start")
        assert "unsupported protocol" in str(e.exception)


class TestWebtoolRegistration(TestWebtoolsBase):
    def test_tools_registered(self):
        names = [t.name for t in list_tools()]
        assert "websearch" in names
        assert "webfetch" in names

    def test_webfetch_schema(self):
        tools = {t.name: t for t in list_tools()}
        props = tools["webfetch"].parameters.get("properties", {})
        for name in ("url", "timeout", "verbose", "limit", "offset",
                     "cursor", "refresh"):
            assert name in props
        assert props["limit"]["default"] == DEFAULT_LIMIT_KB
        assert props["cursor"]["nullable"] is True
        assert props["url"]["type"] == "string"


class TestWebsearchValidation(unittest.IsolatedAsyncioTestCase):
    async def test_bad_arguments(self):
        with self.assertRaises(ToolExecutionError) as e:
            await websearch("")
        assert "non-empty string" in str(e.exception)

        for count in (0, -1, MAX_RESULTS + 1, "five", None, True):
            with self.assertRaises(ToolExecutionError) as e:
                await websearch("python dataclasses", count=count)
            assert "count must be" in str(e.exception)


class TestWebsearchLifecycle(TestWebtoolsBase):
    async def test_websearch_tool_execution(self):
        call = ToolCall(
            function=ToolCallFunction(
                name="websearch",
                arguments={"query": "python dataclasses", "count": 2},
            ),
        )
        result = await execute_tool_call(call, self.session)
        assert isinstance(result, list)
        assert 0 < len(result) <= 2
        for item in result:
            assert "title" in item
            assert "url" in item
            assert "abstract" in item


class TestWebfetchLifecycle(TestWebtoolsBase):
    async def test_webfetch_tool_execution(self):
        call = ToolCall(
            function=ToolCallFunction(
                name="webfetch",
                arguments={"url": SMALL_URL, "limit": UNLIMITED},
            ),
        )
        result = await execute_tool_call(call, self.session)
        assert isinstance(result, str)
        assert len(result) > 0
        assert _FETCH_CACHE.peek((SMALL_URL, False)) is not None

    async def test_explicit_none_cursor_accepted(self):
        """A registry call passing an explicit null cursor reaches the
            tool as `None` instead of failing validation.
        """
        call = ToolCall(
            function=ToolCallFunction(
                name="webfetch",
                arguments={
                    "url": SMALL_URL, "limit": UNLIMITED, "cursor": None,
                },
            ),
        )
        result = await execute_tool_call(call, self.session)
        assert isinstance(result, str)
        assert len(result) > 0

    async def test_bool_integer_argument_rejected(self):
        call = ToolCall(
            function=ToolCallFunction(
                name="webfetch",
                arguments={"url": SMALL_URL, "limit": True},
            ),
        )
        with self.assertRaises(ToolExecutionError) as e:
            await execute_tool_call(call, self.session)
        assert "limit" in str(e.exception)
        assert "bool" in str(e.exception)

    async def test_null_required_argument_rejected(self):
        call = ToolCall(
            function=ToolCallFunction(
                name="webfetch", arguments={"url": None},
            ),
        )
        with self.assertRaises(ToolExecutionError) as e:
            await execute_tool_call(call, self.session)
        assert "url" in str(e.exception)


if __name__ == "__main__":
    unittest.main()
