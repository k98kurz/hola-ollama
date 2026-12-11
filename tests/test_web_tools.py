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
    MAX_CURSORS_PER_DOC, UNLIMITED, HAS_HTML2TEXT, WebfetchMode,
    _CleanHTMLParser, _DocEntry, _FETCH_CACHE, convert_to_markdown,
    decode_body, fetch_document, format_trailer, normalize_selector,
    parse_content_type, parse_selector, select_elements, slice_page,
    webfetch,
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

SAMPLE_HTML = (
    "<html><head><title>Sample</title></head><body>"
    "<div id='main' class='content extra'>"
    "<p class='note'>first</p>"
    "<p>second</p>"
    "<script>alert(1)</script>"
    "</div>"
    "<a href='/link'>go</a>"
    "</body></html>"
)
PLAIN_TEXT = "just words"


def cache_key(
        url: str, mode: WebfetchMode = WebfetchMode.MARKDOWN,
        selectors: list[str] | None = None
    ) -> tuple:
    """Build the fetch-cache key a document is stored under."""
    return (url, mode.value, tuple(selectors) if selectors else None)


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

    @unittest.skipUnless(HAS_HTML2TEXT, "html2text not installed")
    def test_convert_to_markdown(self):
        html_in = "<h1>T</h1><p>a <a href='/x'>l</a></p>"
        assert convert_to_markdown(html_in).strip() == "# T\n\na [l](/x)"


class TestCleanHTML(unittest.TestCase):
    def test_head_and_script_removed(self):
        html_in = (
            "<html><head><title>T</title><meta charset='utf-8'></head>"
            "<body><p>hi</p><script>alert(1)</script></body></html>"
        )
        parser = _CleanHTMLParser()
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
        parser = _CleanHTMLParser()
        parser.feed(html_in)
        result = parser.get_result()
        assert "secret" not in result
        assert "ok" in result

    def test_attributes_stripped(self):
        html_in = (
            "<html><body><a href='http://x' class='c' id='link1'>l</a>"
            "<img src='http://i.png' class='img'></body></html>"
        )
        parser = _CleanHTMLParser()
        parser.feed(html_in)
        result = parser.get_result()
        assert 'id="link1"' in result
        assert 'href="http://x"' in result
        assert 'src="http://i.png"' in result
        assert "class" not in result

    def test_relative_urls_resolved_against_base(self):
        parser = _CleanHTMLParser(base_url="https://site.test/a/b")
        parser.feed("<a href='/x'>l</a><img src='img/i.png'>")
        result = parser.get_result()
        assert 'href="https://site.test/x"' in result
        assert 'src="https://site.test/a/img/i.png"' in result

    def test_boolean_attribute_preserved(self):
        parser = _CleanHTMLParser()
        parser.feed("<img src><a href='/d' download>l</a>")
        result = parser.get_result()
        assert "<img src>" in result
        assert "download" not in result


class TestSelectorParsing(unittest.TestCase):
    def test_compound_selectors(self):
        assert parse_selector("p") == [[("tag", "p")]]
        assert parse_selector("#main") == [[("id", "main")]]
        assert parse_selector(".note") == [[("class", "note")]]
        assert parse_selector("[href]") == [[("attr", "href")]]
        assert parse_selector("[href=/x]") == [
            [("attrval", "href", "/x")]
        ]
        assert parse_selector("""[href='/x']""") == [
            [("attrval", "href", "/x")]
        ]
        assert parse_selector("DIV#Main.Note[HREF]") == [[
            ("tag", "div"), ("id", "Main"), ("class", "Note"),
            ("attr", "href"),
        ]]

    def test_comma_separated_parts(self):
        assert parse_selector("p, script") == [
            [("tag", "p")], [("tag", "script")],
        ]
        assert parse_selector(" p ,script") == [
            [("tag", "p")], [("tag", "script")],
        ]

    def test_malformed_selectors_rejected(self):
        for bad in ("", ",", "p,", "div div", "#", ".[x]", "[", "[=v]",
                    "[a=v", """[a='v""", "p > div", "@", "1p"):
            with self.assertRaises(ValueError) as e:
                parse_selector(bad)
            assert "selector" in str(e.exception), bad

    def test_normalize_selector_equivalence(self):
        assert normalize_selector(" p , p") == "p,p"
        assert normalize_selector("DIV#Main.Note") == "div#Main.Note"
        assert normalize_selector("div#Main.Note") == "div#Main.Note"
        assert normalize_selector("""[href='/x']""") == "[href=/x]"
        assert normalize_selector("[data-x=a=b]") == "[data-x=a=b]"

    def test_normalize_selector_rejects_malformed(self):
        with self.assertRaises(ValueError):
            normalize_selector("div div")


class TestSelectElements(unittest.TestCase):
    def test_matches_and_nests(self):
        result = select_elements(SAMPLE_HTML, "p")
        assert result.split("\n") == ["<p class=\"note\">first</p>",
                                      "<p>second</p>"]

    def test_compound_and_or(self):
        assert select_elements(SAMPLE_HTML, "div#main.content") == (
            "<div id=\"main\" class=\"content extra\">"
            "<p class=\"note\">first</p>"
            "<p>second</p>"
            "<script>alert(1)</script>"
            "</div>"
        )
        assert select_elements(SAMPLE_HTML, "div.nope, script") == (
            "<script>alert(1)</script>"
        )

    def test_attribute_preserved_and_nested_not_duplicated(self):
        result = select_elements(SAMPLE_HTML, "#main")
        assert 'class="content extra"' in result
        assert result.count("<p") == 2

    def test_void_and_self_closing(self):
        html_in = "<div><img src='a.png'><br>x</div>"
        assert select_elements(html_in, "img") == (
            '<img src="a.png">'
        )
        assert select_elements(html_in, "br") == "<br>"

    def test_no_match_is_empty(self):
        assert select_elements(SAMPLE_HTML, "table") == ""

    def test_data_escaped(self):
        assert select_elements("<p>a &lt; b</p>", "p") == "<p>a &lt; b</p>"

    def test_premature_close_does_not_swallow(self):
        doc = "<div id='m'><p>one</div><p>two</p><a href='/x'>after</a>"
        assert select_elements(doc, "div") == '<div id="m"><p>one</div>'

    def test_unclosed_match_flushed_at_eof(self):
        doc = (
            "<section><p>a</p><section><p>b</p></section><p>c</p>"
        )
        assert select_elements(doc, "section") == (
            "<section><p>a</p><section><p>b</p></section><p>c</p>"
        )

    def test_stray_end_tag_ignored(self):
        doc = (
            "<div id='m'><span>x</span></div></div><p>next</p>"
        )
        assert select_elements(doc, "div") == (
            '<div id="m"><span>x</span></div>'
        )


class TestWebfetchValidation(unittest.IsolatedAsyncioTestCase):
    async def test_bad_arguments(self):
        with self.assertRaises(ValueError) as e:
            await webfetch("ftp://example.com")
        assert "unsupported scheme" in str(e.exception)

        with self.assertRaises(ValueError) as e:
            await webfetch(SMALL_URL, limit=0)
        assert "limit must be" in str(e.exception)

        with self.assertRaises(TypeError) as e:
            await webfetch(SMALL_URL, limit=True)
        assert "limit must be" in str(e.exception)

        with self.assertRaises(ValueError) as e:
            await webfetch(SMALL_URL, offset=-1)
        assert "offset must be" in str(e.exception)

        with self.assertRaises(TypeError) as e:
            await webfetch(SMALL_URL, offset=True)
        assert "offset must be" in str(e.exception)

    async def test_cursor_and_refresh_are_exclusive(self):
        with self.assertRaises(ValueError) as e:
            await webfetch(SMALL_URL, cursor="abcd", refresh=True)
        assert "mutually exclusive" in str(e.exception)

    async def test_unknown_cursor(self):
        with self.assertRaises(ToolExecutionError) as e:
            await webfetch(SMALL_URL, cursor="ffff")
        assert "unknown or expired cursor" in str(e.exception)

    async def test_invalid_mode_rejected(self):
        with self.assertRaises(ValueError) as e:
            await webfetch(SMALL_URL, mode="yaml")
        message = str(e.exception)
        assert "invalid mode" in message
        assert "markdown" in message
        assert "stripped" in message
        assert "raw" in message

    async def test_bad_selectors_rejected(self):
        for bad in ("p", 5, True, {"p"}):
            with self.assertRaises(TypeError) as e:
                await webfetch(SMALL_URL, selectors=bad)
            assert "selectors must be" in str(e.exception), bad

        for bad in (["p", 5], ["p", ["q"]]):
            with self.assertRaises(TypeError) as e:
                await webfetch(SMALL_URL, selectors=bad)
            assert "selectors[" in str(e.exception), bad

        for bad in (["", "   "],):
            with self.assertRaises(ValueError) as e:
                await webfetch(SMALL_URL, selectors=bad)
            assert "selectors[" in str(e.exception), bad

    async def test_malformed_selector_rejected_before_fetch(self):
        """An unreachable URL proves no fetch was attempted."""
        with self.assertRaises(ValueError) as e:
            await webfetch("http://127.0.0.1:1/x", selectors=["div div"])
        assert "combinators" in str(e.exception)

    async def test_mode_member_accepted(self):
        """A `WebfetchMode` member reaches the tool untouched."""
        with self.assertRaises(ValueError) as e:
            await webfetch(SMALL_URL, mode=WebfetchMode.RAW, limit=0)
        assert "limit must be" in str(e.exception)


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

        entry = _FETCH_CACHE.peek(cache_key(LARGE_URL))
        assert len(entry.text) > 2 * KB
        assert "".join(pages) == entry.text
        assert all(c.done for c in entry.cursors.values())
        exhausted = await webfetch(LARGE_URL, cursor=cursor)
        assert exhausted == EXHAUSTED_MESSAGE

    async def test_offset_at_or_beyond_document_end(self):
        await webfetch(LARGE_URL, limit=1)
        document = _FETCH_CACHE.peek(cache_key(LARGE_URL)).text
        for offset in (len(document), len(document) + 5):
            message = await webfetch(LARGE_URL, offset=offset)
            assert message == BEYOND_END_TEMPLATE.format(
                start=offset, total=len(document)
            )

    async def test_unlimited_limit_returns_everything(self):
        document = await webfetch(LARGE_URL, limit=UNLIMITED)
        cached = _FETCH_CACHE.peek(cache_key(LARGE_URL)).text
        assert document == cached
        assert CURSOR_RE.search(document) is None


class TestWebfetchBoundaries(unittest.IsolatedAsyncioTestCase):
    """Boundary behavior on seeded (pre-cached) documents, no network."""

    def setUp(self):
        _FETCH_CACHE.clear()

    def seed(self, text: str) -> None:
        _FETCH_CACHE.put(cache_key(SEEDED_URL), _DocEntry(text=text))

    async def test_offset_at_end_returns_message_not_empty(self):
        self.seed(SEEDED_TEXT)
        result = await webfetch(SEEDED_URL, offset=len(SEEDED_TEXT))
        assert result == BEYOND_END_TEMPLATE.format(
            start=len(SEEDED_TEXT), total=len(SEEDED_TEXT)
        )
        assert _FETCH_CACHE.peek(cache_key(SEEDED_URL)).cursors == {}

    async def test_empty_document_returns_message(self):
        self.seed("")
        result = await webfetch(SEEDED_URL)
        assert result == BEYOND_END_TEMPLATE.format(start=0, total=0)
        assert _FETCH_CACHE.peek(cache_key(SEEDED_URL)).cursors == {}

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
        entry = _FETCH_CACHE.peek(cache_key(SMALL_URL))
        assert len(entry.cursors) == 1
        assert list(entry.cursors.values())[0].done

        again = await webfetch(SMALL_URL)
        assert again == first
        entry = _FETCH_CACHE.peek(cache_key(SMALL_URL))
        assert len(entry.cursors) == 2

        refreshed = await webfetch(SMALL_URL, refresh=True)
        entry = _FETCH_CACHE.peek(cache_key(SMALL_URL))
        assert len(entry.cursors) == 1
        assert len(refreshed) > 0

    async def test_cursors_are_pruned(self):
        for _ in range(MAX_CURSORS_PER_DOC + 4):
            await webfetch(SMALL_URL)
        entry = _FETCH_CACHE.peek(cache_key(SMALL_URL))
        assert len(entry.cursors) == MAX_CURSORS_PER_DOC

    async def test_modes_are_separate_documents(self):
        clean = await webfetch(SMALL_URL)
        stripped = await webfetch(SMALL_URL, mode=WebfetchMode.STRIPPED)
        raw = await webfetch(SMALL_URL, mode=WebfetchMode.RAW)
        assert len(_FETCH_CACHE.keys()) == 3
        assert "<title>" not in clean
        assert "<title>" not in stripped
        assert "<title>" in raw

    async def test_oversized_response_is_rejected(self):
        with self.assertRaises(ToolExecutionError) as e:
            await fetch_document(SMALL_URL, max_bytes=64)
        assert "64 byte limit" in str(e.exception)


class _LocalServerTest(unittest.IsolatedAsyncioTestCase):
    """Runs a throwaway HTTP server for deterministic, offline fetch
        tests. Subclasses set `handler`.
    """

    handler = http.server.BaseHTTPRequestHandler

    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), cls.handler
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

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address
        return f"http://{host}:{port}"

    def setUp(self):
        _FETCH_CACHE.clear()


class _SampleHandler(http.server.BaseHTTPRequestHandler):
    """Serves SAMPLE_HTML at /html and PLAIN_TEXT at /text."""

    def do_GET(self):
        if self.path.startswith("/html"):
            body, content_type = SAMPLE_HTML, "text/html; charset=utf-8"
        elif self.path.startswith("/text"):
            body, content_type = PLAIN_TEXT, "text/plain; charset=utf-8"
        else:
            self.send_error(404)
            return
        payload = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class TestWebfetchModes(_LocalServerTest):
    """Mode and selector behavior against a known document."""

    handler = _SampleHandler

    async def test_raw_returns_document_verbatim(self):
        text = await fetch_document(
            f"{self.base_url}/html", mode=WebfetchMode.RAW
        )
        assert text == SAMPLE_HTML

    async def test_stripped_cleans_document(self):
        text = await fetch_document(
            f"{self.base_url}/html", mode=WebfetchMode.STRIPPED
        )
        assert text == (
            '<html><body><div id="main"><p>first</p><p>second</p></div>'
            f'<a href="{self.base_url}/link">go</a></body></html>'
        )

    @unittest.skipUnless(HAS_HTML2TEXT, "html2text not installed")
    async def test_markdown_converts_document(self):
        text = await fetch_document(
            f"{self.base_url}/html", mode=WebfetchMode.MARKDOWN
        )
        assert text.strip() == "first\n\nsecond\n\n[go](/link)"

    async def test_mode_accepts_its_string_value(self):
        member = await fetch_document(
            f"{self.base_url}/html", mode="raw"
        )
        assert member == SAMPLE_HTML

    async def test_non_html_returned_as_text(self):
        text = await fetch_document(
            f"{self.base_url}/text", mode=WebfetchMode.RAW
        )
        assert text == PLAIN_TEXT

    async def test_selectors_narrow_document(self):
        text = await fetch_document(
            f"{self.base_url}/html", mode=WebfetchMode.RAW,
            selectors=["p"],
        )
        assert text == '<p class="note">first</p>\n<p>second</p>'

    async def test_multiple_selectors_concatenate_in_order(self):
        text = await fetch_document(
            f"{self.base_url}/html", mode=WebfetchMode.RAW,
            selectors=["a", "p"],
        )
        expected = (
            '<a href="/link">go</a>\n'
            '<p class="note">first</p>\n<p>second</p>'
        )
        assert text == expected

    async def test_unmatched_selector_produces_no_blank_lines(self):
        text = await fetch_document(
            f"{self.base_url}/html", mode=WebfetchMode.RAW,
            selectors=["table", "p"],
        )
        assert text == '<p class="note">first</p>\n<p>second</p>'

    @unittest.skipUnless(HAS_HTML2TEXT, "html2text not installed")
    async def test_selectors_compose_with_markdown(self):
        text = await fetch_document(
            f"{self.base_url}/html", mode=WebfetchMode.MARKDOWN,
            selectors=["#main"],
        )
        assert text.strip() == "first\n\nsecond"

    async def test_selectors_on_non_html_rejected(self):
        with self.assertRaises(ToolExecutionError) as e:
            await fetch_document(
                f"{self.base_url}/text", selectors=["p"]
            )
        assert "selectors require an HTML response" in str(e.exception)

    async def test_mode_and_selectors_are_separate_documents(self):
        url = f"{self.base_url}/html"
        await webfetch(url, mode=WebfetchMode.RAW, limit=UNLIMITED)
        await webfetch(url, mode=WebfetchMode.STRIPPED, limit=UNLIMITED)
        await webfetch(
            url, mode=WebfetchMode.RAW, selectors=["p"], limit=UNLIMITED
        )
        assert len(_FETCH_CACHE.keys()) == 3

    async def test_equivalent_selectors_share_cache_entry(self):
        url = f"{self.base_url}/html"
        await webfetch(
            url, mode=WebfetchMode.RAW, selectors=["p"], limit=UNLIMITED
        )
        await webfetch(
            url, mode=WebfetchMode.RAW, selectors=[" p ", "p"],
            limit=UNLIMITED
        )
        assert len(_FETCH_CACHE.keys()) == 1

    async def test_empty_selectors_list_means_no_narrowing(self):
        url = f"{self.base_url}/html"
        text = await webfetch(
            url, mode=WebfetchMode.RAW, selectors=[], limit=UNLIMITED
        )
        assert text == SAMPLE_HTML
        assert _FETCH_CACHE.peek(cache_key(
            url, WebfetchMode.RAW
        )) is not None

    async def test_fetch_document_invalid_mode_rejected(self):
        with self.assertRaises(ValueError) as e:
            await fetch_document(
                f"{self.base_url}/html", mode="yaml"
            )
        assert "invalid mode" in str(e.exception)

    async def call(self, **arguments) -> str:
        call = ToolCall(
            function=ToolCallFunction(
                name="webfetch",
                arguments={"url": f"{self.base_url}/html", **arguments},
            ),
        )
        return await execute_tool_call(call)

    async def test_registry_coerces_mode_string(self):
        result = await self.call(mode="raw", limit=UNLIMITED)
        assert result == SAMPLE_HTML
        assert _FETCH_CACHE.peek(cache_key(
            f"{self.base_url}/html", WebfetchMode.RAW
        )) is not None

    async def test_registry_passes_selectors_through(self):
        result = await self.call(mode="stripped", selectors=["p"])
        assert result == "<p>first</p>\n<p>second</p>"

    async def test_registry_rejects_unknown_mode(self):
        with self.assertRaises(ToolExecutionError) as e:
            await self.call(mode="yaml")
        assert "mode" in str(e.exception)


class _RedirectHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(302)
        self.send_header("Location", "file:///etc/hostname")
        self.end_headers()

    def log_message(self, *args):
        pass


class TestWebfetchRedirects(_LocalServerTest):
    """httpx must refuse to follow redirects out of the http scheme."""

    handler = _RedirectHandler

    async def test_redirect_to_file_scheme_rejected(self):
        with self.assertRaises(ToolExecutionError) as e:
            await fetch_document(f"{self.base_url}/start")
        assert "unsupported protocol" in str(e.exception)


class TestWebtoolRegistration(TestWebtoolsBase):
    def test_tools_registered(self):
        names = [t.name for t in list_tools()]
        assert "websearch" in names
        assert "webfetch" in names

    def test_webfetch_schema(self):
        tools = {t.name: t for t in list_tools()}
        props = tools["webfetch"].parameters.get("properties", {})
        for name in ("url", "timeout", "mode", "selectors", "limit",
                     "offset", "cursor", "refresh"):
            assert name in props
        assert props["limit"]["default"] == DEFAULT_LIMIT_KB
        assert props["cursor"]["nullable"] is True
        assert props["url"]["type"] == "string"
        assert props["mode"]["type"] == "string"
        assert props["mode"]["enum"] == ["markdown", "stripped", "raw"]
        assert props["mode"]["default"] == "markdown"
        assert props["selectors"]["type"] == "array"
        assert props["selectors"]["items"] == {"type": "string"}
        assert props["selectors"]["nullable"] is True
        assert "verbose" not in props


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
        assert _FETCH_CACHE.peek(cache_key(SMALL_URL)) is not None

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
