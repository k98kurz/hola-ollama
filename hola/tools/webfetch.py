"""
Web fetch tool using httpx and html.parser.
"""

from __future__ import annotations
from dataclasses import field
from email.message import Message
from html.parser import HTMLParser
from secrets import token_hex
from hola.cache import LRUCache
from hola.errors import (
    ToolExecutionError, validated_dataclass, value_assert
)
from hola.tools.core import tool
import html
import httpx
import urllib.parse


try:
    import html2text
    HAS_HTML2TEXT = True
except ImportError:
    HAS_HTML2TEXT = False


DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

ALLOWED_SCHEMES = {"http", "https"}
HTML_CONTENT_TYPES = {"text/html", "application/xhtml+xml"}

DEFAULT_TIMEOUT = 10
DEFAULT_CHARSET = "utf-8"
READ_CHUNK_BYTES = 65536
MAX_FETCH_BYTES = 10 * 1024 * 1024
MAX_REDIRECTS = 10

KB = 1024
UNLIMITED = -1
DEFAULT_LIMIT_KB = 60
MAX_LIMIT_KB = 10240
CURSOR_TOKEN_BYTES = 2
DOC_CACHE_MAX_ENTRIES = 4
MAX_CURSORS_PER_DOC = 8

TRUNCATED_TEMPLATE = (
    "\n… [truncated: showing characters {start}-{end} of {total}; "
    "pass cursor={cursor!r} to continue]"
)
BEYOND_END_TEMPLATE = (
    "webfetch: offset position {start} is at or past the end of the "
    "document ({total} characters)."
)
EXHAUSTED_MESSAGE = "webfetch: document exhausted; no further content."

ATTR_ALWAYS_KEEP = {"id"}
ATTR_HREF_TAGS = {"a", "area"}
ATTR_SRC_MEDIA_TAGS = {
    "img", "video", "audio", "source", "embed", "iframe", "track",
}

VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
}
DROP_TAGS = {"script", "style", "noscript", "template"}


def convert_to_markdown(html_text: str) -> str:
    """Convert raw HTML to Markdown using `html2text`; caller gates
        on `HAS_HTML2TEXT`.
    """
    value_assert(HAS_HTML2TEXT, "missing html2text dependency")
    converter = html2text.HTML2Text()
    converter.ignore_links = False
    converter.ignore_images = False
    return converter.handle(html_text)


@validated_dataclass
class _Cursor:
    """
        A read position in a cached document. `limit` is in kilobytes
        but `offset` is an absolute character index.
    """

    limit: int
    offset: int
    done: bool = False


@validated_dataclass
class _DocEntry:
    text: str
    cursors: dict[str, _Cursor] = field(default_factory=dict)


_FETCH_CACHE: LRUCache = LRUCache(
    "webfetch.docs", maxsize=DOC_CACHE_MAX_ENTRIES
)


class _CleanHTMLParser(HTMLParser):
    """Parser that strips disallowed attributes and drops head/scripts.
        Relative `href`/`src` values resolve against `base_url`.
    """

    def __init__(self, verbose: bool, base_url: str = ""):
        super().__init__(convert_charrefs=True)
        self.verbose = verbose
        self.base_url = base_url
        self.parts: list[str] = []
        self._drop_stack: list[str] = []

    def _attrs(
            self, tag: str, attrs: list[tuple[str, str | None]]
        ) -> str:
        keep: list[str] = []
        for key, value in attrs:
            lower = key.lower()
            is_link = (
                (tag in ATTR_HREF_TAGS and lower == "href")
                or (tag in ATTR_SRC_MEDIA_TAGS and lower == "src")
            )
            if not (lower in ATTR_ALWAYS_KEEP or is_link):
                continue
            if value is None:
                keep.append(f" {lower}")
                continue
            if is_link:
                value = urllib.parse.urljoin(self.base_url, value)
            k = html.escape(lower, quote=True)
            v = html.escape(value, quote=True)
            keep.append(f' {k}="{v}"')
        return "".join(keep)

    def _drops(self, tag: str) -> bool:
        """Report whether `tag` opens a region dropped in clean mode."""
        return not self.verbose and (tag == "head" or tag in DROP_TAGS)

    def handle_starttag(
            self, tag: str, attrs: list[tuple[str, str | None]]
        ) -> None:
        if self._drop_stack:
            if tag == self._drop_stack[-1]:
                self._drop_stack.append(tag)
            return
        if self._drops(tag):
            self._drop_stack.append(tag)
            return
        attrstr = self._attrs(tag, attrs)
        self.parts.append(f"<{tag}{attrstr}>")

    def handle_startendtag(
            self, tag: str, attrs: list[tuple[str, str | None]]
        ) -> None:
        if self._drop_stack or self._drops(tag):
            return
        attrstr = self._attrs(tag, attrs)
        self.parts.append(f"<{tag}{attrstr} />")

    def handle_endtag(self, tag: str) -> None:
        if self._drop_stack:
            if tag == self._drop_stack[-1]:
                self._drop_stack.pop()
            return
        if tag in VOID_TAGS:
            return
        self.parts.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        if self._drop_stack:
            return
        self.parts.append(html.escape(data, quote=False))

    def handle_comment(self, data: str) -> None:
        if self.verbose and not self._drop_stack:
            self.parts.append(f"<!--{data}-->")

    def handle_decl(self, decl: str) -> None:
        pass

    def handle_pi(self, data: str) -> None:
        pass

    def unknown_decl(self, decl: str) -> None:
        pass

    def get_result(self) -> str:
        return "".join(self.parts)


def parse_content_type(header: str) -> tuple[str, str | None]:
    """Split a Content-Type header value into its lowercase media type
        and charset parameter, e.g. `("text/html", "utf-8")`. Missing
        or malformed values yield `("text/plain", None)`.
    """
    msg = Message()
    msg["content-type"] = header
    charset = msg.get_param("charset")
    if not isinstance(charset, str):
        charset = None
    return msg.get_content_type(), charset


async def read_capped(resp: httpx.Response, max_bytes: int) -> bytes:
    """
        Stream `resp`'s body in chunks, raising `ToolExecutionError`
        if it exceeds `max_bytes`. The true size is unknown once the
        cap trips.
    """
    chunks: list[bytes] = []
    total = 0
    async for chunk in resp.aiter_bytes(READ_CHUNK_BYTES):
        total += len(chunk)
        if total > max_bytes:
            raise ToolExecutionError(
                f"webfetch: response exceeds the {max_bytes} byte limit"
            )
        chunks.append(chunk)
    return b"".join(chunks)


def decode_body(raw: bytes, charset: str | None) -> str:
    """
        Decode `raw` using `charset`, then utf-8. A charset that
        fails is retried with `errors="replace"` before falling
        through, so decoding never raises and never re-reads bytes as
        another encoding.
    """
    for candidate, errors in (
            (charset, "strict"), (charset, "replace"),
            (DEFAULT_CHARSET, "strict"), (DEFAULT_CHARSET, "replace"),
        ):
        if not candidate:
            continue
        try:
            return raw.decode(candidate, errors)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode(DEFAULT_CHARSET, errors="replace")


async def fetch_document(
        url: str, timeout: int = DEFAULT_TIMEOUT, verbose: bool = False,
        max_bytes: int = MAX_FETCH_BYTES
    ) -> str:
    """Download `url` and return Markdown (when `html2text` is
        installed and not verbose) or cleaned HTML for HTML responses,
        or decoded text for anything else. Redirects are followed only
        among the allowed schemes.
    """
    try:
        async with httpx.AsyncClient(
                headers={"User-Agent": DEFAULT_USER_AGENT},
                timeout=timeout, follow_redirects=True,
                max_redirects=MAX_REDIRECTS
            ) as client:
            async with client.stream("GET", url) as resp:
                resp.raise_for_status()
                content_type, charset = parse_content_type(
                    resp.headers.get("content-type", "")
                )
                raw = await read_capped(resp, max_bytes)
                final_url = str(resp.url)
    except httpx.HTTPStatusError as e:
        raise ToolExecutionError(
            f"webfetch: http error: {e.response.status_code} for {url}"
        ) from e
    except httpx.UnsupportedProtocol as e:
        raise ToolExecutionError(
            f"webfetch: unsupported protocol: {e}"
        ) from e
    except httpx.TooManyRedirects:
        raise ToolExecutionError(
            f"webfetch: too many redirects fetching {url}"
        )
    except httpx.HTTPError as e:
        raise ToolExecutionError(f"webfetch: network error: {e}") from e

    text = decode_body(raw, charset)

    if content_type not in HTML_CONTENT_TYPES:
        return text

    if HAS_HTML2TEXT and not verbose:
        return convert_to_markdown(text)

    parser = _CleanHTMLParser(verbose, base_url=final_url)
    try:
        parser.feed(text)
        parser.close()
    except Exception as e:
        raise ToolExecutionError(f"webfetch: parse error: {e}")

    return parser.get_result()


def slice_page(text: str, limit: int, start: int) -> tuple[str, int, int]:
    """
        Return `(page, start, end)` for the window of `limit` kilobytes
        beginning at the character position `start`. A `limit` of
        `UNLIMITED` runs to the end of the document.
    """
    if limit == UNLIMITED:
        end = len(text)
    else:
        end = min(start + limit * KB, len(text))
    return text[start:end], start, end


def format_trailer(start: int, end: int, total: int, cursor: str) -> str:
    """Render the continuation notice appended to a truncated page."""
    return TRUNCATED_TEMPLATE.format(
        start=start, end=end - 1, total=total, cursor=cursor
    )


def new_cursor_token(entry: _DocEntry) -> str:
    """Produce a cursor token that is unused within `entry`."""
    token = token_hex(CURSOR_TOKEN_BYTES)
    while token in entry.cursors:
        token = token_hex(CURSOR_TOKEN_BYTES)
    return token


def prune_cursors(entry: _DocEntry) -> None:
    """Discard the least recently used cursors once `entry` holds too
        many. Use of a cursor moves it to the most-recently-used end.
    """
    while len(entry.cursors) > MAX_CURSORS_PER_DOC:
        entry.cursors.pop(next(iter(entry.cursors)))


@tool(
    name="webfetch",
    description="Fetch a URL and return the cleaned body HTML (head, "
    "scripts, styles, and comments removed unless verbose). Attributes "
    "are stripped to id, href (links), and src (media tags), with "
    "link URLs resolved to absolute form. When the html2text package "
    "is installed, HTML is returned as Markdown unless verbose. "
    "Non-HTML bodies are returned as decoded text. Long documents are "
    "paged: 'limit' is the page size in kilobytes, defaulting to 60, "
    "and a 'limit' of -1 returns everything at once; 'offset' is the "
    "character position to start reading from, matching the positions "
    "reported by the truncation notice. A truncated answer ends with a "
    "cursor token; pass it back as 'cursor' for the next page, which "
    "ignores 'limit' and 'offset'. 'refresh' refetches the URL and "
    "discards any live cursors for it.",
)
async def webfetch(
        url: str, timeout: int = DEFAULT_TIMEOUT, verbose: bool = False,
        limit: int = DEFAULT_LIMIT_KB, offset: int = 0,
        cursor: str | None = None, refresh: bool = False
    ) -> str:
    """Return one page of the document at `url`."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ALLOWED_SCHEMES:
        raise ToolExecutionError(
            f"webfetch: unsupported scheme {parsed.scheme!r}"
        )

    if  (   not isinstance(limit, int)
            or isinstance(limit, bool)
            or (limit != UNLIMITED and limit < 1)
        ):
        raise ToolExecutionError(
            f"webfetch: limit must be -1 or a positive integer, got {limit!r}"
        )
    if limit > MAX_LIMIT_KB:
        limit = MAX_LIMIT_KB
    if  (   not isinstance(offset, int)
            or isinstance(offset, bool)
            or offset < 0
        ):
        raise ToolExecutionError(
            f"webfetch: offset must be a non-negative integer, "
            f"got {offset!r}"
        )
    if cursor is not None and not isinstance(cursor, str):
        raise ToolExecutionError(
            f"webfetch: cursor must be a string or None, got {cursor!r}"
        )
    if cursor is not None and refresh:
        raise ToolExecutionError(
            "webfetch: 'cursor' and 'refresh' are mutually exclusive; "
            "omit one of them"
        )

    entry = _FETCH_CACHE.get((url, verbose))

    if cursor is not None:
        if entry is None or cursor not in entry.cursors:
            raise ToolExecutionError(
                f"webfetch: unknown or expired cursor {cursor!r}; refetch "
                "the document to continue"
            )
        page_cursor = entry.cursors.pop(cursor)
        entry.cursors[cursor] = page_cursor
        if page_cursor.done:
            return EXHAUSTED_MESSAGE
        limit = page_cursor.limit
        start = page_cursor.offset
        text = entry.text
    else:
        if entry is None or refresh:
            text = await fetch_document(
                url, timeout=timeout, verbose=verbose,
                max_bytes=MAX_FETCH_BYTES
            )
            entry = _DocEntry(text=text)
            _FETCH_CACHE.put((url, verbose), entry)
        else:
            text = entry.text

        start = offset
        if start >= len(text):
            return BEYOND_END_TEMPLATE.format(
                start=start, total=len(text)
            )

    page, start, end = slice_page(text, limit, start)
    done = end >= len(text)

    if cursor is None:
        cursor = new_cursor_token(entry)
        entry.cursors[cursor] = _Cursor(limit=limit, offset=end, done=done)
        prune_cursors(entry)
    else:
        page_cursor = entry.cursors[cursor]
        page_cursor.offset = end
        page_cursor.done = done

    if done:
        return page
    return page + format_trailer(start, end, len(text), cursor)
