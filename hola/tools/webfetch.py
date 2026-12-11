"""
Web fetch tool using httpx and html.parser.
"""

from __future__ import annotations
from dataclasses import field
from email.message import Message
from enum import Enum
from html.parser import HTMLParser
from secrets import token_hex
from hola.cache import LRUCache
from hola.errors import (
    ToolExecutionError, validated_dataclass, type_assert, value_assert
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


class WebfetchMode(Enum):
    """Output format for fetched documents. `MARKDOWN` requires the
        `html2text` package and falls back to `STRIPPED` without it.
        `RAW` returns the document exactly as served; combined with
        selectors the output is a best-effort reconstruction of the
        matched elements instead (character references decoded,
        quoting normalized).
    """

    MARKDOWN = "markdown"
    STRIPPED = "stripped"
    RAW = "raw"


def coerce_mode(mode: WebfetchMode | str) -> WebfetchMode:
    """Return `mode` as a `WebfetchMode`. Values that are not members
        or valid value strings raise `ValueError`.
    """
    if isinstance(mode, WebfetchMode):
        return mode
    valid = [member.value for member in WebfetchMode]
    value_assert(
        mode in valid,
        f"webfetch: invalid mode {mode!r}; expected one of {valid}"
    )
    return WebfetchMode(mode)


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

    def __init__(self, base_url: str = ""):
        super().__init__(convert_charrefs=True)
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
        return tag == "head" or tag in DROP_TAGS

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

    def handle_decl(self, decl: str) -> None:
        pass

    def handle_pi(self, data: str) -> None:
        pass

    def unknown_decl(self, decl: str) -> None:
        pass

    def get_result(self) -> str:
        return "".join(self.parts)


SELECTOR_STOP_CHARS = ".#["
SELECTOR_ATTR_STOP_CHARS = "=]"


def parse_selector(selector: str) -> list[list[tuple]]:
    """Parse a comma-separated list of compound selectors into token
        parts. Each part is an AND of tokens; parts are OR'd together
        by the matcher. Tokens are `("tag", name)`, `("id", value)`,
        `("class", value)`, `("attr", name)`, or `("attrval", name,
        value)`. Malformed input raises `ValueError`.
    """
    parts = []
    for raw_part in selector.split(","):
        part = raw_part.strip()
        if not part:
            value_assert(
                False, f"webfetch: empty selector in {selector!r}"
            )
        parts.append(_parse_selector_part(part, selector))
    return parts


def normalize_selector(selector: str) -> str:
    """Return a canonical form of `selector` such that equivalent
        selectors share a string (e.g. `" p , p"` and `"p,p"` both
        become `"p,p"`). Parses first, so malformed selectors raise
        `ValueError`.
    """
    parts = parse_selector(selector)
    rendered = []
    for part in parts:
        tokens = []
        for token in part:
            kind, value = token[0], token[1]
            if kind == "tag":
                tokens.append(value)
            elif kind == "id":
                tokens.append(f"#{value}")
            elif kind == "class":
                tokens.append(f".{value}")
            elif kind == "attr":
                tokens.append(f"[{value}]")
            else:
                tokens.append(f"[{value}={token[2]}]")
        rendered.append("".join(tokens))
    return ",".join(rendered)


def _parse_selector_part(part: str, selector: str) -> list[tuple]:
    """Parse one compound selector, e.g. `div#main.content[href]`.
        Parts may not contain whitespace (no combinators).
    """
    tokens: list[tuple] = []
    i = 0
    length = len(part)
    if part[0].isalpha():
        start = i
        while i < length and part[i] not in SELECTOR_STOP_CHARS + " ":
            i += 1
        tokens.append(("tag", part[start:i].lower()))
    while i < length:
        char = part[i]
        if char in (".", "#"):
            kind = "id" if char == "#" else "class"
            i += 1
            start = i
            while i < length and part[i] not in SELECTOR_STOP_CHARS + " ":
                i += 1
            value = part[start:i]
            if not value:
                value_assert(
                    False,
                    f"webfetch: empty {kind} in selector {selector!r}"
                )
            tokens.append((kind, value))
        elif char == "[":
            token, i = _parse_attr_token(part, i, selector)
            tokens.append(token)
        elif char == " ":
            value_assert(
                False,
                f"webfetch: selector part {part!r} contains whitespace; "
                "combinators are not supported"
            )
        else:
            value_assert(
                False,
                f"webfetch: unexpected {char!r} in selector {selector!r}"
            )
    return tokens


def _parse_attr_token(
        part: str, start: int, selector: str
    ) -> tuple[tuple, int]:
    """Parse a `[attr]` or `[attr=value]` token beginning at the `[`
        at index `start`. Returns the token and the index just past
        the closing bracket.
    """
    length = len(part)
    i = start + 1
    name_start = i
    while i < length and part[i] not in SELECTOR_ATTR_STOP_CHARS:
        i += 1
    name = part[name_start:i].strip()
    if not name:
        value_assert(
            False,
            f"webfetch: empty attribute name in selector {selector!r}"
        )
    name = name.lower()
    if i >= length or part[i] != "=":
        if i >= length or part[i] != "]":
            value_assert(
                False,
                f"webfetch: unterminated '[' in selector {selector!r}"
            )
        return ("attr", name), i + 1
    i += 1
    if i < length and part[i] in "'\"":
        quote = part[i]
        i += 1
        value_start = i
        while i < length and part[i] != quote:
            i += 1
        if i >= length:
            value_assert(
                False,
                f"webfetch: unterminated quote in selector {selector!r}"
            )
        value = part[value_start:i]
        i += 1
    else:
        value_start = i
        while i < length and part[i] != "]":
            i += 1
        value = part[value_start:i].strip()
    if i >= length or part[i] != "]":
        value_assert(
            False, f"webfetch: missing ']' in selector {selector!r}"
        )
    return ("attrval", name, value), i + 1


def _element_matches(
        part: list[tuple], tag: str,
        attrs: list[tuple[str, str | None]]
    ) -> bool:
    """Report whether `tag` with `attrs` satisfies every token in
        `part`.
    """
    attr_map = {key.lower(): value for key, value in attrs}
    for token in part:
        kind = token[0]
        if kind == "tag":
            if tag != token[1]:
                return False
        elif kind == "id":
            if attr_map.get("id") != token[1]:
                return False
        elif kind == "class":
            classes = (attr_map.get("class") or "").split()
            if token[1] not in classes:
                return False
        elif kind == "attr":
            if token[1] not in attr_map:
                return False
        else:
            if attr_map.get(token[1]) != token[2]:
                return False
    return True


class _SelectorParser(HTMLParser):
    """Emits every element matching `parts`, reconstructed with all
        of their original attributes and full subtrees. Elements
        nested inside a match are not emitted separately. Malformed
        HTML is handled best-effort: `html.parser` never corrects
        nesting, so an end tag closes the innermost occurrence of its
        own name (also closing any tags it left open), end tags for
        names that were never opened are ignored, and a match still
        open at EOF is flushed unclosed rather than dropped.
    """

    def __init__(self, parts: list[list[tuple]]):
        super().__init__(convert_charrefs=True)
        self.parts = parts
        self.elements: list[str] = []
        self._current: list[str] | None = None
        self._open: list[str] = []

    def _attrs_string(
            self, attrs: list[tuple[str, str | None]]
        ) -> str:
        keep: list[str] = []
        for key, value in attrs:
            name = html.escape(key.lower(), quote=True)
            if value is None:
                keep.append(f" {name}")
            else:
                escaped = html.escape(value, quote=True)
                keep.append(f' {name}="{escaped}"')
        return "".join(keep)

    def _matches(self, tag: str, attrs) -> bool:
        return any(
            _element_matches(part, tag, attrs) for part in self.parts
        )

    def handle_starttag(
            self, tag: str, attrs: list[tuple[str, str | None]]
        ) -> None:
        if self._current is not None:
            self._current.append(f"<{tag}{self._attrs_string(attrs)}>")
            if tag not in VOID_TAGS:
                self._open.append(tag)
            return
        if self._matches(tag, attrs):
            tag_str = f"<{tag}{self._attrs_string(attrs)}>"
            if tag in VOID_TAGS:
                self.elements.append(tag_str)
                return
            self._current = [tag_str]
            self._open = [tag]

    def handle_startendtag(
            self, tag: str, attrs: list[tuple[str, str | None]]
        ) -> None:
        tag_str = f"<{tag}{self._attrs_string(attrs)} />"
        if self._current is not None:
            self._current.append(tag_str)
        elif self._matches(tag, attrs):
            self.elements.append(tag_str)

    def handle_endtag(self, tag: str) -> None:
        if self._current is None or tag in VOID_TAGS:
            return
        if tag not in self._open:
            return
        self._current.append(f"</{tag}>")
        while self._open:
            popped = self._open.pop()
            if popped == tag:
                break
        if not self._open:
            self.elements.append("".join(self._current))
            self._current = None

    def handle_data(self, data: str) -> None:
        if self._current is not None:
            self._current.append(html.escape(data, quote=False))

    def handle_comment(self, data: str) -> None:
        if self._current is not None:
            self._current.append(f"<!--{data}-->")

    def get_result(self) -> str:
        if self._current is not None:
            self.elements.append("".join(self._current))
            self._current = None
        return "\n".join(self.elements)


def select_elements(html_text: str, selector: str) -> str:
    """Return the elements of `html_text` matching `selector`,
        reconstructed as HTML in document order, joined by newlines.
        An empty result means no element matched.
    """
    parts = parse_selector(selector)
    parser = _SelectorParser(parts)
    try:
        parser.feed(html_text)
        parser.close()
    except ToolExecutionError:
        raise
    except Exception as e:
        raise ToolExecutionError(f"webfetch: parse error: {e}")
    return parser.get_result()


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
        url: str, timeout: int = DEFAULT_TIMEOUT,
        mode: WebfetchMode = WebfetchMode.MARKDOWN,
        selectors: list[str] | None = None,
        max_bytes: int = MAX_FETCH_BYTES
    ) -> str:
    """Download `url` and return the document in `mode` (Markdown,
        cleaned HTML, or raw HTML), optionally narrowed to the
        elements matching each selector in `selectors`, whose results
        are concatenated in order before formatting. Non-HTML
        responses are returned as decoded text. Redirects are
        followed only among the allowed schemes.
    """
    mode = coerce_mode(mode)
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
        if selectors:
            raise ToolExecutionError(
                f"webfetch: selectors require an HTML response, got "
                f"{content_type}"
            )
        return text

    if selectors:
        results = [
            select_elements(text, selector) for selector in selectors
        ]
        text = "\n".join(result for result in results if result)

    if mode is WebfetchMode.RAW:
        return text

    if mode is WebfetchMode.MARKDOWN and HAS_HTML2TEXT:
        return convert_to_markdown(text)

    parser = _CleanHTMLParser(base_url=final_url)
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
    description="Fetch a URL and return the document at `url`. HTML "
    "responses are formatted according to 'mode': 'markdown' "
    "(default; requires the html2text package and falls back to "
    "'stripped' without it), 'stripped' (cleaned body HTML: head, "
    "scripts, styles, and comments removed; attributes reduced to "
    "id, href, and src, with link URLs resolved to absolute form), "
    "or 'raw' (the document exactly as served). 'selectors' "
    "optionally narrows an HTML document to the elements matching "
    "each selector string, with the results concatenated in order "
    "before formatting; each selector is a tag name, '#id', "
    "'.class', '[attr]', or '[attr=value]', optionally "
    "concatenated (e.g. 'div#main.content'). Selectors require an "
    "HTML response. "
    "Non-HTML bodies are returned as decoded text. Long documents "
    "are paged: 'limit' is the page size in kilobytes, defaulting "
    "to 60, and a 'limit' of -1 returns everything at once; "
    "'offset' is the character position to start reading from, "
    "matching the positions reported by the truncation notice. A "
    "truncated answer ends with a cursor token; pass it back as "
    "'cursor' for the next page, which ignores 'limit' and 'offset'. "
    "'refresh' refetches the document for this URL, mode, and "
    "selectors, discarding any live cursors for it.",
)
async def webfetch(
        url: str, timeout: int = DEFAULT_TIMEOUT,
        mode: WebfetchMode = WebfetchMode.MARKDOWN,
        selectors: list[str] | None = None,
        limit: int = DEFAULT_LIMIT_KB, offset: int = 0,
        cursor: str | None = None, refresh: bool = False
    ) -> str:
    """Return one page of the document at `url`."""
    parsed = urllib.parse.urlparse(url)
    value_assert(
        parsed.scheme in ALLOWED_SCHEMES,
        f"webfetch: unsupported scheme {parsed.scheme!r}"
    )

    mode = coerce_mode(mode)

    type_assert(
        selectors is None or type(selectors) is list,
        f"webfetch: selectors must be a list of strings or None, "
        f"got {selectors!r}"
    )
    if selectors is not None:
        normalized: list[str] = []
        for index, selector in enumerate(selectors):
            type_assert(
                type(selector) is str,
                f"webfetch: selectors[{index}] must be a string, "
                f"got {selector!r}"
            )
            value_assert(
                bool(selector.strip()),
                f"webfetch: selectors[{index}] must be a non-empty "
                "string"
            )
            normalized.append(normalize_selector(selector))
        selectors = list(dict.fromkeys(normalized)) or None

    type_assert(
        type(limit) is int,
        f"webfetch: limit must be an integer, got {limit!r}"
    )
    value_assert(
        limit == UNLIMITED or limit >= 1,
        f"webfetch: limit must be -1 or a positive integer, got {limit!r}"
    )
    if limit > MAX_LIMIT_KB:
        limit = MAX_LIMIT_KB

    type_assert(
        type(offset) is int,
        f"webfetch: offset must be an integer, got {offset!r}"
    )
    value_assert(
        offset >= 0,
        f"webfetch: offset must be a non-negative integer, "
        f"got {offset!r}"
    )

    type_assert(
        cursor is None or type(cursor) is str,
        f"webfetch: cursor must be a string or None, got {cursor!r}"
    )
    value_assert(
        not (cursor is not None and refresh),
        "webfetch: 'cursor' and 'refresh' are mutually exclusive; "
        "omit one of them"
    )

    cache_key = (url, mode.value, tuple(selectors) if selectors else None)

    entry = _FETCH_CACHE.get(cache_key)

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
                url, timeout=timeout, mode=mode, selectors=selectors,
                max_bytes=MAX_FETCH_BYTES
            )
            entry = _DocEntry(text=text)
            _FETCH_CACHE.put(cache_key, entry)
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
