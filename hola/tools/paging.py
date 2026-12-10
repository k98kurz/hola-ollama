"""
Shared pagination and output bounding helpers for tools. Any tool whose
result size depends on data the model did not ask for must route its
output through here, otherwise a single call can flood the context.
"""

from collections.abc import Iterator
from hola.errors import ToolExecutionError

DEFAULT_PAGE = 200
MAX_LINE_CHARS = 2000
MAX_OUTPUT_CHARS = 40000

PAGE_NOTICE_TEMPLATE = (
    "[truncated: showing {unit} {start}-{end}; "
    "pass offset={next_offset} to continue]"
)
TEXT_NOTICE_TEMPLATE = "… [+{dropped} characters truncated]"

_NOTHING_LEFT = object()


def validate_offset_limit(offset: int, limit: int) -> None:
    """Raise `ToolExecutionError` unless `offset` and `limit` can
        describe a valid page. Tools call this before doing any work.
    """
    if offset < 0 or limit <= 0:
        raise ToolExecutionError(
            "offset must be >= 0 and limit must be > 0"
        )


def paginate(
        gen: Iterator[str], offset: int, limit: int, unit: str = "entries",
    ) -> list[str]:
    """Materialize the page starting at `offset` from `gen`, closing
        `gen` as soon as the page is full so an expensive walk is not
        carried past what the caller will see. The page itself holds at
        most `limit` entries; one further entry is pulled to learn
        whether more output remains, and when it does a notice naming
        the next `offset` is appended, so the result may hold
        `limit + 1` lines. The exact total is deliberately not
        reported: knowing it would require walking the whole tree,
        which is the very cost early termination exists to avoid.
    """
    validate_offset_limit(offset, limit)

    page: list[str] = []
    skipped = 0
    truncated = False
    try:
        for entry in gen:
            if skipped < offset:
                skipped += 1
                continue
            page.append(entry)
            if len(page) >= limit:
                truncated = next(gen, _NOTHING_LEFT) is not _NOTHING_LEFT
                break
    finally:
        gen.close()

    if not truncated:
        return page

    stop = offset + len(page)
    page.append(PAGE_NOTICE_TEMPLATE.format(
        unit=unit, start=offset, end=stop - 1, next_offset=stop,
    ))
    return page


def truncate_text(
        text: str, max_chars: int, notice: str | None = None,
    ) -> str:
    """Clip `text` to `max_chars`, appending a notice when anything is
        dropped, so the result may run past `max_chars` by the length
        of that notice. `notice` is a template that may interpolate
        `{dropped}`; text that already fits is returned unchanged.
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + (notice or TEXT_NOTICE_TEMPLATE).format(
        dropped=len(text) - max_chars
    )
