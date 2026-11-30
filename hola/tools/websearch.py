"""
Web search tool using ddgs, a web search engine metasearch library.
"""

from __future__ import annotations
from ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
from hola.errors import ToolExecutionError
from hola.tools.core import tool
import asyncio


MAX_RESULTS = 25
BACKEND = "auto"


@tool(
    name="websearch",
    description="Search the web. Results are aggregated from multiple "
    "search engines and returned as a list of entries, each with title, "
    "url, and abstract. Defaults to 10 results; pass count "
    f"(max {MAX_RESULTS}) to fetch a different amount.",
)
async def websearch(query: str, count: int = 10) -> list[dict]:
    """Search the web and return structured results."""
    if  (   not isinstance(count, int)
            or isinstance(count, bool)
            or count < 1 or count > MAX_RESULTS
        ):
        raise ToolExecutionError(
            f"count must be an integer between 1 and {MAX_RESULTS}"
        )

    if not isinstance(query, str) or not query.strip():
        raise ToolExecutionError("query must be a non-empty string")

    try:
        results = await asyncio.to_thread(
            DDGS().text, query, max_results=count, backend=BACKEND
        )
    except RatelimitException as e:
        raise ToolExecutionError(
            "websearch: rate limited by search engines; retry shortly"
        ) from e
    except TimeoutException as e:
        raise ToolExecutionError("websearch: search engines timed out") from e
    except DDGSException as e:
        raise ToolExecutionError(f"websearch failed: {e}") from e

    return [
        {
            "title": item.get("title", ""),
            "url": item.get("href", ""),
            "abstract": item.get("body", ""),
        }
        for item in results[:count]
    ]
