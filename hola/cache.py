"""
Simple LRU cache implementations, sync and async.
"""

from collections import OrderedDict
from collections.abc import Hashable
from typing import Any
import asyncio


class LRUCache:
    """Bounded least-recently-used cache keyed by any hashable value.
        `name` identifies the instance for debugging and reprs. This
        cache performs no locking; it assumes use from a single thread.
    """

    def __init__(self, name: Hashable, maxsize: int) -> None:
        self.name = name
        self.maxsize = maxsize
        self.od: OrderedDict[Hashable, Any] = OrderedDict()

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(name={self.name!r}, "
            f"size={len(self.od)}, maxsize={self.maxsize})"
        )

    def keys(self) -> list[Hashable]:
        """Return the keys, most-recently-used first."""
        return list(self.od.keys())[::-1]

    def get(self, key: Hashable) -> Any:
        """Return the value for `key`, marking it most-recently-used."""
        if key not in self.od:
            return None
        self.od.move_to_end(key, last=True)
        return self.od[key]

    def peek(self, key: Hashable) -> Any:
        """Return the value for `key` without altering access order."""
        return self.od.get(key)

    def put(self, key: Hashable, value: Any) -> None:
        """Store `value` for `key`, evicting least-used entries."""
        if key in self.od:
            self.od.move_to_end(key, last=True)
        self.od[key] = value
        while len(self.od) > self.maxsize:
            self.od.popitem(last=False)

    def pop(self, key: Hashable, default: Any = None) -> Any:
        """Remove and return `key`, or `default` if it is absent."""
        return self.od.pop(key, default)

    def clear(self) -> None:
        """Remove every entry from the cache."""
        self.od.clear()


class AsyncLRUCache:
    """Coroutine-safe async LRU cache for tasks sharing one event loop."""

    def __init__(self, maxsize: int | None = None) -> None:
        self.maxsize = maxsize
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> Any:
        """Get value by key, updating access order. Returns None
            if not found.
        """
        async with self._lock:
            if key not in self._cache:
                return None
            value = self._cache.pop(key)
            self._cache[key] = value
            return value

    async def set(self, key: str, value: Any) -> None:
        """Set value for key, evicting LRU if over capacity."""
        async with self._lock:
            if key in self._cache:
                self._cache.pop(key)
            self._cache[key] = value
            if self.maxsize is not None and len(self._cache) > self.maxsize:
                self._cache.popitem(last=False)

    async def clear(self) -> None:
        """Clear all cache entries."""
        async with self._lock:
            self._cache.clear()
