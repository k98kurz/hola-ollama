from __future__ import annotations

from collections import deque
from typing import Generic, TypeVar
import asyncio

T = TypeVar("T")


class WorkQueue(Generic[T]):
    """asyncio.Queue-compatible work queue whose unfinished-task
        count stays correct across front inserts and direct removals.
    """

    def __init__(self) -> None:
        self._items: deque[T] = deque()
        self._unfinished = 0
        self._not_empty = asyncio.Event()
        self._finished = asyncio.Event()
        self._finished.set()

    def put_nowait(self, item: T) -> None:
        self._items.append(item)
        self._unfinished += 1
        self._finished.clear()
        self._not_empty.set()

    async def put(self, item: T) -> None:
        self.put_nowait(item)

    def put_front(self, item: T) -> None:
        self._items.appendleft(item)
        self._unfinished += 1
        self._finished.clear()
        self._not_empty.set()

    def remove_last(self) -> T:
        item = self._items.pop()
        self.settled_removal()
        return item

    def remove_at(self, index: int) -> T:
        item = self._items[index]
        del self._items[index]
        self.settled_removal()
        return item

    def settled_removal(self) -> None:
        self._unfinished -= 1
        if not self._items:
            self._not_empty.clear()
        if self._unfinished <= 0:
            self._finished.set()

    async def get(self) -> T:
        while not self._items:
            self._not_empty.clear()
            await self._not_empty.wait()
        return self._items.popleft()

    def task_done(self) -> None:
        self._unfinished -= 1
        if self._unfinished == 0:
            self._finished.set()
        elif self._unfinished < 0:
            raise ValueError("task_done() called too many times")

    async def join(self) -> None:
        await self._finished.wait()

    def empty(self) -> bool:
        return not self._items

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(list(self._items))