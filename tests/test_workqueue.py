import asyncio
import unittest

from hola.cui.basic.workqueue import WorkQueue


class TestWorkQueue(unittest.IsolatedAsyncioTestCase):
    async def test_fifo_order(self):
        q = WorkQueue()
        q.put_nowait("a")
        q.put_nowait("b")
        assert [await q.get(), await q.get()] == ["a", "b"]

    async def test_put_front_orders_ahead(self):
        q = WorkQueue()
        q.put_nowait("a")
        q.put_nowait("b")
        q.put_front("c")
        assert [await q.get(), await q.get(), await q.get()] == [
            "c", "a", "b",
        ]

    async def test_get_waits_for_put(self):
        q = WorkQueue()

        async def drain():
            return await q.get()

        task = asyncio.create_task(drain())
        await asyncio.sleep(0)
        q.put_nowait("late")
        assert await asyncio.wait_for(task, 5) == "late"

    async def test_remove_last_of_sole_item_unblocks_join(self):
        q = WorkQueue()
        q.put_nowait("a")
        assert q.remove_last() == "a"
        await asyncio.wait_for(q.join(), 5)

    async def test_remove_at_middle_keeps_drain_order(self):
        q = WorkQueue()
        q.put_nowait("a")
        q.put_nowait("b")
        q.put_nowait("c")
        assert q.remove_at(1) == "b"
        assert [await q.get(), await q.get()] == ["a", "c"]
        q.task_done()
        q.task_done()
        await asyncio.wait_for(q.join(), 5)

    async def test_task_done_too_many_raises(self):
        q = WorkQueue()
        q.put_nowait("a")
        await q.get()
        q.task_done()
        with self.assertRaises(ValueError) as e:
            q.task_done()
        assert "too many times" in str(e.exception), str(e.exception)

    async def test_len_empty_and_iter(self):
        q = WorkQueue()
        assert q.empty() and len(q) == 0 and list(q) == []
        q.put_nowait("a")
        q.put_nowait("b")
        assert not q.empty() and len(q) == 2
        q.remove_last()
        snapshot = list(q)
        q.put_nowait("c")
        assert snapshot == ["a"], snapshot
        assert len(q) == 2 and list(q) == ["a", "c"]


if __name__ == "__main__":
    unittest.main()