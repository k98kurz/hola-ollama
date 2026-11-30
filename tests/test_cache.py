"""
Tests for reusable LRU cache implementations.
"""

from hola.cache import AsyncLRUCache, LRUCache
import unittest


class TestLRUCache(unittest.TestCase):
    def test_eviction_and_promotion(self):
        cache = LRUCache("test.eviction", maxsize=2)
        cache.put("a", 1)
        cache.put("b", 2)
        assert cache.get("a") == 1
        cache.put("c", 3)
        assert cache.get("b") is None
        assert cache.get("a") == 1
        assert cache.get("c") == 3
        assert cache.keys() == ["c", "a"]

    def test_peek_does_not_promote(self):
        cache = LRUCache("test.peek", maxsize=4)
        cache.put("a", 1)
        cache.put("b", 2)
        assert cache.peek("a") == 1
        assert cache.keys() == ["b", "a"]

    def test_pop_clear_repr(self):
        cache = LRUCache("test.ops", maxsize=4)
        cache.put("a", 1)
        assert cache.pop("a") == 1
        assert cache.pop("missing") is None
        assert cache.keys() == []
        cache.put("a", 1)
        cache.clear()
        assert cache.keys() == []
        assert "test.ops" in repr(cache)


class TestAsyncLRUCache(unittest.IsolatedAsyncioTestCase):
    async def test_eviction_and_promotion(self):
        cache = AsyncLRUCache(maxsize=2)
        await cache.set("a", 1)
        await cache.set("b", 2)
        assert await cache.get("a") == 1

        await cache.set("c", 3)

        assert await cache.get("b") is None
        assert await cache.get("a") == 1
        assert await cache.get("c") == 3

    async def test_set_replaces_and_promotes_existing_key(self):
        cache = AsyncLRUCache(maxsize=2)
        await cache.set("a", 1)
        await cache.set("b", 2)
        await cache.set("a", 3)

        await cache.set("c", 4)

        assert await cache.get("b") is None
        assert await cache.get("a") == 3
        assert await cache.get("c") == 4

    async def test_unbounded_cache_keeps_all_values(self):
        cache = AsyncLRUCache()
        for key in "abcde":
            await cache.set(key, key)

        for key in "abcde":
            assert await cache.get(key) == key

    async def test_clear_removes_all_values(self):
        cache = AsyncLRUCache(maxsize=2)
        await cache.set("a", 1)
        await cache.set("b", 2)

        await cache.clear()

        assert await cache.get("a") is None
        assert await cache.get("b") is None


if __name__ == "__main__":
    unittest.main()
