"""
Tests for hola/logger.py log level management, name resolution, and
file logging behavior.
"""

from collections.abc import AsyncGenerator
from logging import CRITICAL, DEBUG, ERROR, WARNING
from pathlib import Path
from hola import logger
from hola.logger import (
    get_log_level, get_logger, log_method_calls, set_log_level
)
import asyncio
import os
import shutil
import tempfile
import unittest


_PROJECT_TEMP = Path(__file__).resolve().parent.parent / "temp"


@log_method_calls
class _Sample:
    def greet(self) -> str:
        return "hi"

    def boom(self) -> None:
        raise RuntimeError("boom")


@log_method_calls
class _SampleExtras:
    @staticmethod
    def double(x: int) -> int:
        return x * 2

    @classmethod
    def build(cls) -> "_SampleExtras":
        return cls()

    async def stream(self) -> AsyncGenerator[int, None]:
        yield 1
        yield 2

    async def stream_boom(self) -> AsyncGenerator[int, None]:
        yield 1
        raise RuntimeError("boom")

    async def fetch(self) -> int:
        return 42

    async def fetch_boom(self) -> None:
        raise RuntimeError("boom")


@log_method_calls
@log_method_calls
class _SampleTwice:
    def ping(self) -> str:
        return "pong"


class TestLogLevel(unittest.TestCase):
    """Bundle log level and log file behavior tests."""
    def setUp(self):
        self._orig_cwd = Path.cwd()
        os.makedirs(_PROJECT_TEMP, exist_ok=True)
        self._tmp = Path(tempfile.mkdtemp(dir=_PROJECT_TEMP))
        os.chdir(self._tmp)
        self.reset_logger_state()

    def tearDown(self):
        self.reset_logger_state()
        os.chdir(self._orig_cwd)
        shutil.rmtree(self._tmp, ignore_errors=True)

    def reset_logger_state(self):
        """Detach and close handlers so the next `get_logger` call
            builds a fresh logger, then restore module-level state.
        """
        for lg in logger._LOGGERS.values():
            for handler in lg.handlers[:]:
                lg.removeHandler(handler)
                handler.close()
        logger._LOGGERS.clear()
        logger._ACTIVE_PORTABLE = None
        logger._LOG_LEVEL = ERROR

    def test_default_level_is_error(self):
        assert get_log_level() == ERROR
        assert get_logger(portable=True).level == ERROR

    def test_set_log_level_by_name_and_number(self):
        first = get_logger(portable=True)
        set_log_level("debug")
        assert get_log_level() == DEBUG
        assert first.level == DEBUG
        set_log_level("DeBuG")
        assert first.level == DEBUG
        set_log_level(WARNING)
        assert get_log_level() == WARNING
        assert first.level == WARNING

    def test_set_log_level_rejects_unknown_name(self):
        with self.assertRaises(ValueError):
            set_log_level("verbose")

    def test_new_loggers_start_at_current_level(self):
        get_logger(portable=True)
        set_log_level(CRITICAL)
        cached = logger._LOGGERS.pop(True)
        for handler in cached.handlers[:]:
            cached.removeHandler(handler)
            handler.close()
        assert get_logger(portable=True).level == CRITICAL

    def test_file_gating_by_level(self):
        log_file = Path.cwd() / ".hola" / "hola.log"
        log = get_logger(portable=True)
        log.debug("hidden debug line")
        log.error("visible error line")
        contents = log_file.read_text()
        assert "hidden debug line" not in contents
        assert "visible error line" in contents
        set_log_level(DEBUG)
        log.debug("shown debug line")
        assert "shown debug line" in log_file.read_text()

    def test_log_method_calls_respects_level(self):
        log_file = Path.cwd() / ".hola" / "hola.log"
        _Sample().greet()
        assert "_Sample.greet entered" not in log_file.read_text()
        set_log_level(DEBUG)
        _Sample().greet()
        contents = log_file.read_text()
        assert "_Sample.greet entered" in contents
        assert "_Sample.greet returned" in contents
        with self.assertRaises(RuntimeError):
            _Sample().boom()
        contents = log_file.read_text()
        assert "_Sample.boom raised" in contents
        assert "RuntimeError: boom" in contents

    def test_static_and_classmethods_wrapped_correctly(self):
        log_file = Path.cwd() / ".hola" / "hola.log"
        set_log_level(DEBUG)
        assert _SampleExtras.double(3) == 6
        assert _SampleExtras().double(3) == 6
        assert isinstance(_SampleExtras.build(), _SampleExtras)
        contents = log_file.read_text()
        assert "_SampleExtras.double entered" in contents
        assert "_SampleExtras.double returned" in contents
        assert "_SampleExtras.build entered" in contents
        assert "_SampleExtras.build returned" in contents

    def test_async_generator_logging(self):
        log_file = Path.cwd() / ".hola" / "hola.log"
        set_log_level(DEBUG)

        async def consume():
            return [item async for item in _SampleExtras().stream()]

        assert asyncio.run(consume()) == [1, 2]
        contents = log_file.read_text()
        assert "_SampleExtras.stream entered" in contents
        assert "_SampleExtras.stream returned" in contents

        async def consume_boom():
            async for _ in _SampleExtras().stream_boom():
                pass

        with self.assertRaises(RuntimeError):
            asyncio.run(consume_boom())
        contents = log_file.read_text()
        assert "_SampleExtras.stream_boom raised" in contents
        assert "RuntimeError: boom" in contents

    def test_double_application_wraps_once(self):
        log_file = Path.cwd() / ".hola" / "hola.log"
        set_log_level(DEBUG)
        assert _SampleTwice().ping() == "pong"
        contents = log_file.read_text()
        assert contents.count("_SampleTwice.ping entered") == 1
        assert contents.count("_SampleTwice.ping returned") == 1

    def test_coroutine_logging(self):
        log_file = Path.cwd() / ".hola" / "hola.log"
        set_log_level(DEBUG)

        async def consume():
            return await _SampleExtras().fetch()

        assert asyncio.run(consume()) == 42
        contents = log_file.read_text()
        assert "_SampleExtras.fetch entered" in contents
        assert "_SampleExtras.fetch returned" in contents

        async def consume_boom():
            await _SampleExtras().fetch_boom()

        with self.assertRaises(RuntimeError):
            asyncio.run(consume_boom())
        contents = log_file.read_text()
        assert "_SampleExtras.fetch_boom raised" in contents
        assert "RuntimeError: boom" in contents

    def test_async_generator_early_close(self):
        log_file = Path.cwd() / ".hola" / "hola.log"
        set_log_level(DEBUG)

        async def consume_partial():
            items = []
            agen = _SampleExtras().stream()
            async for item in agen:
                items.append(item)
                break
            await agen.aclose()
            return items

        assert asyncio.run(consume_partial()) == [1]
        contents = log_file.read_text()
        assert "_SampleExtras.stream entered" in contents
        assert "_SampleExtras.stream returned" not in contents
        assert "_SampleExtras.stream raised" not in contents

    def test_traceback_gated_by_level(self):
        log_file = Path.cwd() / ".hola" / "hola.log"
        with self.assertRaises(RuntimeError):
            _Sample().boom()
        contents = log_file.read_text()
        assert "_Sample.boom raised" in contents
        assert "RuntimeError: boom" not in contents
        set_log_level(DEBUG)
        with self.assertRaises(RuntimeError):
            _Sample().boom()
        contents = log_file.read_text()
        assert "RuntimeError: boom" in contents


if __name__ == "__main__":
    unittest.main()
