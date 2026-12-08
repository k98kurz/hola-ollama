"""
Hola logging setup. Configures the application logger on first use and
provides class-level logging for method entry, exit, and exceptions.
"""

from functools import wraps
from inspect import isasyncgenfunction, iscoroutinefunction
from logging import (
    CRITICAL, DEBUG, ERROR, INFO, WARNING, Formatter, Logger, getLogger
)
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable
from crossconfig import get_config
from hola.errors import type_assert, value_assert
import os


_LEVEL_NAMES: dict[str, int] = {
    "debug": DEBUG, "info": INFO, "warning": WARNING,
    "error": ERROR, "critical": CRITICAL,
}

_WRAPPED_ATTR: str = "_hola_wrapped"

_LOGGERS: dict[bool, Logger] = {}
_ACTIVE_PORTABLE: bool | None = None
_LOG_LEVEL: int = ERROR


def _make_log_path(portable: bool) -> Path:
    """Return the `hola.log` path for the given portable mode, creating
        the parent directory if needed.
    """
    app_name = ".hola" if portable else "hola"
    config = get_config(app_name, portable=portable)
    path = config.path("hola.log")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_logger(portable: bool | None = None) -> Logger:
    """Return the logger for `portable` mode, creating it on first use.
        Passing `None` (the default) returns the active logger: the one
        set by the most recent explicit `portable` argument, or portable
        mode if none has been set yet. New loggers get a
        `RotatingFileHandler` and start at the current log level, see
        `set_log_level`.
    """
    global _ACTIVE_PORTABLE
    if portable is None:
        portable = _ACTIVE_PORTABLE if _ACTIVE_PORTABLE is not None else True
    _ACTIVE_PORTABLE = portable

    if portable in _LOGGERS:
        return _LOGGERS[portable]

    logger = getLogger(f"Hola-{os.getpid()}-{portable}")
    logger.propagate = False
    log_path = _make_log_path(portable)
    handler = RotatingFileHandler(
        log_path, maxBytes=10*1024*1024, backupCount=5, encoding="utf-8"
    )
    handler.setFormatter(
        Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    handler.setLevel(DEBUG)
    logger.addHandler(handler)
    logger.setLevel(_LOG_LEVEL)
    _LOGGERS[portable] = logger
    return logger


def set_log_level(level: int | str) -> None:
    """Set the log level, given either as a number or as one of the
        names in `_LEVEL_NAMES` (case-insensitive). Every configured
        logger is updated immediately; loggers created later start at
        this level. Raises `ValueError` on an unknown name.
    """
    global _LOG_LEVEL
    type_assert(type(level) in (int, str), 'level must be int|str')
    if isinstance(level, str):
        value_assert(
            level.lower() in _LEVEL_NAMES, f'{level} is not a valid level'
        )
        level = _LEVEL_NAMES[level.lower()]
    value_assert(
        level in (DEBUG, INFO, WARNING, ERROR, CRITICAL),
        f'invalid level {level}'
    )
    _LOG_LEVEL = level
    for logger in _LOGGERS.values():
        logger.setLevel(level)


def get_log_level() -> int:
    """Return the current log level."""
    return _LOG_LEVEL


def _wrap(func: Callable, label: str) -> Callable:
    """Wrap `func` to log entry, exit, and exceptions under `label`.
        Uses an async wrapper for coroutine functions and an async
        generator wrapper for async generator functions; for the
        latter, entry is logged when iteration starts and exit is
        logged when the generator is exhausted, while early close
        (`GeneratorExit`) passes through unlogged. Entry and exit
        messages are logged at DEBUG, so they are dropped unless the
        level is DEBUG; exceptions are logged at ERROR, with the
        full traceback as a separate DEBUG-level message via
        `exc_info`, so formatting is deferred and costs nothing
        unless DEBUG is enabled. The wrapper is stamped with
        `_WRAPPED_ATTR` so `log_method_calls` can skip it on
        re-decoration.
    """
    if isasyncgenfunction(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            logger = get_logger()
            logger.debug("%s entered", label)
            try:
                async for item in func(*args, **kwargs):
                    yield item
                logger.debug("%s returned", label)
            except Exception:
                logger.error("%s raised", label)
                logger.debug("%s traceback", label, exc_info=True)
                raise

    elif iscoroutinefunction(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            logger = get_logger()
            logger.debug("%s entered", label)
            try:
                result = await func(*args, **kwargs)
                logger.debug("%s returned", label)
                return result
            except Exception:
                logger.error("%s raised", label)
                logger.debug("%s traceback", label, exc_info=True)
                raise

    else:
        @wraps(func)
        def wrapper(*args, **kwargs):
            logger = get_logger()
            logger.debug("%s entered", label)
            try:
                result = func(*args, **kwargs)
                logger.debug("%s returned", label)
                return result
            except Exception:
                logger.error("%s raised", label)
                logger.debug("%s traceback", label, exc_info=True)
                raise

    setattr(wrapper, _WRAPPED_ATTR, True)
    return wrapper


def log_method_calls(cls: type) -> type:
    """Log every non-dunder method on `cls` at entry, exit, and on
        exception. Works directly as a class decorator; the class is
        returned for use with a `class` statement. `staticmethod` and
        `classmethod` entries are unwrapped, wrapped, and restored as
        descriptors so binding still works; entries already stamped
        with `_WRAPPED_ATTR` are skipped, making application
        idempotent.
    """
    prefix = cls.__name__
    for name in list(cls.__dict__):
        if name.startswith("__") and name.endswith("__"):
            continue
        method = cls.__dict__[name]
        if isinstance(method, (staticmethod, classmethod)):
            func = method.__func__
        elif callable(method):
            func = method
        else:
            continue
        if getattr(func, _WRAPPED_ATTR, False):
            continue
        wrapped = _wrap(func, f"{prefix}.{name}")
        if isinstance(method, (staticmethod, classmethod)):
            wrapped = type(method)(wrapped)
        setattr(cls, name, wrapped)
    return cls
