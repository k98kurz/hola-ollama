"""Presentation policy for the basic CUI: the display flags that
decide what the port renders. Owned by the harness, injected into
the port; the agent runner never sees these. Values persist in the
session's `harness` config under the active phase.
"""

from hola.errors import type_assert
from hola.types import SessionProtocol


class DisplayPolicy:
    """Holds the `show_thinking`, `show_stats`, and `verbose` flags,
        reading and writing them in the `harness` config for `phase`.
    """
    def __init__(
            self, session: SessionProtocol, phase: str
        ) -> None:
        self.session = session
        self.phase = phase

    def _config(self) -> dict[str, object]:
        """The `harness` config entry for `phase`."""
        harness = self.session.config.get('harness', {})
        entry = harness.get(self.phase, {}) if isinstance(harness, dict) else {}
        return entry if isinstance(entry, dict) else {}

    def _set(self, key: str, value: bool) -> None:
        """Write `key`/`value` into the `harness` config for `phase`
            and persist it.
        """
        config = self.session.config
        raw = config.get('harness', {})
        harness = dict(raw) if isinstance(raw, dict) else {}
        raw_entry = harness.get(self.phase, {})
        entry = dict(raw_entry) if isinstance(raw_entry, dict) else {}
        entry[key] = value
        harness[self.phase] = entry
        config['harness'] = harness
        self.session.config = config

    def _bool(self, key: str, default: bool) -> bool:
        """Read a boolean flag for `phase`, falling back to `default`
            when unset.
        """
        value = self._config().get(key, default)
        type_assert(isinstance(value, bool), f"harness.{key} must be bool")
        return value

    @property
    def show_thinking(self) -> bool:
        """Whether thinking is shown; defaults to True."""
        return self._bool('show_thinking', True)

    @show_thinking.setter
    def show_thinking(self, value: bool) -> None:
        type_assert(isinstance(value, bool), "show_thinking must be bool")
        self._set('show_thinking', value)

    @property
    def show_stats(self) -> bool:
        """Whether stats are shown; defaults to True."""
        return self._bool('show_stats', True)

    @show_stats.setter
    def show_stats(self, value: bool) -> None:
        type_assert(isinstance(value, bool), "show_stats must be bool")
        self._set('show_stats', value)

    @property
    def verbose(self) -> bool:
        """Whether verbose output is shown; defaults to False."""
        return self._bool('verbose', False)

    @verbose.setter
    def verbose(self, value: bool) -> None:
        type_assert(isinstance(value, bool), "verbose must be bool")
        self._set('verbose', value)
