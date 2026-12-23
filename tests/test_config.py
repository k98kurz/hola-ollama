"""
Tests for TOML configuration loading, precedence, and application.
"""

from __future__ import annotations
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from hola.cui.basic import ainput
from hola.cui.basic.chat import run_chat
from hola.config import (
    apply_to_session, load_config, resolve_api_key, ClientSection,
)
from hola.prompts.generators import GENERATOR_KEYS
from hola.session import Session
from hola.session.compaction import apply_prompt_overrides
from hola.session.storage import initialize
import asyncio
import io
import os
import shutil
import unittest
import uuid


DEAD_URL = "http://127.0.0.1:1"


def write_conf(name: str, text: str) -> str:
    path = Path("temp") / f"test_config_{name}_{uuid.uuid4().hex[:8]}.toml"
    path.write_text(text)
    return str(path)


def cleanup_artifacts() -> None:
    hola_dir = Path.cwd() / ".hola"
    if hola_dir.exists():
        shutil.rmtree(hola_dir)
    for path in Path("temp").glob("test_config_*"):
        path.unlink(missing_ok=True)


@contextmanager
def fake_stdin(data: bytes = b""):
    """Point fd 0 at `data` so `Console`'s tty detection sees a
        non-terminal and `input()` consumes the bytes, hitting EOF.
    """
    read_fd, write_fd = os.pipe()
    os.write(write_fd, data)
    os.close(write_fd)
    saved_fd = os.dup(0)
    os.dup2(read_fd, 0)
    os.close(read_fd)
    try:
        yield
    finally:
        os.dup2(saved_fd, 0)
        os.close(saved_fd)


class TestLoadConfig(unittest.TestCase):
    """Parsing and fail-fast validation of a TOML config file."""

    def tearDown(self):
        cleanup_artifacts()

    def test_parses_valid_config(self):
        path = write_conf("valid", """
            [client]
            host = "http://example:1234"
            ollama = true
            timeout = 42.0

            [models]
            default = "gemma4"
            compaction = "compact-model"

            [context]
            threshold_ratio = 0.5

            [context.phases.AGENT]
            max_tokens = 2048

            [phases.AGENT]
            system = "be brief"
            tools = ["read", "write"]
            max_tool_calls = 5

            [phases.AGENT.harness]
            show_thinking = false
            effort = "high"
            perm_hook = "deny"

            [[permissions]]
            path = "src"
            mode = "rw"

            [[prompts]]
            phase = "COMPACTION"
            addendum = "be terse"
        """)
        cfg = load_config(path, GENERATOR_KEYS)
        assert cfg.client.host == "http://example:1234", cfg.client
        assert cfg.client.ollama is True
        assert cfg.client.timeout == 42.0
        assert cfg.models.default == "gemma4"
        assert cfg.models.compaction == "compact-model"
        assert cfg.context.threshold_ratio == 0.5
        assert cfg.context.phases["AGENT"].max_tokens == 2048
        agent = cfg.phases["AGENT"]
        assert agent.system == "be brief"
        assert agent.tools == ["read", "write"]
        assert agent.max_tool_calls == 5
        assert agent.harness.show_thinking is False
        assert agent.harness.effort == "high"
        assert agent.harness.perm_hook == "deny"
        assert [(p.path, p.mode) for p in cfg.permissions] == [("src", "rw")]
        assert [(p.phase, p.addendum) for p in cfg.prompts] == [
            ("COMPACTION", "be terse")
        ]

    def test_rejects_unknown_top_level(self):
        path = write_conf("unknown_top", "[bogus]\nx = 1\n")
        with self.assertRaises(ValueError):
            load_config(path, GENERATOR_KEYS)

    def test_rejects_unknown_section_key(self):
        path = write_conf("unknown_key", "[client]\nhost = 12\n")
        with self.assertRaises(TypeError):
            load_config(path, GENERATOR_KEYS)

    def test_rejects_unknown_phase(self):
        path = write_conf("bad_phase", "[phases.NOPE]\nsystem = 'x'\n")
        with self.assertRaises(ValueError):
            load_config(path, GENERATOR_KEYS)

    def test_rejects_bad_perm_hook(self):
        path = write_conf(
            "bad_hook", "[phases.AGENT.harness]\nperm_hook = 'nope'\n"
        )
        with self.assertRaises(ValueError):
            load_config(path, GENERATOR_KEYS)

    def test_rejects_unknown_prompt_generator(self):
        path = write_conf(
            "bad_prompt", '[[prompts]]\nphase = "NOPE"\nsubphase = ""\n'
        )
        with self.assertRaises(ValueError):
            load_config(path, GENERATOR_KEYS)

    def test_missing_file_raises(self):
        with self.assertRaises(OSError):
            load_config("temp/does_not_exist_xyz.toml", GENERATOR_KEYS)


class TestResolveApiKey(unittest.TestCase):
    """API key precedence: CLI > TOML > api_key_env."""

    def tearDown(self):
        os.environ.pop("HOLA_TEST_KEY", None)

    def test_cli_wins(self):
        client = ClientSection(api_key="toml", api_key_env="HOLA_TEST_KEY")
        assert resolve_api_key(client, "cli") == "cli"

    def test_toml_wins_over_env(self):
        os.environ["HOLA_TEST_KEY"] = "envval"
        client = ClientSection(api_key="toml", api_key_env="HOLA_TEST_KEY")
        assert resolve_api_key(client, None) == "toml"

    def test_env_used(self):
        os.environ["HOLA_TEST_KEY"] = "envval"
        client = ClientSection(api_key_env="HOLA_TEST_KEY")
        assert resolve_api_key(client, None) == "envval"

    def test_missing_env_raises(self):
        client = ClientSection(api_key_env="HOLA_TEST_KEY")
        with self.assertRaises(ValueError):
            resolve_api_key(client, None)

    def test_none(self):
        assert resolve_api_key(ClientSection(), None) is None


class TestApplyToSession(unittest.TestCase):
    """apply_to_session merges TOML values, preserving siblings."""

    def setUp(self):
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)
        initialize(True)

    def tearDown(self):
        cleanup_artifacts()

    def _session(self, name: str) -> Session:
        session = Session(name, portable=True)
        session.config = {"models": {"OTHER": "keep"}, "harness": {
            "AGENT": {"verbose": True},
        }}
        return session

    def test_merge_preserves_siblings(self):
        session = self._session("cfg_merge")
        path = write_conf("merge", """
            [models]
            default = "gemma4"

            [phases.AGENT.harness]
            effort = "high"
        """)
        cfg = load_config(path, GENERATOR_KEYS)
        apply_to_session(session, cfg)
        models = session.config["models"]
        assert models["DEFAULT"] == "gemma4", models
        assert models["OTHER"] == "keep", models
        harness = session.config["harness"]["AGENT"]
        assert harness["effort"] == "high", harness
        assert harness["verbose"] is True, harness

    def test_prompt_overrides_stored(self):
        session = self._session("cfg_prompts")
        path = write_conf("prompts", """
            [[prompts]]
            phase = "COMPACTION"
            addendum = "be terse"
        """)
        cfg = load_config(path, GENERATOR_KEYS)
        apply_to_session(session, cfg)
        overrides = session.config["prompt_overrides"]
        assert overrides["COMPACTION"][""]["addendum"] == "be terse", overrides

    def test_context_flat_keys(self):
        session = self._session("cfg_ctx")
        path = write_conf("ctx", """
            [context]
            threshold_ratio = 0.9
            retries = 5

            [context.phases.AGENT]
            max_tokens = 1024
        """)
        cfg = load_config(path, GENERATOR_KEYS)
        apply_to_session(session, cfg)
        assert session.config["context_threshold_ratio"] == 0.9
        assert session.config["compaction_retries"] == 5
        assert session.config["max_context"]["AGENT"] == 1024


class TestPromptOverrideMerge(unittest.TestCase):
    """apply_prompt_overrides uses setdefault: explicit kwargs win."""

    def setUp(self):
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)
        initialize(True)

    def tearDown(self):
        cleanup_artifacts()

    def test_setdefault_semantics(self):
        session = Session("cfg_override", portable=True)
        session.config = {"prompt_overrides": {"COMPACTION": {"": {
            "template": "T", "addendum": "A",
        }}}}
        kwargs = {}
        apply_prompt_overrides(session, kwargs)
        assert kwargs["compaction_prompt_template"] == "T", kwargs
        assert kwargs["compaction_prompt_addendum"] == "A", kwargs
        kwargs["compaction_prompt_template"] = "explicit"
        apply_prompt_overrides(session, kwargs)
        assert kwargs["compaction_prompt_template"] == "explicit", kwargs


class TestRunChatConfig(unittest.IsolatedAsyncioTestCase):
    """End-to-end: run_chat applies a TOML config to the session."""

    def setUp(self):
        hola_dir = Path.cwd() / ".hola"
        if hola_dir.exists():
            shutil.rmtree(hola_dir)
        initialize(True)
        self._real_stdout = ainput.stdout
        self.out = io.StringIO()
        ainput.stdout = self.out

    async def asyncTearDown(self):
        ainput.stdout = self._real_stdout
        cleanup_artifacts()

    def _conf(self, name: str, text: str):
        return load_config(write_conf(name, text), GENERATOR_KEYS)

    async def test_config_writes_session(self):
        cfg = self._conf("run", """
            [models]
            default = "toml-model"

            [phases.AGENT]
            system = "toml system"

            [phases.AGENT.harness]
            effort = "low"
        """)
        Session("cfg_run", portable=True)
        with fake_stdin(), redirect_stdout(self.out):
            await asyncio.wait_for(
                run_chat(DEAD_URL, None, config=cfg, session_id="cfg_run"),
                10,
            )
        config = Session("cfg_run", portable=True).config
        assert config["models"]["DEFAULT"] == "toml-model", config
        assert config["phase_instructions"]["AGENT"] == "toml system", config
        assert config["harness"]["AGENT"]["effort"] == "low", config

    async def test_cli_overrides_config(self):
        cfg = self._conf("override", '[models]\ndefault = "toml-model"\n')
        Session("cfg_override2", portable=True)
        with fake_stdin(), redirect_stdout(self.out):
            await asyncio.wait_for(
                run_chat(
                    DEAD_URL, "cli-model", config=cfg,
                    session_id="cfg_override2",
                ),
                10,
            )
        config = Session("cfg_override2", portable=True).config
        assert config["models"]["DEFAULT"] == "cli-model", config

    async def test_cli_compaction_flags_override_toml(self):
        cfg = self._conf("compackv", """
            [context]
            compaction_ratio = 0.9

            [context.phases.AGENT]
            target_tokens = 999
        """)
        Session("cfg_compackv", portable=True)
        with fake_stdin(), redirect_stdout(self.out):
            await asyncio.wait_for(
                run_chat(
                    DEAD_URL, None, config=cfg,
                    session_id="cfg_compackv",
                    compaction_ratio=0.25, compaction_target=32768,
                ),
                10,
            )
        config = Session("cfg_compackv", portable=True).config
        assert config["context_compaction_ratio"] == 0.25, config
        assert config["context_compaction_target"]["AGENT"] == 32768, config


if __name__ == "__main__":
    unittest.main()
