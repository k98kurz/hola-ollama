"""
Tests for CLI argument resolution helpers and `run` exit codes.
"""

from hola.cli import resolve_perms_arg
from hola.permissions import Permission
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest


CLI = [sys.executable, '-m', 'hola.cli']


class TestResolvePermsArg(unittest.TestCase):
    """Test cases for the `--perm` flag resolver."""
    def test_valid_entries(self):
        """Letters, octal digits, and letter order all parse."""
        perms = resolve_perms_arg(['src:rw', 'temp:7', 'x:rwx'])
        assert perms == [
            ('src', Permission(6)),
            ('temp', Permission(7)),
            ('x', Permission(7)),
        ], perms

    def test_colon_in_path(self):
        """The last colon separates path from mode."""
        perms = resolve_perms_arg(['C:dir/file:r'])
        assert perms == [('C:dir/file', Permission(4))], perms

    def test_empty_input(self):
        """None and empty lists resolve to None."""
        assert resolve_perms_arg(None) is None
        assert resolve_perms_arg([]) is None

    def test_malformed_entries(self):
        """Missing colon, empty path, empty mode, and bad modes fail."""
        for entry in ['nocolon', ':rw', 'src:', 'src:9', 'src:rq']:
            assert resolve_perms_arg([entry]) is None, entry


class TestRunExitCodes(unittest.TestCase):
    """`run` reports startup failures through its exit status."""
    def test_rejected_argument_exits_nonzero(self):
        """A flag value rejected during resolution exits 2 and says
            why on stderr.
        """
        result = subprocess.run(
            [*CLI, 'run', 'hi', '--max-context', '0'],
            capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 2, result.stderr
        assert 'Error: --max-context' in result.stderr, result.stderr

    def test_empty_prompt_exits_nonzero(self):
        """A piped empty prompt exits 2 and says why."""
        result = subprocess.run(
            [*CLI, 'run'], input='', capture_output=True, text=True,
            timeout=60,
        )
        assert result.returncode == 2, result.stderr
        assert 'no prompt given' in result.stderr, result.stderr

    def test_config_error_outweighs_list_sessions(self):
        """A failed `--conf` load exits 2 even alongside
            `--list-sessions`.
        """
        result = subprocess.run(
            [*CLI, 'run', '--conf', 'temp/no_such_config.toml',
             '--list-sessions'],
            capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 2, result.stderr
        assert 'Error:' in result.stderr, result.stderr


class TestDefaultConfDiscovery(unittest.TestCase):
    """Without --conf, `conf/default.toml` in the selected config
        directory is loaded automatically.
    """

    def _run(self, root, *args, list_sessions=True):
        home = root / 'home'
        home.mkdir(parents=True, exist_ok=True)
        command = [*CLI, 'run', *args]
        if list_sessions:
            command.append('--list-sessions')
        return subprocess.run(
            command,
            cwd=root, env={**os.environ, 'HOME': str(home)},
            capture_output=True, text=True, timeout=60,
        )

    def _write_default(self, base, text):
        path = Path(base) / 'conf' / 'default.toml'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def test_invalid_portable_default_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_default(root / '.hola', '[bogus]\n')
            result = self._run(root)
            assert result.returncode == 2, result.stdout + result.stderr
            assert 'Error:' in result.stderr, result.stderr

    def test_global_default_only_with_global_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_default(
                root / 'home' / '.config' / 'hola', '[bogus]\n'
            )
            result = self._run(root)
            assert result.returncode == 0, result.stdout + result.stderr
            result = self._run(root, '--global-config')
            assert result.returncode == 2, result.stdout + result.stderr
            assert 'Error:' in result.stderr, result.stderr

    def test_default_tools_are_applied(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_default(
                root / '.hola',
                '[phases.AGENT]\ntools = ["no_such_tool"]\n',
            )
            result = self._run(root, 'hi', list_sessions=False)
            assert result.returncode == 2, result.stdout + result.stderr
            assert 'unknown tool' in result.stderr, result.stderr

    def test_explicit_conf_overrides_invalid_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_default(root / '.hola', '[bogus]\n')
            explicit = root / 'explicit.toml'
            explicit.write_text('[client]\nhost = "http://example:1234"\n')
            result = self._run(root, '--conf', str(explicit))
            assert result.returncode == 0, result.stdout + result.stderr


if __name__ == '__main__':
    unittest.main()
