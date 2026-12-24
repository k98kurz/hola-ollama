"""
Tests for CLI argument resolution helpers and `run` exit codes.
"""

from hola.cli import resolve_perms_arg
from hola.permissions import Permission
import subprocess
import sys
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


if __name__ == '__main__':
    unittest.main()
