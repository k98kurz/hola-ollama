"""
Tests for CLI argument resolution helpers.
"""

from hola.cli import resolve_perms_arg
from hola.permissions import Permission
import unittest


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


if __name__ == '__main__':
    unittest.main()
