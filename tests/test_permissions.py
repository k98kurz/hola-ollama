"""
Tests for Permission system (Permission class and Session
permission methods).
"""

from pathlib import Path
from hola.session import Session, get_session
from hola.session.storage import initialize
from hola.permissions import Permission
import asyncio
import os
import shutil
import sys
import tempfile
import unittest


def get_perm(session, path, requested=7):
    """Run the async `get_file_permission` synchronously."""
    return asyncio.run(session.get_file_permission(path, requested))


class TestSessionPermissionSetup(unittest.TestCase):
    """Test cases for session permission setup."""
    def setUp(self):
        """Set up test fixtures."""
        initialize(True)
        self.session = Session("perm_test", portable=True)
        self.test_dir = Path.cwd() / ".hola"

    def tearDown(self):
        """Clean up after tests."""
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)


class TestPermissionCore(unittest.TestCase):
    """Test cases for Permission class core functionality."""
    def test_permission_creation_and_properties(self):
        """Test permission creation, properties, and from_bits."""
        perm_default = Permission()
        assert perm_default.value == 0, perm_default.value

        perm_value = Permission(7)
        assert perm_value.value == 7, perm_value.value

        perm_zero = Permission(0)
        assert perm_zero.read is False, perm_zero.read
        assert perm_zero.write is False, perm_zero.write
        assert perm_zero.execute is False, perm_zero.execute

        perm_read = Permission(4)
        assert perm_read.read is True, perm_read.read
        assert perm_read.write is False, perm_read.write
        assert perm_read.execute is False, perm_read.execute

        perm_write = Permission(2)
        assert perm_write.read is False, perm_write.read
        assert perm_write.write is True, perm_write.write
        assert perm_write.execute is False, perm_write.execute

        perm_execute = Permission(1)
        assert perm_execute.read is False, perm_execute.read
        assert perm_execute.write is False, perm_execute.write
        assert perm_execute.execute is True, perm_execute.execute

        perm_all = Permission(7)
        assert perm_all.read is True, perm_all.read
        assert perm_all.write is True, perm_all.write
        assert perm_all.execute is True, perm_all.execute

        perm_default_bits = Permission.from_bits()
        assert perm_default_bits.value == 0, perm_default_bits.value

        perm_read_bits = Permission.from_bits(read=True)
        assert perm_read_bits.value == 4, perm_read_bits.value

        perm_write_bits = Permission.from_bits(write=True)
        assert perm_write_bits.value == 2, perm_write_bits.value

        perm_execute_bits = Permission.from_bits(execute=True)
        assert perm_execute_bits.value == 1, perm_execute_bits.value

        perm_combo = Permission.from_bits(read=True, write=True, execute=True)
        assert perm_combo.value == 7, perm_combo.value

    def test_permission_serialization(self):
        """Test pack/unpack serialization works correctly."""
        for value in range(8):
            perm1 = Permission(value)
            packed = perm1.pack()
            assert isinstance(packed, bytes), type(packed)

            perm2 = Permission.unpack(packed)
            assert perm1.value == perm2.value, perm2.value
            assert perm1.read == perm2.read, perm2.read
            assert perm1.write == perm2.write, perm2.write
            assert perm1.execute == perm2.execute, perm2.execute


class TestGetFilePermission(TestSessionPermissionSetup):
    """Test cases for get_file_permission with various patterns."""
    def test_exact_matches_and_defaults(self):
        """Test exact path matches and default permissions."""
        path = "/tmp/test.txt"
        self.session.set_permission(path, Permission(4))
        perm = get_perm(self.session, path)
        assert perm.value == 4, perm.value

        path2 = "/tmp/test2.txt"
        self.session.set_permission(path2, Permission(7))
        perm2 = get_perm(self.session, path2)
        assert perm2.value == 7, perm2.value

        path3 = "/tmp/test3.txt"
        self.session.set_permission(path3, Permission(2))
        perm3 = get_perm(self.session, path3)
        assert perm3.value == 2, perm3.value

        perm_default = get_perm(self.session, "/unconfigured/path.txt")
        assert perm_default.value == 0, perm_default.value

        temp_dir = Path.cwd() / ".hola" / "sessions" / "perm_test" / "temp"
        temp_file = temp_dir / "test.txt"
        perm_temp = get_perm(self.session, str(temp_file))
        assert perm_temp.value == 7, perm_temp.value

        perm_cwd = get_perm(self.session, os.getcwd())
        assert perm_cwd.value == 4, perm_cwd.value

        perm_external = get_perm(self.session, "/external/path/file.txt")
        assert perm_external.value == 0, perm_external.value

    def test_glob_patterns(self):
        """Test glob pattern matching, specificity, and wildcards."""
        pattern = "/tmp/**/*.txt"
        self.session.set_permission(pattern, Permission(7))

        perm_match = get_perm(self.session, "/tmp/subdir/file.txt")
        assert perm_match.value == 7, perm_match.value

        perm_nomatch = get_perm(self.session, "/tmp/subdir/file.md")
        assert perm_nomatch.value == 0, perm_nomatch.value

        pattern1 = "/tmp/**/*.txt"
        pattern2 = "/tmp/**/*"
        self.session.set_permission(pattern1, Permission(4))
        self.session.set_permission(pattern2, Permission(2))

        perm_specific = get_perm(self.session, "/tmp/file.txt")
        assert perm_specific.value == 4, perm_specific.value

        self.session.set_permission("/var/test.*", Permission(6))
        perm_wildcard = get_perm(self.session, "/var/test.txt")
        assert perm_wildcard.value == 6, perm_wildcard.value

        self.session.set_permission("/var/file?.txt", Permission(5))
        perm_question = get_perm(self.session, "/var/file1.txt")
        assert perm_question.value == 5, perm_question.value

        exact_path = "/var/exact.txt"
        glob_pattern = "/var/**/*.txt"
        self.session.set_permission(glob_pattern, Permission(4))
        self.session.set_permission(exact_path, Permission(7))

        perm_exact = get_perm(self.session, exact_path)
        assert perm_exact.value == 7, perm_exact.value

    def test_permission_inheritance(self):
        """Test permission inheritance from parent directories."""
        parent = "/tmp/test_dir"
        self.session.set_permission(parent, Permission(6))
        perm = get_perm(self.session, "/tmp/test_dir/file.txt")
        assert perm.value == 6, perm.value

        grandparent = "/tmp"
        self.session.set_permission(grandparent, Permission(7))
        self.session.set_permission(parent, Permission(4))

        perm_closest = get_perm(self.session, "/tmp/test_dir/file.txt")
        assert perm_closest.value == 4, perm_closest.value

        self.session.set_permission("/tmp/**", Permission(6))
        perm_glob = get_perm(self.session, "/tmp/subdir/file.txt")
        assert perm_glob.value == 6, perm_glob.value

    def test_resolve_permission_is_static(self):
        """resolve_permission applies defaults and never calls the
            hook.
        """
        called = []

        async def hook(path, requested, current):
            called.append(path)
            return (True, [])

        self.session.set_permission_hook(hook)

        temp_file = (
            Path.cwd() / ".hola" / "sessions" / "perm_test" / "temp" / "a.txt"
        )
        assert self.session.resolve_permission(str(temp_file)).value == 7
        assert self.session.resolve_permission(os.getcwd()).value == 4
        assert self.session.resolve_permission("/elsewhere/x").value == 0

        self.session.set_permission("/elsewhere/x", Permission(5))
        assert self.session.resolve_permission("/elsewhere/x").value == 5
        assert called == [], called

    def test_dotdot_traversal_denied(self):
        """`..` segments cannot inherit permissions from non-ancestors."""
        self.session.set_permission("/tmp/test_dir", Permission(0))
        self.session.set_permission("/tmp/test_dir/subdir", Permission(7))
        traversal = "/tmp/test_dir/subdir/../file.txt"
        assert self.session.resolve_permission(traversal).value == 0
        assert get_perm(self.session, traversal).value == 0

        temp_dir = Path.cwd() / ".hola" / "sessions" / "perm_test" / "temp"
        escaped = str(temp_dir / ".." / ".." / "outside.txt")
        assert self.session.resolve_permission(escaped).value == 4

        self.session.set_permission(os.getcwd(), Permission(0))
        cwd_escape = f"{os.getcwd()}/subdir/../../outside.txt"
        assert self.session.resolve_permission(cwd_escape).value == 0

    def test_paths_normalized_in_set_and_remove_permission(self):
        """set_permission and remove_permission collapse `..` segments."""
        self.session.set_permission("/tmp/a/b/../c", Permission(4))
        assert self.session.resolve_permission("/tmp/a/c").value == 4
        assert self.session.remove_permission("/tmp/a/b/../c") is True
        assert self.session.resolve_permission("/tmp/a/c").value == 0

    @unittest.skipIf(sys.platform == 'win32', 'POSIX-only check')
    def test_symlink_under_granted_dir_denied(self):
        """A symlink inside a granted dir cannot reach outside it."""
        base = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, base)
        self.session.set_permission(str(base), Permission(0))
        sub = base / "sub"
        sub.mkdir()
        self.session.set_permission(str(sub), Permission(7))
        (base / "outside.txt").write_text("x")
        os.symlink(base / "outside.txt", sub / "link")
        assert self.session.resolve_permission(str(sub / "link")).value == 0

        inner = sub / "inner.txt"
        inner.write_text("y")
        os.symlink(inner, sub / "inner_link")
        assert self.session.resolve_permission(
            str(sub / "inner_link")
        ).value == 7

    @unittest.skipIf(sys.platform == 'win32', 'POSIX-only check')
    def test_dotdot_through_symlink(self):
        """`..` after a symlink resolves at the kernel's target."""
        base = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, base)
        self.session.set_permission(str(base), Permission(0))
        sub = base / "sub"
        sub.mkdir()
        self.session.set_permission(str(sub), Permission(7))
        outside = base / "outside"
        outside.mkdir()
        (base / "file.txt").write_text("x")
        os.symlink(outside, sub / "link")
        query = str(sub / "link" / ".." / "file.txt")
        assert self.session.resolve_permission(query).value == 0


class TestPermissionManagement(TestSessionPermissionSetup):
    """Test cases for set/remove permission and persistence."""
    def test_set_and_remove_permissions(self):
        """Test setting, updating, and removing permissions."""
        path = "/tmp/test.txt"
        self.session.set_permission(path, Permission(7))
        perm = get_perm(self.session, path)
        assert perm.value == 7, perm.value

        self.session.set_permission(path, Permission(4))
        perm2 = get_perm(self.session, path)
        assert perm2.value == 4, perm2.value

        assert self.session.remove_permission(path) is True
        perm3 = get_perm(self.session, path)
        assert perm3.value == 0, perm3.value
        assert self.session.remove_permission(path) is False

        pattern = "/tmp/**/*.py"
        self.session.set_permission(pattern, Permission(5))
        perm_glob = get_perm(self.session, "/tmp/test/script.py")
        assert perm_glob.value == 5, perm_glob.value

        assert self.session.remove_permission(pattern) is True
        perm_glob2 = get_perm(self.session, "/tmp/test/script.py")
        assert perm_glob2.value == 0, perm_glob2.value

        paths = ["/tmp/file1.txt", "/tmp/file2.txt", "/tmp/file3.txt"]
        for i, path in enumerate(paths):
            self.session.set_permission(path, Permission(i))

        for i, path in enumerate(paths):
            perm_multi = get_perm(self.session, path)
            assert perm_multi.value == i, perm_multi.value

    def test_permissions_persist_across_sessions(self):
        """Test permissions persist when session is reloaded."""
        path = "/tmp/persist.txt"
        self.session.set_permission(path, Permission(6))

        session2 = get_session("perm_test", portable=True)

        perm = get_perm(session2, path)
        assert perm.value == 6, perm.value

        modules = ["math", "json", "re"]
        self.session.set_allowed_modules(modules)

        session3 = get_session("perm_test", portable=True)

        retrieved = session3.get_allowed_modules()
        assert retrieved == modules, retrieved

        session3.delete()


class TestPermissionFeatures(TestSessionPermissionSetup):
    """Test cases for permission hooks and allowed modules."""
    def test_permission_hook(self):
        """Test permission hook allows/denies access with correct params."""
        hook_called = []

        async def hook_func(path, requested, current):
            hook_called.append(True)
            return (True, [])

        self.session.set_permission_hook(hook_func)
        perm_allow = get_perm(self.session, "/external/file.txt")

        assert len(hook_called) > 0, hook_called
        assert perm_allow.value == 7, perm_allow.value

        async def hook_deny(path, requested, current):
            return (False, ["Hook denied access"])

        self.session.set_permission_hook(hook_deny)
        perm_deny = get_perm(self.session, "/external/file2.txt")

        assert perm_deny.value == 0, perm_deny.value

        captured_params = []

        async def hook_params(path, requested, current):
            captured_params.append((path, requested, current))
            return (False, [])

        self.session.set_permission_hook(hook_params)
        test_path = "/external/test.txt"
        get_perm(self.session, test_path)

        assert len(captured_params) == 1, captured_params
        path, requested, current = captured_params[0]
        assert path == test_path, path
        assert requested == 7, requested
        assert current == 0, current

        hook_not_called = []

        async def hook_check(path, requested, current):
            hook_not_called.append(True)
            return (True, [])

        self.session.set_permission_hook(hook_check)
        self.session.set_permission("/tmp/test.txt", Permission(7))
        perm_skip = get_perm(self.session, "/tmp/test.txt")

        assert len(hook_not_called) == 0, hook_not_called
        assert perm_skip.value == 7, perm_skip.value

        assert self.session.permissions_hook is not None
        self.session.set_permission_hook(None)
        assert self.session.permissions_hook is None

    def test_hook_partial_request(self):
        """Hook receives the actual requested bits; approval only adds
            those bits to the granted permission.
        """
        captured = []

        async def hook(path, requested, current):
            captured.append((path, requested, current))
            return (True, [])

        self.session.set_permission_hook(hook)
        path = "/tmp/partial.txt"
        self.session.set_permission(path, Permission(4))

        perm = get_perm(self.session, path, 2)
        assert captured == [(path, 2, 4)], captured
        assert perm.value == 6, perm.value

        captured.clear()
        perm2 = get_perm(self.session, path, 4)
        assert captured == [], captured
        assert perm2.value == 4, perm2.value

    def test_file_permissions_includes_execute(self):
        """file_permissions exposes the execute bit."""
        self.session.set_permission("/tmp/exec.txt", Permission(5))
        perms = self.session.file_permissions
        entry = perms["/tmp/exec.txt"]
        assert entry["read"] is True, entry
        assert entry["write"] is False, entry
        assert entry["execute"] is True, entry

    def test_allowed_modules(self):
        """Test setting, retrieving, and persisting allowed modules."""
        modules_default = self.session.get_allowed_modules()
        assert isinstance(modules_default, list), type(modules_default)
        assert len(modules_default) == 0, len(modules_default)

        modules = ["math", "json", "re"]
        self.session.set_allowed_modules(modules)
        retrieved = self.session.get_allowed_modules()
        assert retrieved == modules, retrieved

        modules2 = ["sys", "os"]
        self.session.set_allowed_modules(modules2)
        retrieved2 = self.session.get_allowed_modules()
        assert retrieved2 == modules2, retrieved2

        perms = self.session.dbsession.permissions
        assert 'modules' in perms, perms
        assert perms['modules'] == modules2, perms['modules']


if __name__ == "__main__":
    unittest.main()
