"""
Count test cases in the unittest test suite without running them.
"""

from pathlib import Path
import argparse
import ast
import sys


def count_source(source: str) -> int:
    """Count `test_*` methods defined directly in classes in `source`."""
    tree = ast.parse(source)
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if  (   isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and item.name.startswith("test_")
                    ):
                    count += 1
    return count


def count_file(path: Path) -> int:
    """Count test cases in a single test file."""
    return count_source(path.read_text(encoding="utf-8"))


def collect_files(path: str) -> list[Path]:
    """Return test files for a file or directory path."""
    p = Path(path)
    if not p.exists():
        print(f"Error: Path not found: {path}", file=sys.stderr)
        sys.exit(1)
    if p.is_file():
        return [p]
    return sorted(p.glob("test_*.py"))


def main() -> None:
    """Parse arguments and print test counts."""
    parser = argparse.ArgumentParser(
        description="Count test cases without running them"
    )
    parser.add_argument(
        "path",
        nargs="?",
        default="tests",
        help="Test file or directory to count (default: tests)"
    )
    args = parser.parse_args()

    files = collect_files(args.path)
    skipped = 0
    counts: dict[Path, int] = {}
    for f in files:
        try:
            counts[f] = count_file(f)
        except (OSError, UnicodeDecodeError, SyntaxError) as e:
            print(f"Warning: could not count {f} ({e}); skipping",
                  file=sys.stderr)
            skipped += 1

    if len(files) == 1:
        if counts:
            print(next(iter(counts.values())))
    else:
        for f, count in counts.items():
            print(f"{f}: {count}")
        print(f"Total: {sum(counts.values())}")

    if skipped:
        print(f"Error: {skipped} file(s) could not be counted",
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
