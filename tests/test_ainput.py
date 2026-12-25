"""
Tests for Console terminal geometry. Each test drives a real Console
over a pty (fd 0 is the slave; keystrokes are written to the master)
and replays every emitted byte through a minimal terminal emulator,
then asserts on the resulting screen. Covers the three redraw bugs
from todo.md: wrapping with the prompt at the screen bottom,
backspacing across a deferred wrap in block mode, and recalling a
multi-line history entry near the bottom. Also covers write_line and
write_stream output while the prompt is active, plus write_stream's
newline policy: committed lines stay adjacent, no phantom blanks.
"""

from __future__ import annotations
from contextlib import suppress
from hola.cui.basic import ainput
from hola.cui.basic.ainput import Console
import asyncio
import fcntl
import os
import pty
import struct
import termios
import unittest

WIDTH = 20
HEIGHT = 6


class TerminalEmulator:
    """Minimal terminal emulator: printables with deferred wrap, CR/LF,
        scroll at the bottom, and the CSI subset Console emits.
    """
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Clear the screen and home the cursor."""
        self.screen = [" " * WIDTH for _ in range(HEIGHT)]
        self.row = 0
        self.col = 0
        self.pending = False # deferred-wrap state

    def scroll(self) -> None:
        self.screen.pop(0)
        self.screen.append(" " * WIDTH)

    def put(self, ch: str) -> None:
        if self.pending:
            self.pending = False
            self.row += 1
            self.col = 0
            if self.row >= HEIGHT:
                self.row = HEIGHT - 1
                self.scroll()
        line = self.screen[self.row]
        self.screen[self.row] = line[: self.col] + ch + line[self.col + 1 :]
        if self.col >= WIDTH - 1:
            self.pending = True
        else:
            self.col += 1

    def csi(self, final: str, params: str) -> None:
        n = int(params) if params else 0
        self.pending = False
        if final == "A":
            self.row = max(0, self.row - (n or 1))
        elif final == "B":
            self.row = min(HEIGHT - 1, self.row + (n or 1))
        elif final == "C":
            self.col = min(WIDTH - 1, self.col + (n or 1))
        elif final == "D":
            self.col = max(0, self.col - (n or 1))
        elif final == "G":
            self.col = max(0, (n or 1) - 1)
        elif final == "H":
            self.row = self.col = 0
        elif final == "K":
            if n == 2:
                self.screen[self.row] = " " * WIDTH
            else:
                self.screen[self.row] = (
                    self.screen[self.row][: self.col]
                    + " " * (WIDTH - self.col)
                )
        elif final == "J":
            if n == 2:
                self.reset()
            else:
                self.screen[self.row] = (
                    self.screen[self.row][: self.col]
                    + " " * (WIDTH - self.col)
                )
                for r in range(self.row + 1, HEIGHT):
                    self.screen[r] = " " * WIDTH
        elif final != "m":
            raise AssertionError(f"unhandled CSI: {final} {params}")

    def write(self, text: str) -> None:
        i = 0
        while i < len(text):
            if text.startswith("\x1b[", i):
                j = i + 2
                while j < len(text) and (text[j].isdigit() or text[j] == ";"):
                    j += 1
                final = text[j] if j < len(text) else ""
                self.csi(final, text[i + 2 : j])
                i = j + 1
            elif text[i] == "\r":
                self.col, self.pending = 0, False
                i += 1
            elif text[i] == "\n":
                self.pending = False
                self.col = 0
                self.row += 1
                if self.row >= HEIGHT:
                    self.row = HEIGHT - 1
                    self.scroll()
                i += 1
            else:
                self.put(text[i])
                i += 1

    def rows(self) -> list[str]:
        """Screen contents with trailing whitespace stripped."""
        return [line.rstrip() for line in self.screen]


class OutputTap:
    """Stands in for ainput.stdout, forwarding every write to the emulator."""
    def __init__(self, emu: TerminalEmulator) -> None:
        self.emu = emu

    def write(self, text: str) -> int:
        self.emu.write(text)
        return len(text)

    def flush(self) -> None:
        pass


def padded(rows: list[str]) -> list[str]:
    """Pad expected screen rows with blanks up to the full height."""
    return rows + [""] * (HEIGHT - len(rows))


class TestConsoleGeometry(unittest.IsolatedAsyncioTestCase):
    """Drives a real Console over a pty and asserts on emulator output."""

    def setUp(self) -> None:
        self.emu = TerminalEmulator()
        master, slave = pty.openpty()
        winsize = struct.pack("HHHH", HEIGHT, WIDTH, 0, 0)
        fcntl.ioctl(slave, termios.TIOCSWINSZ, winsize)
        self.master, self.slave = master, slave
        self.saved_fd = os.dup(0)
        os.dup2(slave, 0)
        self.real_stdout = ainput.stdout
        ainput.stdout = OutputTap(self.emu)
        self.console = Console("you> ")
        self.task: asyncio.Task | None = None

    async def asyncTearDown(self) -> None:
        if self.task and not self.task.done():
            self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task
        ainput.stdout = self.real_stdout
        os.dup2(self.saved_fd, 0)
        os.close(self.saved_fd)
        os.close(self.master)
        os.close(self.slave)

    async def feed(self, data: bytes, settle: float) -> None:
        """Write keystrokes to the pty master and let the loop process them."""
        os.write(self.master, data)
        await asyncio.sleep(settle)

    async def test_wrap_at_bottom_preserves_prior_lines(self):
        seed = ["AAAAAAAA", "BBBBBBBB", "CCCCCCCC"]
        self.emu.write("\n".join(seed) + "\n")
        self.task = asyncio.create_task(self.console.ainput())
        await asyncio.sleep(0.3)
        typed = "x" * 56 # 5+56 columns: region hits row 6, one scroll
        await self.feed(typed.encode(), 1.0)
        content = "you> " + typed
        rows = [content[i : i + WIDTH] for i in range(0, len(content), WIDTH)]
        # assert before Enter: the submitting newline at the bottom row
        # scrolls once more, which is correct terminal behavior
        expected = padded((seed + rows)[-HEIGHT:])
        assert self.emu.rows() == expected, self.emu.rows()
        await self.feed(b"\r", 0.3)
        line = await asyncio.wait_for(self.task, 5)
        assert line == typed, line

    async def test_block_backspace_across_wrap(self):
        seed = ["AAAAAAAA", "BBBBBBBB", "CCCCCCCC"]
        self.emu.write("\n".join(seed) + "\n")
        self.task = asyncio.create_task(self.console.ainput_block())
        await asyncio.sleep(0.3)
        await self.feed(b"y" * 16, 0.6) # 15 fill the row; 16th wraps
        expected = padded(seed + ["you> " + "y" * 15, "y"])
        assert self.emu.rows() == expected, self.emu.rows()
        await self.feed(b"\x7f", 0.6) # backspace to the exact boundary
        expected = padded(seed + ["you> " + "y" * 15])
        assert self.emu.rows() == expected, self.emu.rows()
        await self.feed(b"\x7f", 0.6) # the move_up that used to erase row 2
        expected = padded(seed + ["you> " + "y" * 14])
        assert self.emu.rows() == expected, self.emu.rows()
        await self.feed(b"\x04", 0.3) # Ctrl-D submits
        line = await asyncio.wait_for(self.task, 5)
        assert line == "y" * 14, line

    async def test_recall_multiline_at_bottom(self):
        entry = "alpha\nbeta\ngamma\ndelta\nepsilon"
        # populate history through the real block-submit path
        self.task = asyncio.create_task(self.console.ainput_block())
        await asyncio.sleep(0.3)
        await self.feed(entry.encode(), 0.6)
        await self.feed(b"\x04", 0.3) # Ctrl-D submits the block
        assert await asyncio.wait_for(self.task, 5) == entry
        self.emu.reset()
        seed = ["AAAAAAAA", "BBBBBBBB"]
        self.emu.write("\n".join(seed) + "\n")
        self.task = asyncio.create_task(self.console.ainput())
        await asyncio.sleep(0.3)
        await self.feed(b"\x1b[A", 0.8) # Up arrow recalls the entry
        content = ("you> " + entry).split("\n")
        expected = padded((seed + content)[-HEIGHT:])
        assert self.emu.rows() == expected, self.emu.rows()
        await self.feed(b"\r", 0.3)
        line = await asyncio.wait_for(self.task, 5)
        assert line == entry, line

    async def test_write_line_and_stream_during_prompt(self):
        seed = ["AAAAAAAA", "BBBBBBBB", "CCCCCCCC"]
        self.emu.write("\n".join(seed) + "\n")
        self.task = asyncio.create_task(self.console.ainput())
        await asyncio.sleep(0.3)
        await self.feed(b"abc", 0.4)
        assert self.emu.rows() == padded(seed + ["you> abc"])
        await self.console.write_line("msg")
        assert self.emu.rows() == padded(seed + ["msg", "you> abc"])
        await self.console.write_line("")
        assert self.emu.rows() == padded(seed + ["msg", "", "you> abc"])
        await self.console.write_stream("hello")
        # the blank separator must survive the first stream fragment
        assert self.emu.rows() == padded(
            ["BBBBBBBB", "CCCCCCCC", "msg", "", "hello", "you> abc"]
        )
        await self.console.write_stream(" world")
        assert self.emu.rows() == padded(
            ["BBBBBBBB", "CCCCCCCC", "msg", "", "hello world", "you> abc"]
        )
        await self.feed(b"x" * 16, 0.8) # wraps the input to two rows
        wrapped = "you> abc" + "x" * 12
        assert self.emu.rows() == padded(
            ["CCCCCCCC", "msg", "", "hello world", wrapped, "x" * 4]
        )
        await self.console.write_line("msg2")
        assert self.emu.rows() == padded(
            ["msg", "", "hello world", "msg2", wrapped, "x" * 4]
        )
        await self.feed(b"\r", 0.3)
        line = await asyncio.wait_for(self.task, 5)
        assert line == "abc" + "x" * 16, line

    async def test_write_stream_newline_policy(self):
        def check(*rows: str) -> None:
            actual = self.emu.rows()
            assert actual == padded(list(rows)), actual

        self.task = asyncio.create_task(self.console.ainput())
        await asyncio.sleep(0.3)
        check("you>")
        # newline-terminated text commits whole lines, no phantom blanks
        await self.console.write_stream("aaa\n")
        check("aaa", "you>")
        await self.console.write_stream("bbb\n")
        check("aaa", "bbb", "you>")
        # explicit separator newlines are committed caller content
        await self.console.write_stream("\n")
        check("aaa", "bbb", "", "you>")
        # done closes an open line with exactly one newline
        await self.console.write_stream("ccc", done=True)
        check("aaa", "bbb", "", "ccc", "you>")
        # done with nothing open is a no-op redraw
        await self.console.write_stream("", done=True)
        check("aaa", "bbb", "", "ccc", "you>")
        await self.feed(b"\r", 0.3)
        line = await asyncio.wait_for(self.task, 5)
        assert line == "", line


if __name__ == "__main__":
    unittest.main()
