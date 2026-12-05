"""A file that is not there, or is not audio, gets a Thai line, not a traceback.

Run: .venv/bin/python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from karaokelive import transpose
from karaokelive.cli import main
from karaokelive.stem_player import STEMS

ROOT = Path(__file__).resolve().parent.parent


class BadInputTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        patcher = mock.patch("karaokelive.range.default_state_dir",
                             return_value=self.dir / "state")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.missing = self.dir / "no-such-song.mp3"
        self.broken = self.dir / "broken.mp3"
        self.broken.write_bytes(b"not audio at all")
        self.out = self.dir / "out.wav"

    def run_cli(self, *argv) -> tuple[int, str]:
        said = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(said):
            code = main([str(a) for a in argv])
        return code, said.getvalue()

    def test_the_command_itself_prints_no_traceback(self):
        env = dict(os.environ, HOME=str(self.dir), PYTHONPATH=str(ROOT),
                   XDG_DATA_HOME=str(self.dir / "share"))
        done = subprocess.run(
            [sys.executable, "-m", "karaokelive", "file", str(self.missing),
             str(self.out)], capture_output=True, text=True, encoding="utf-8",
            env=env, cwd=self.dir, timeout=120)
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertNotIn("Traceback", done.stderr)
        self.assertIn(f"ไม่พบไฟล์: {self.missing}", done.stderr)
        self.assertFalse(self.out.exists())

    def test_every_command_that_reads_a_song(self):
        commands = {
            "file": lambda path: ("file", path, self.out),
            "key": lambda path: ("key", path),
            "range": lambda path: ("range", "--from-file", path),
            "prerender": lambda path: ("prerender", path, self.dir / "stems"),
        }
        for name, command in commands.items():
            for path, words in ((self.missing, "ไม่พบไฟล์"),
                                (self.broken, "อ่านเสียงจากไฟล์นี้ไม่ได้"),
                                (self.dir, "เป็นโฟลเดอร์")):
                with self.subTest(f"{name} {path.name}"):
                    code, said = self.run_cli(*command(path))
                    self.assertEqual(code, 1, said)
                    self.assertIn(words, said)
                    self.assertIn(str(path), said)
                    self.assertFalse(self.out.exists())
        self.assertFalse((self.dir / "state").exists())

    def test_a_key_shift_still_names_the_stem_it_could_not_read(self):
        stems = {}
        for name in STEMS:
            stems[name] = str(self.dir / f"{name}.wav")
            Path(stems[name]).write_bytes(b"not audio at all")
        with self.assertRaises(RuntimeError) as caught:
            transpose.shift_stems(stems, -2)
        self.assertIn("เลื่อนคีย์สเต็ม", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
