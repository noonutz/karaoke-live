"""Key shifting from the command line.

Run: .venv/bin/python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import contextlib
import io
import shlex
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from karaokelive import audio_io, transpose
from karaokelive.cli import main
from karaokelive.range import Profile
from karaokelive.setlist import Setlist
from karaokelive.stem_player import STEMS

SR = 48000


def _stereo(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.stack([left, right], axis=1).astype(np.float32)


def _tone(freq: float, seconds: float = 4.0) -> np.ndarray:
    return 0.4 * np.sin(2 * np.pi * freq * np.arange(int(SR * seconds)) / SR)


def _peak_hz(path: Path) -> float:
    data = audio_io.load(path, SR)[:, 0].astype(np.float64)
    middle = data[SR:3 * SR]
    size = 1 << 19
    spectrum = np.abs(np.fft.rfft(middle * np.hanning(len(middle)), size))
    return float(np.argmax(spectrum) * SR / size)


class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        state = self.dir / "state"
        for module in ("range", "setlist"):
            patcher = mock.patch(f"karaokelive.{module}.default_state_dir",
                                 return_value=state)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main([str(a) for a in argv])
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def song(self, data: np.ndarray, name: str = "song.wav") -> Path:
        path = self.dir / name
        audio_io.save(path, data, SR)
        return path


class FileTests(_Base):
    def wide(self, freq: float) -> Path:
        """A tone on the left only: the centre-cancel engine keeps it."""
        return self.song(_stereo(_tone(freq), np.zeros(4 * SR)))

    def test_transpose_shifts_after_the_vocal_cut(self):
        source, target = self.wide(440.0), self.dir / "out.wav"
        code, out, _err = self.run_cli("file", source, target,
                                       "--transpose", "-2")
        self.assertEqual(code, 0)
        self.assertAlmostEqual(_peak_hz(target), 392.0, delta=2.0)
        self.assertIn("resample", out)
        self.assertIn("(-2", out)
        self.assertEqual(len(audio_io.load(target, SR)), 4 * SR)

    def test_auto_fits_the_saved_range(self):
        Profile(low=45.0, high=72.0).save()  # A2-C5
        source, target = self.wide(650.0), self.dir / "out.wav"  # flat E5
        code, out, _err = self.run_cli("file", source, target,
                                       "--transpose", "auto")
        self.assertEqual(code, 0)
        self.assertAlmostEqual(_peak_hz(target), 650.0 * 2 ** (-4 / 12),
                               delta=3.0)
        self.assertIn("(-4", out)

    def test_auto_without_a_profile_is_thai_and_exit_2(self):
        source, target = self.wide(440.0), self.dir / "out.wav"
        code, _out, err = self.run_cli("file", source, target,
                                       "--transpose", "auto")
        self.assertEqual(code, 2)
        self.assertRegex(err, "[ก-๙]")
        self.assertNotIn("Traceback", err)
        self.assertFalse(target.exists())

    def test_out_of_range_is_refused(self):
        for bad in ("13", "-13", "1.5", "up"):
            with self.subTest(bad=bad):
                code, _out, err = self.run_cli("file", "in.wav", "out.wav",
                                               "--transpose", bad)
                self.assertEqual(code, 2)
                self.assertRegex(err, "[ก-๙]")

    def test_rubberband_without_the_filter_is_exit_2(self):
        source = self.wide(440.0)
        with mock.patch.object(transpose, "has_rubberband", return_value=False):
            code, _out, err = self.run_cli(
                "file", source, self.dir / "o.wav", "--transpose", "2",
                "--method", "rubberband")
        self.assertEqual(code, 2)
        self.assertRegex(err, "[ก-๙]")


class KeyTests(_Base):
    def test_prints_the_new_key_and_a_command_that_works(self):
        Profile(low=45.0, high=72.0).save()
        tone = _tone(650.0)
        source = self.song(_stereo(tone, tone), "my song.wav")
        code, out, _err = self.run_cli("key", source)
        self.assertEqual(code, 0)
        self.assertIn("คีย์หลังเลื่อน:", out)
        line = next(x for x in out.splitlines() if "karaokelive file" in x)
        command = line[line.index("karaokelive file"):]
        code, _out, err = self.run_cli(*shlex.split(command)[1:])
        self.assertEqual(code, 0, err)
        self.assertTrue((self.dir / "my song_key-4.wav").is_file())

    def test_a_song_that_fits_gets_no_shift_advice(self):
        Profile(low=45.0, high=72.0).save()
        tone = _tone(220.0)
        code, out, _err = self.run_cli("key", self.song(_stereo(tone, tone)))
        self.assertEqual(code, 0)
        self.assertNotIn("--transpose", out)


class QueueTests(_Base):
    def queue(self) -> list:
        return Setlist().items()

    def test_add_records_the_wish(self):
        code, out, _err = self.run_cli("queue", "add", "/music/a.mp3",
                                       "--transpose", "-3")
        self.assertEqual(code, 0)
        self.assertIn("คีย์ -3", out)
        self.assertEqual(self.queue()[0].transpose, -3)
        _code, listing, _err = self.run_cli("queue", "list")
        self.assertIn("คีย์ -3", listing)

    def test_add_auto_needs_a_profile(self):
        code, _out, err = self.run_cli("queue", "add", "/music/a.mp3",
                                       "--transpose", "auto")
        self.assertEqual(code, 2)
        self.assertRegex(err, "[ก-๙]")
        self.assertEqual(self.queue(), [])
        Profile(low=45.0, high=72.0).save()
        code, _out, _err = self.run_cli("queue", "add", "/music/a.mp3",
                                        "--transpose", "auto")
        self.assertEqual(code, 0)
        self.assertTrue(self.queue()[0].auto_fit)

    def test_run_waits_for_the_key_shift(self):
        tone = _stereo(_tone(440.0), _tone(440.0))
        source = self.song(tone)
        stems = {name: str(self.song(tone, f"{name}.wav")) for name in STEMS}
        self.run_cli("queue", "add", source, "--transpose", "2")
        real = transpose.shift

        def slow(*args, **kwargs):  # longer than the command's polling step
            time.sleep(0.4)
            return real(*args, **kwargs)

        with mock.patch.object(transpose, "shift", side_effect=slow), \
                mock.patch("karaokelive.prerender.separate_file",
                           side_effect=lambda *_a, **_k: dict(stems)):
            code, out, err = self.run_cli("queue", "run", "--outdir",
                                          self.dir / "out")
        self.assertEqual(code, 0, err)
        self.assertIn("เลื่อนคีย์แล้ว", out)
        self.assertNotIn("-> None", out)
        self.assertIsNotNone(transpose.shifted_stem_paths(stems, 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
