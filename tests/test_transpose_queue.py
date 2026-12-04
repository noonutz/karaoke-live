"""The queue side of key shifting: wishes, analysis, worker, shifted files.

Run: .venv/bin/python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from karaokelive import audio_io, transpose
from karaokelive.prerender import PrerenderWorker, analyze
from karaokelive.range import Profile
from karaokelive.setlist import Setlist
from karaokelive.stem_player import STEMS, StemPlayer

SR = 48000


def _tones(*groups: tuple, seconds: float = 1.0) -> np.ndarray:
    """Stereo audio: each group of frequencies sounds together, in turn."""
    t = np.arange(int(SR * seconds)) / SR
    mono = np.concatenate([
        sum(np.sin(2 * np.pi * f * t) for f in group) * (0.5 / len(group))
        for group in groups])
    return np.stack([mono, mono], axis=1).astype(np.float32)


def _peak_hz(path: str) -> float:
    data = audio_io.load(path, SR)[:, 0].astype(np.float64)
    middle = data[len(data) // 4:3 * len(data) // 4]
    size = 1 << 19
    spectrum = np.abs(np.fft.rfft(middle * np.hanning(len(middle)), size))
    return float(np.argmax(spectrum) * SR / size)


def _folders(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.is_dir())


class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        patcher = mock.patch("karaokelive.range.default_state_dir",
                             return_value=self.dir / "state")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.setlist = Setlist(path=self.dir / "setlist.json")

    def write(self, path: Path, data: np.ndarray) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        audio_io.save(path, data, SR, bits=16)
        return str(path)

    def make_stems(self, name: str = "stems",
                   vocals: np.ndarray | None = None) -> dict[str, str]:
        tone = _tones((440.0,), seconds=2.0)
        folder = self.dir / name
        return {stem: self.write(folder / f"{stem}.wav",
                                 vocals if stem == "vocals" and vocals is not None
                                 else tone)
                for stem in STEMS}

    def make_song(self) -> str:
        """An A minor progression: Am, Dm, Em, Am."""
        chords = ((440.0, 523.25, 659.25), (587.33, 698.46, 880.0),
                  (659.25, 783.99, 987.77), (440.0, 523.25, 659.25))
        return self.write(self.dir / "song.wav", _tones(*chords))

    def render(self, item_id: str, stems: dict, **kwargs) -> PrerenderWorker:
        """Run the worker (with a stub separator) until it has nothing left."""
        worker = PrerenderWorker(self.setlist, self.dir / "out",
                                 separator=lambda _s, _o: dict(stems),
                                 poll_s=0.02, **kwargs)
        worker.start()
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if (self.setlist.get(item_id).status in ("ready", "failed")
                        and not worker.busy):
                    break
                time.sleep(0.02)
        finally:
            worker.stop()
        return worker


class SetlistWishTests(_Base):
    def test_old_queue_file_loads_with_defaults(self):
        old = [{"id": "abc12345", "title": "เก่า", "source": "/music/a.mp3",
                "status": "ready", "instrumental": None, "stems": None,
                "bpm": 120.0, "error": None, "added_at": 1.0,
                "duration_s": 3.0}]
        path = self.dir / "old.json"
        path.write_text(json.dumps(old), encoding="utf-8")
        item = Setlist(path=path).get("abc12345")
        self.assertEqual((item.transpose, item.auto_fit), (0, False))
        self.assertIsNone(item.key)
        self.assertIsNone(item.song_low)

    def test_status_changes_keep_the_wish(self):
        item = self.setlist.add("/music/a.mp3", transpose=-3, auto_fit=True)
        self.setlist.set_status(item.id, "ready", key="A", mode="minor",
                                song_low=57.0, song_high=76.0)
        self.setlist.set_status(item.id, "rendering")
        again = Setlist(path=self.setlist.path).get(item.id)
        self.assertEqual((again.transpose, again.auto_fit), (-3, True))
        self.assertIsNone(again.key)  # analysis resets like bpm does

    def test_set_transpose_validates(self):
        item = self.setlist.add("/music/a.mp3")
        self.assertEqual(self.setlist.set_transpose(item.id, 4).transpose, 4)
        with self.assertRaises(ValueError):
            self.setlist.set_transpose(item.id, 13)
        with self.assertRaises(KeyError):
            self.setlist.set_transpose("nope", 1)
        with self.assertRaises(ValueError):
            self.setlist.add("/music/b.mp3", transpose=-13)
        self.assertEqual(Setlist(path=self.setlist.path).get(item.id).transpose,
                         4)


class ShiftedFileTests(_Base):
    def test_files_are_playable_and_rendered_once(self):
        stems = self.make_stems()
        self.assertIsNone(transpose.shifted_stem_paths(stems, -2))
        paths, method = transpose.shift_stems(stems, -2)
        self.assertEqual(method, "resample")
        self.assertEqual(transpose.shifted_stem_paths(stems, -2), paths)
        self.assertEqual(Path(paths["bass"]),
                         Path(stems["vocals"]).parent / "transpose_-2" / "bass.wav")
        with StemPlayer(paths, sample_rate=SR) as player:
            self.assertAlmostEqual(player.duration_s, 2.0, places=3)
        self.assertAlmostEqual(_peak_hz(paths["other"]), 392.0, delta=2.0)
        with mock.patch.object(transpose, "shift",
                               side_effect=AssertionError("rendered again")):
            self.assertEqual(transpose.shift_stems(stems, -2)[0], paths)

    def test_a_new_shift_starts_from_the_originals(self):
        stems = self.make_stems()
        before = Path(stems["vocals"]).read_bytes()
        transpose.shift_stems(stems, -2)
        paths, _ = transpose.shift_stems(stems, 1)
        self.assertAlmostEqual(_peak_hz(paths["vocals"]), 466.16, delta=2.0)
        self.assertEqual(Path(stems["vocals"]).read_bytes(), before)

    def test_zero_means_the_originals(self):
        stems = self.make_stems()
        self.assertEqual(transpose.shift_stems(stems, 0), (stems, None))
        self.assertEqual(_folders(Path(stems["vocals"]).parent), [])

    def test_a_failure_leaves_nothing_half_done(self):
        stems = self.make_stems()
        real = transpose.shift
        calls = []

        def flaky(*args, **kwargs):
            calls.append(1)
            if len(calls) == 3:
                raise RuntimeError("ดิสก์เต็ม")
            return real(*args, **kwargs)

        with mock.patch.object(transpose, "shift", side_effect=flaky):
            with self.assertRaises(RuntimeError):
                transpose.shift_stems(stems, 2)
        self.assertEqual(_folders(Path(stems["vocals"]).parent), [])
        self.assertIsNone(transpose.shifted_stem_paths(stems, 2))

    def test_prune_removes_only_unused_shift_folders(self):
        stems = self.make_stems()
        folder = Path(stems["vocals"]).parent
        transpose.shift_stems(stems, -2)
        transpose.shift_stems(stems, 3)
        (folder / "keep-me").mkdir()
        (folder / "transpose_+5").mkdir()
        (folder / "transpose_+5" / "notes.txt").write_text("mine")
        transpose.prune_shifts(stems, keep={3})
        self.assertEqual(_folders(folder),
                         ["keep-me", "transpose_+3", "transpose_+5"])
        self.assertTrue((folder / "transpose_+5" / "notes.txt").is_file())


class WorkerTests(_Base):
    def test_worker_records_key_and_sung_range(self):
        item = self.setlist.add(self.make_song())
        stems = self.make_stems(vocals=_tones((220.0,), (650.0,)))
        self.render(item.id, stems)
        done = self.setlist.get(item.id)
        self.assertEqual(done.status, "ready")
        self.assertEqual((done.key, done.mode), ("A", "minor"))
        self.assertAlmostEqual(done.song_low, 57.0, delta=0.3)
        self.assertAlmostEqual(done.song_high, 75.76, delta=0.1)

    def test_analysis_never_raises(self):
        info = analyze("/no/such/file.mp3", {"vocals": "/no/such/vocals.wav"})
        self.assertIsNone(info.key)
        self.assertIsNone(info.song_low)
        self.assertIsNone(analyze("/no/such/file.mp3", None).bpm)

    def test_wanted_shift_is_rendered_after_separation(self):
        item = self.setlist.add(self.make_song(), transpose=-2)
        stems = self.make_stems()
        self.render(item.id, stems)
        self.assertIsNotNone(transpose.shifted_stem_paths(stems, -2))

    def test_auto_fit_follows_the_profile(self):
        Profile(low=45.0, high=72.0).save()  # A2-C5
        item = self.setlist.add(self.make_song(), auto_fit=True)
        stems = self.make_stems(vocals=_tones((220.0,), (650.0,)))  # A3-E5
        self.render(item.id, stems)
        done = self.setlist.get(item.id)
        self.assertEqual((done.transpose, done.auto_fit), (-4, True))
        self.assertIsNotNone(transpose.shifted_stem_paths(stems, -4))

    def test_auto_fit_is_limited_to_six_semitones(self):
        Profile(low=36.0, high=60.0).save()  # C2-C4
        item = self.setlist.add(self.make_song(), auto_fit=True)
        stems = self.make_stems(vocals=_tones((220.0,), (659.25,)))
        asked: list[str] = []
        self.render(item.id, stems, on_shift=asked.append)
        self.assertEqual(self.setlist.get(item.id).transpose, -6)
        self.assertEqual(asked, [item.id])

    def test_auto_fit_without_a_profile_keeps_the_key(self):
        item = self.setlist.add(self.make_song(), auto_fit=True)
        with self.assertLogs("karaokelive.prerender", "WARNING"):
            self.render(item.id, self.make_stems())
        done = self.setlist.get(item.id)
        self.assertEqual((done.status, done.transpose), ("ready", 0))

    def test_a_failed_shift_leaves_the_song_ready(self):
        item = self.setlist.add(self.make_song(), transpose=2)
        with mock.patch.object(transpose, "shift",
                               side_effect=RuntimeError("พัง")):
            with self.assertLogs("karaokelive.prerender", "WARNING"):
                self.render(item.id, self.make_stems())
        self.assertEqual(self.setlist.get(item.id).status, "ready")

    def test_a_new_render_drops_old_shifted_files(self):
        stems = self.make_stems()
        transpose.shift_stems(stems, 5)
        item = self.setlist.add(self.make_song())
        self.render(item.id, stems)
        self.assertIsNone(transpose.shifted_stem_paths(stems, 5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
