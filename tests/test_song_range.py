"""The panel's key advice for a queued song comes from its vocals.

Run: .venv/bin/python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from karaokelive import audio_io
from karaokelive.range import Profile
from karaokelive.setlist import Setlist
from karaokelive.stem_player import STEMS
from karaokelive.ui import estimate_song_range

SR = 48000


def _tones(*freqs: float, seconds: float = 1.0) -> np.ndarray:
    """Stereo audio: one steady tone after another."""
    t = np.arange(int(SR * seconds)) / SR
    mono = np.concatenate([0.4 * np.sin(2 * np.pi * f * t) for f in freqs])
    return np.stack([mono, mono], axis=1).astype(np.float32)


class SongRangeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        patcher = mock.patch("karaokelive.range.default_state_dir",
                             return_value=self.dir / "state")
        patcher.start()
        self.addCleanup(patcher.stop)
        Profile(low=45.0, high=72.0).save()  # A2-C5
        self.setlist = Setlist(path=self.dir / "setlist.json")
        self.item = self.setlist.add("/music/song.mp3")

    def _write(self, name: str, data: np.ndarray) -> str:
        path = str(self.dir / name)
        audio_io.save(path, data, SR, bits=16)
        return path

    def test_four_stem_item_uses_the_vocals_stem(self):
        stems = {name: self._write(f"{name}.wav", _tones(110.0, 110.0))
                 for name in STEMS}
        stems["vocals"] = self._write("vocals.wav", _tones(220.0, 659.25))
        self.setlist.set_status(self.item.id, "ready", stems=stems)

        fit = estimate_song_range(self.item.id, self.setlist)

        self.assertIsNotNone(fit)
        self.assertEqual(fit["song_notes"], "A3-E5")
        self.assertFalse(fit["approximate"])
        self.assertLess(fit["shift"], 0)  # E5 is above the C5 ceiling

    def test_two_stem_item_still_uses_the_vocals_sibling(self):
        instrumental = self._write("no_vocals.wav", _tones(110.0, 110.0))
        self._write("vocals.wav", _tones(220.0, 659.25))
        self.setlist.set_status(self.item.id, "ready",
                                instrumental=instrumental)

        fit = estimate_song_range(self.item.id, self.setlist)

        self.assertEqual(fit["song_notes"], "A3-E5")
        self.assertFalse(fit["approximate"])

    def test_mix_without_vocals_is_marked_approximate(self):
        instrumental = self._write("mix.wav", _tones(220.0, 329.63))
        self.setlist.set_status(self.item.id, "ready",
                                instrumental=instrumental)

        fit = estimate_song_range(self.item.id, self.setlist)

        self.assertTrue(fit["approximate"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
