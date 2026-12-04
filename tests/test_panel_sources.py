"""One sound source at a time: nothing of the previous one may linger.

Demo mode drives the real panel over HTTP, so no audio device is needed.

Run: .venv/bin/python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import unittest

from tests.test_panel_transpose import _call, _make_stems, _PanelBase


class _SourceBase(_PanelBase):
    def song(self, name: str = "song", seconds: float = 12.0,
             **fields) -> str:
        stems = _make_stems(self.dir / name, seconds=seconds)
        item = self.setlist.add(stems["vocals"], title=name)
        self.setlist.set_status(item.id, "ready", stems=stems, key="A",
                                mode="minor", **fields)
        return item.id

    def call(self, path: str, body: dict | None = None) -> dict:
        status, reply = _call(self.base, path, body)
        self.assertEqual(status, 200, reply)
        return reply

    def hear_live(self) -> dict:
        """Run the live (demo) source until it reports a tempo and a chord."""
        self.call("/api/start", {})
        return self.wait(
            lambda: (s := self.state())["tempo"] and s["chord"] and s,
            "live tempo and chord")


class ReadoutTests(_SourceBase):
    def test_a_queued_song_shows_its_own_tempo_and_no_live_chord(self):
        item_id = self.song(bpm=96.0)
        self.start_panel()
        self.hear_live()
        state = self.call("/api/queue/play", {"id": item_id})
        for seen in (state, self.state()):
            self.assertEqual(seen["tempo"],
                             {"bpm": 96.0, "confidence": None, "source": "item"})
            self.assertIsNone(seen["chord"])

    def test_a_song_without_a_tempo_shows_none(self):
        item_id = self.song()
        self.start_panel()
        self.hear_live()
        state = self.call("/api/queue/play", {"id": item_id})
        self.assertIsNone(state["tempo"])
        self.assertIsNone(state["chord"])

    def test_nothing_of_the_song_stays_after_stop(self):
        item_id = self.song(bpm=96.0)
        self.start_panel()
        self.hear_live()
        self.call("/api/queue/play", {"id": item_id})
        state = self.call("/api/queue/stop", {})
        self.assertIsNone(state["tempo"])
        self.assertIsNone(state["chord"])

    def test_nothing_of_the_song_stays_when_it_ends_by_itself(self):
        item_id = self.song(seconds=1.0, bpm=96.0)
        self.start_panel()
        self.hear_live()
        self.call("/api/queue/play", {"id": item_id})
        state = self.wait(
            lambda: (s := self.state())["now_playing"] is None and s,
            "the end of the song")
        self.assertIsNone(state["tempo"])
        self.assertIsNone(state["chord"])


class HandoverTests(_SourceBase):
    def test_the_live_vocal_cut_survives_a_queued_song(self):
        item_id = self.song()
        self.start_panel()
        self.call("/api/config", {"vocal_level": 0.7})
        self.call("/api/queue/play", {"id": item_id})
        self.assertEqual(self.state()["vocal_level"], 0.7)
        self.assertEqual(self.call("/api/queue/stop", {})["vocal_level"], 0.7)

    def test_starting_live_sound_ends_the_queued_song(self):
        item_id = self.song(bpm=96.0)
        self.start_panel()
        self.call("/api/queue/play", {"id": item_id})
        state = self.call("/api/start", {})
        self.assertTrue(state["running"])
        self.assertIsNone(state["now_playing"])
        self.assertFalse(state["stems"]["available"])
        self.assertNotEqual(state["key"].get("source"), "item")
        self.assertNotEqual((state["tempo"] or {}).get("source"), "item")


if __name__ == "__main__":
    unittest.main(verbosity=2)
