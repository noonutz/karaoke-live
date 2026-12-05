"""What the panel tells the overlay: what is on, in which key, and what is next.

Run: .venv/bin/python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import json
import threading
import unittest
import urllib.request
from unittest import mock

import numpy as np

from karaokelive import audio_io, transpose
from tests.test_panel_transpose import SR, _call, _PanelBase


class _OverlayState(_PanelBase):
    def play(self, item_id: str) -> None:
        status, body = _call(self.base, "/api/queue/play", {"id": item_id})
        self.assertEqual(status, 200, body)

    def stop(self) -> None:
        _call(self.base, "/api/queue/stop", {})

    def next_title(self) -> str | None:
        following = self.state()["next"]
        return following and following["title"]


class ActivityTests(_OverlayState):
    def test_nothing_on(self):
        self.ready_song()
        self.start_panel()
        state = self.state()
        self.assertEqual((state["activity"], state["next"]), ("idle", None))

    def test_live_sound(self):
        self.ready_song()
        self.start_panel()
        _status, state = _call(self.base, "/api/start", {})
        self.assertEqual((state["activity"], state["next"]), ("live", None))
        _status, state = _call(self.base, "/api/stop", {})
        self.assertEqual(state["activity"], "idle")

    def test_a_queued_song(self):
        item_id, _ = self.ready_song("first")
        other, _ = self.ready_song("second")
        self.setlist.set_details(other, artist="วงน้ำ")
        self.start_panel()
        self.play(item_id)
        state = self.state()
        self.assertEqual(state["activity"], "queue")
        self.assertEqual(state["next"],
                         {"id": other, "title": "second", "artist": "วงน้ำ"})
        self.assertEqual(state["now_playing"]["original_key"],
                         {"key": "A", "mode": "minor"})
        self.assertIsNone(state["now_playing"]["pending"])
        self.stop()
        state = self.state()
        self.assertEqual((state["activity"], state["next"]), ("idle", None))

    def test_a_song_whose_key_is_unknown(self):
        item_id, _ = self.ready_song(key=None, mode=None)
        self.start_panel()
        self.play(item_id)
        self.assertIsNone(self.state()["now_playing"]["original_key"])

    def test_the_event_stream_carries_them(self):
        item_id, _ = self.ready_song("first")
        self.ready_song("second")
        self.start_panel()
        self.play(item_id)
        with urllib.request.urlopen(self.base + "/api/events",
                                    timeout=10) as stream:
            line = stream.readline()
        frame = json.loads(line[len(b"data:"):])
        self.assertEqual(frame["activity"], "queue")
        self.assertEqual(frame["next"]["title"], "second")
        self.assertIn("original_key", frame["now_playing"])
        self.assertIn("pending", frame["now_playing"])


class NextSongTests(_OverlayState):
    def test_it_follows_the_queue_and_goes_round(self):
        a, _ = self.ready_song("a")
        waiting = self.setlist.add(str(self.dir / "waiting.mp3"))
        b, _ = self.ready_song("b")
        c, _ = self.ready_song("c")
        self.start_panel()
        self.play(a)
        self.assertEqual(self.next_title(), "b")  # past the one not ready
        self.stop()
        self.play(c)
        self.assertEqual(self.next_title(), "a")
        _call(self.base, "/api/queue/move", {"id": b, "before": a})
        self.assertEqual(self.next_title(), "b")
        _call(self.base, "/api/queue/move", {"id": waiting.id, "before": b})
        self.assertEqual(self.next_title(), "b")

    def test_a_mix_without_stems_can_be_next(self):
        a, _ = self.ready_song("a")
        mix = self.dir / "mix.wav"
        audio_io.save(mix, np.zeros((SR, 2), np.float32), SR, bits=16)
        legacy = self.setlist.add(str(mix), title="mix")
        self.setlist.set_status(legacy.id, "ready", instrumental=str(mix))
        self.start_panel()
        self.play(a)
        self.assertEqual(self.next_title(), "mix")

    def test_the_only_song_has_nothing_after_it(self):
        a, _ = self.ready_song("a")
        self.setlist.add(str(self.dir / "waiting.mp3"))
        self.start_panel()
        self.play(a)
        self.assertIsNone(self.state()["next"])


class PendingKeyTests(_OverlayState):
    def test_the_key_on_its_way_is_named_until_it_plays(self):
        item_id, _ = self.ready_song()
        self.start_panel()
        release = threading.Event()
        self.addCleanup(release.set)
        real = transpose.shift

        def held(*args, **kwargs):
            release.wait(30)
            return real(*args, **kwargs)

        with mock.patch("karaokelive.transpose.shift", side_effect=held):
            self.play(item_id)
            self.post({"id": item_id, "semitones": -2})
            now = self.state()["now_playing"]
            self.assertEqual(now["transpose"], 0)
            self.assertEqual(now["pending"],
                             {"transpose": -2, "key": "G", "mode": "minor"})
            release.set()
            self.wait(lambda: self.state()["now_playing"]["transpose"] == -2,
                      "the shifted files")
        now = self.state()["now_playing"]
        self.assertIsNone(now["pending"])
        self.assertEqual(now["original_key"], {"key": "A", "mode": "minor"})

    def test_a_failed_render_is_not_on_its_way(self):
        item_id, _ = self.ready_song()
        self.start_panel()
        with mock.patch("karaokelive.transpose.shift",
                        side_effect=RuntimeError("x")):
            self.play(item_id)
            self.post({"id": item_id, "semitones": 2})
            self.wait_state(item_id, "failed")
        self.assertIsNone(self.state()["now_playing"]["pending"])


if __name__ == "__main__":
    unittest.main()
