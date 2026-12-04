"""Changing a queued song's key from the panel, while idle and while playing.

Run: .venv/bin/python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import json
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np

from karaokelive import audio_io, transpose, ui
from karaokelive.setlist import Setlist
from karaokelive.stem_player import STEMS, StemPlayer
from karaokelive.ui import ControlPanel

SR = 48000


def _make_stems(folder: Path, freq: float = 440.0,
                seconds: float = 12.0) -> dict[str, str]:
    folder.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(SR * seconds)) / SR
    mono = (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    paths = {}
    for stem in STEMS:
        paths[stem] = str(folder / f"{stem}.wav")
        audio_io.save(paths[stem], np.stack([mono, mono], axis=1), SR, bits=16)
    return paths


def _call(base: str, path: str, body: dict | None = None):
    request = urllib.request.Request(
        base + path,
        data=None if body is None else json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, json.loads(exc.read())


class _PanelBase(unittest.TestCase):
    demo = True

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        patcher = mock.patch("karaokelive.range.default_state_dir",
                             return_value=self.dir / "state")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.setlist = Setlist(path=self.dir / "setlist.json")
        self.panel: ControlPanel | None = None

    def start_panel(self) -> None:
        self.panel = ControlPanel(port=0, demo=self.demo,
                                  setlist=self.setlist).start_in_background()
        self.addCleanup(self.panel.shutdown)
        self.base = f"http://127.0.0.1:{self.panel.bound_port}"

    def ready_song(self, name: str = "song", **fields) -> tuple[str, dict]:
        stems = _make_stems(self.dir / name)
        item = self.setlist.add(stems["vocals"], title=name)
        details = {"key": "A", "mode": "minor",
                   "song_low": 57.0, "song_high": 76.0, **fields}
        self.setlist.set_status(item.id, "ready", stems=stems,
                                bpm=120.0, **details)
        return item.id, stems

    def post(self, body: dict):
        return _call(self.base, "/api/queue/transpose", body)

    def row(self, item_id: str) -> dict:
        _status, body = _call(self.base, "/api/queue")
        return next(r for r in body["items"] if r["id"] == item_id)

    def state(self) -> dict:
        return _call(self.base, "/api/state")[1]

    def wait(self, condition, what: str, timeout: float = 60.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            value = condition()
            if value:
                return value
            time.sleep(0.05)
        self.fail(f"timed out waiting for {what}")

    def wait_state(self, item_id: str, wanted: str) -> dict:
        return self.wait(
            lambda: (r := self.row(item_id))["transpose_state"] == wanted and r,
            f"transpose_state {wanted}")


class ApiTests(_PanelBase):
    def test_row_describes_the_song_and_its_key(self):
        item_id, _stems = self.ready_song()
        self.start_panel()
        row = self.row(item_id)
        self.assertTrue(row["four_stems"])
        self.assertEqual((row["transpose"], row["auto_fit"]), (0, False))
        self.assertEqual((row["key_label"], row["target_key_label"]),
                         ("A minor", "A minor"))
        self.assertEqual(row["camelot"], "8A")
        self.assertEqual(row["suggested_shift"], -4)  # E5 into A2-C5
        self.assertEqual(row["transpose_state"], "off")
        queued = self.state()["queue"][0]
        self.assertEqual(queued["key_label"], "A minor")

    def test_new_key_is_accepted_at_once_and_rendered_behind(self):
        item_id, stems = self.ready_song()
        self.start_panel()
        status, body = self.post({"id": item_id, "semitones": -2})
        self.assertEqual(status, 200)
        self.assertEqual(body["item"]["transpose"], -2)
        self.assertEqual(body["item"]["target_key_label"], "G minor")
        self.assertEqual(body["item"]["target_camelot"], "6A")
        self.assertIn(body["item"]["transpose_state"], ("rendering", "ready"))
        row = self.wait_state(item_id, "ready")
        self.assertEqual(row["transpose_method"], "hybrid")
        self.assertIsNotNone(transpose.shifted_stem_paths(stems, -2))

    def test_back_to_the_original_key_drops_the_shifted_files(self):
        item_id, stems = self.ready_song()
        self.start_panel()
        self.post({"id": item_id, "semitones": 3})
        self.wait_state(item_id, "ready")
        status, body = self.post({"id": item_id, "semitones": 0})
        self.assertEqual(status, 200)
        self.assertEqual(body["item"]["transpose_state"], "off")
        self.assertEqual(list(Path(stems["vocals"]).parent.glob("transpose_*")), [])

    def test_auto_uses_the_singer_range(self):
        item_id, _stems = self.ready_song()
        self.start_panel()
        status, body = self.post({"id": item_id, "auto": True})
        self.assertEqual(status, 200)
        self.assertEqual((body["item"]["transpose"], body["item"]["auto_fit"]),
                         (-4, True))
        self.wait_state(item_id, "ready")

    def test_bad_requests_are_400_in_thai(self):
        item_id, _stems = self.ready_song()
        no_range, _ = self.ready_song("silent", song_low=None, song_high=None)
        self.start_panel()
        bodies = [{}, {"semitones": 1}, {"id": item_id},
                  {"id": item_id, "semitones": 7},
                  {"id": item_id, "semitones": -7},
                  {"id": item_id, "semitones": "2"},
                  {"id": item_id, "semitones": 1.5},
                  {"id": item_id, "semitones": True},
                  {"id": item_id, "auto": False},
                  {"id": item_id, "auto": True, "semitones": 1},
                  {"id": no_range, "auto": True}]
        for body in bodies:
            with self.subTest(body=body):
                status, answer = self.post(body)
                self.assertEqual(status, 400)
                self.assertRegex(answer["error"], r"[ก-๙]")
        self.assertEqual(self.row(item_id)["transpose"], 0)

    def test_unknown_song_is_404(self):
        self.start_panel()
        status, body = self.post({"id": "nope", "semitones": 1})
        self.assertEqual(status, 404)
        self.assertRegex(body["error"], r"[ก-๙]")

    def test_failed_and_two_stem_songs_are_409(self):
        failed = self.setlist.add(str(self.dir / "broken.mp3"))
        self.setlist.set_status(failed.id, "failed", error="x")
        mix = self.dir / "mix.wav"
        audio_io.save(mix, np.zeros((SR, 2), np.float32), SR, bits=16)
        legacy = self.setlist.add(str(mix))
        self.setlist.set_status(legacy.id, "ready", instrumental=str(mix))
        self.start_panel()
        for item_id in (failed.id, legacy.id):
            with self.subTest(item=item_id):
                status, body = self.post({"id": item_id, "semitones": 1})
                self.assertEqual(status, 409)
                self.assertRegex(body["error"], r"[ก-๙]")

    def test_waiting_song_keeps_the_wish_for_later(self):
        item = self.setlist.add(str(self.dir / "later.mp3"))
        self.start_panel()
        status, body = self.post({"id": item.id, "semitones": -3})
        self.assertEqual(status, 200)
        self.assertEqual((body["item"]["transpose"],
                          body["item"]["transpose_state"]), (-3, "off"))

    def test_failure_is_shown_and_can_be_retried(self):
        item_id, _stems = self.ready_song()
        self.start_panel()
        with mock.patch("karaokelive.transpose.shift",
                        side_effect=RuntimeError("ffmpeg เลื่อนคีย์ไม่สำเร็จ: x")):
            self.post({"id": item_id, "semitones": 2})
            row = self.wait_state(item_id, "failed")
        self.assertIn("ไม่สำเร็จ", row["transpose_error"])
        self.assertEqual(row["status"], "ready")
        self.post({"id": item_id, "semitones": 2})
        self.assertIsNone(self.wait_state(item_id, "ready")["transpose_error"])

    def test_server_start_renders_a_wish_without_files(self):
        item_id, stems = self.ready_song()
        self.setlist.set_transpose(item_id, 2)
        self.start_panel()
        self.wait_state(item_id, "ready")
        self.assertIsNotNone(transpose.shifted_stem_paths(stems, 2))

    def test_removing_a_song_removes_its_shifted_files(self):
        item_id, stems = self.ready_song()
        self.start_panel()
        self.post({"id": item_id, "semitones": 1})
        self.wait_state(item_id, "ready")
        status, _body = _call(self.base, "/api/queue/remove", {"id": item_id})
        self.assertEqual(status, 200)
        folder = Path(stems["vocals"]).parent
        self.assertEqual(list(folder.glob("transpose_*")), [])
        self.assertTrue(all(Path(p).is_file() for p in stems.values()))


class NoProfileTests(_PanelBase):
    demo = False

    def test_auto_without_a_saved_range_is_400(self):
        item_id, _stems = self.ready_song()
        self.start_panel()
        self.assertIsNone(self.row(item_id)["suggested_shift"])
        status, body = self.post({"id": item_id, "auto": True})
        self.assertEqual(status, 400)
        self.assertIn("karaokelive range", body["error"])


class PlayingTests(_PanelBase):
    def play(self, item_id: str) -> None:
        status, body = _call(self.base, "/api/queue/play", {"id": item_id})
        self.assertEqual(status, 200, body)

    def position(self) -> float:
        return self.state()["now_playing"]["position_s"]

    def setUp(self):
        super().setUp()
        self.blocks: list[np.ndarray] = []  # everything the player puts out
        real = StemPlayer.read

        def listen(player, frames):
            block = real(player, frames)
            self.blocks.append(block[:, 0].copy())
            return block

        patcher = mock.patch.object(StemPlayer, "read", listen)
        patcher.start()
        self.addCleanup(patcher.stop)

    def hearing_hz(self) -> float:
        """Dominant pitch of the last quarter second that was played."""
        recent = np.concatenate(self.blocks[-4:])[-SR // 4:].astype(np.float64)
        size = 1 << 16
        spectrum = np.abs(np.fft.rfft(recent * np.hanning(len(recent)), size))
        return float(np.argmax(spectrum) * SR / size)

    def wait_to_hear(self, hz: float) -> None:
        self.wait(lambda: len(self.blocks) >= 4 and abs(self.hearing_hz() - hz) < 4,
                  f"{hz} Hz to be playing", 10.0)

    def test_playing_a_shifted_song_shows_the_new_key(self):
        item_id, _stems = self.ready_song()
        self.start_panel()
        self.post({"id": item_id, "semitones": -2})
        self.wait_state(item_id, "ready")
        self.play(item_id)
        self.wait_to_hear(392.0)
        state = self.state()
        self.assertEqual(state["now_playing"]["transpose"], -2)
        self.assertEqual((state["key"]["key"], state["key"]["mode"],
                          state["key"]["camelot"]), ("G", "minor", "6A"))
        self.assertEqual(state["range_fit"]["song_notes"], "G3-D5")
        _call(self.base, "/api/queue/stop", {})
        self.assertIsNone(self.state()["key"]["key"])

    def test_key_change_mid_song_keeps_place_mix_and_loop(self):
        item_id, stems = self.ready_song()
        self.start_panel()
        self.play(item_id)
        status, body = _call(self.base, "/api/playback",
                             {"drums": 0.0, "vocals": 0.5, "loop_bars": 4})
        self.assertEqual(status, 200)
        loop = body["loop"]
        self.wait(lambda: self.position() > 0.5, "playback to move")
        before, started = self.position(), time.monotonic()
        self.post({"id": item_id, "semitones": 1})
        self.wait(lambda: self.state()["now_playing"]["transpose"] == 1,
                  "the player to switch")
        state = self.state()
        elapsed = time.monotonic() - started
        moved = state["now_playing"]["position_s"] - before
        # It carried on from where it was (the loop is 0-8 s long).
        self.assertGreater(moved % 8.0, 0.0)
        # On a slow machine the render outlasts the loop: compare around it.
        drift = (moved - elapsed + 4.0) % 8.0 - 4.0
        self.assertLess(abs(drift), 0.5)
        self.wait_to_hear(466.2)
        self.assertEqual((state["key"]["key"], state["key"]["mode"]),
                         ("A#", "minor"))
        self.assertEqual((state["stems"]["drums"], state["stems"]["vocals"]),
                         (0.0, 0.5))
        self.assertEqual(state["stems"]["loop"], loop)
        # Change again while playing: the files in use change with it.
        self.post({"id": item_id, "semitones": 0})
        self.wait(lambda: self.state()["now_playing"]["transpose"] == 0,
                  "the original key")
        self.assertEqual(self.state()["key"]["key"], "A")
        self.wait_to_hear(440.0)
        folder = Path(stems["vocals"]).parent
        self.wait(lambda: not list(folder.glob("transpose_*")), "cleanup", 5.0)

    def test_playing_before_the_render_is_done_switches_later(self):
        item_id, _stems = self.ready_song()
        real = transpose.shift

        def slow(*args, **kwargs):
            time.sleep(0.4)
            return real(*args, **kwargs)

        self.start_panel()
        with mock.patch("karaokelive.transpose.shift", side_effect=slow):
            self.post({"id": item_id, "semitones": -2})
            self.play(item_id)
            state = self.state()
            self.assertEqual(state["now_playing"]["transpose"], 0)
            self.assertEqual(state["key"]["key"], "A")
            self.wait_to_hear(440.0)
            self.wait(lambda: self.state()["now_playing"]["transpose"] == -2,
                      "the shifted files")
        self.assertEqual(self.state()["key"]["key"], "G")
        self.wait_to_hear(392.0)


class _LongSleeps:
    """The ``time`` module of a computer whose sleeps run long."""

    def __init__(self, factor: float, stall_s: float = 0.0):
        self.factor, self.stall_s = factor, stall_s

    def __getattr__(self, name):
        return getattr(time, name)

    def sleep(self, seconds: float) -> None:
        stall, self.stall_s = self.stall_s, 0.0  # once
        time.sleep(seconds * self.factor + stall)


class PlaybackClockTests(_PanelBase):
    """Demo playback moves with the clock, as a sound device does."""

    def play(self, item_id: str) -> None:
        status, body = _call(self.base, "/api/queue/play", {"id": item_id})
        self.assertEqual(status, 200, body)

    def position(self) -> float:
        return self.state()["now_playing"]["position_s"]

    def next_position(self) -> tuple[float, float]:
        """(position, time) just after the player moves, so neither is old."""
        was = self.position()
        now = self.wait(lambda: (p := self.position()) != was and p,
                        "playback to move", 10.0)
        return now, time.monotonic()

    def assert_keeps_time(self, item_id: str) -> None:
        self.start_panel()
        with mock.patch.object(ui, "time", _LongSleeps(1.5)):
            self.play(item_id)
            first, began = self.next_position()
            time.sleep(2.0)
            last, ended = self.next_position()
        self.assertAlmostEqual(last - first, ended - began, delta=0.3)

    def test_four_stems_keep_time_when_sleeps_run_long(self):
        item_id, _stems = self.ready_song()
        self.assert_keeps_time(item_id)

    def test_a_mix_keeps_time_when_sleeps_run_long(self):
        stems = _make_stems(self.dir / "mix")
        item = self.setlist.add(stems["other"], title="mix")
        self.setlist.set_status(item.id, "ready", instrumental=stems["other"])
        self.assert_keeps_time(item.id)

    def test_a_long_stall_is_not_skipped_over(self):
        item_id, _stems = self.ready_song()
        self.start_panel()
        with mock.patch.object(ui, "time", _LongSleeps(1.0, stall_s=3.0)):
            self.play(item_id)
            first, _when = self.next_position()
        self.assertLess(first, 1.5)  # carries on, without jumping 3 s ahead


class RetargetTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.old = _make_stems(self.dir / "old", 440.0)
        self.new = _make_stems(self.dir / "new", 392.0)
        self.player = StemPlayer(self.old)
        self.addCleanup(self.player.close)
        self.player.set_gain("drums", 0.0)
        self.player.set_gain("vocals", 0.5)

    def _read(self, blocks: int) -> np.ndarray:
        return np.concatenate([self.player.read(512) for _ in range(blocks)])

    def test_swap_keeps_place_and_mix_without_a_click(self):
        before = self._read(200)
        place = self.player.position_s
        self.player.retarget(self.new)
        self.assertEqual(self.player.position_s, place)
        after = self._read(20)
        joined = np.concatenate([before[-2048:], after])[:, 0]
        steepest = np.abs(np.diff(before[:, 0])).max()
        self.assertLess(np.abs(np.diff(joined)).max(), 1.5 * steepest)
        # Past the short fade it is exactly the new files with the same gains.
        expected = audio_io.load(self.new["bass"], SR) * 2.5  # 0 + 0.5 + 1 + 1
        start = len(before)
        np.testing.assert_allclose(after[2048:],
                                   expected[start + 2048:start + len(after)],
                                   atol=2e-4)

    def test_swap_keeps_the_loop(self):
        self.player.set_loop(1.0, 2.0)
        self.player.seek(1.5)
        self._read(5)
        self.player.retarget(self.new)
        for _ in range(300):
            self.player.read(512)
            self.assertTrue(1.0 <= self.player.position_s <= 2.0)

    def test_bad_files_leave_playback_as_it_was(self):
        self._read(10)
        broken = dict(self.new, bass=str(self.dir / "missing.wav"))
        with self.assertRaisesRegex(ValueError, "bass"):
            self.player.retarget(broken)
        got = self._read(10)
        expected = audio_io.load(self.old["bass"], SR) * 2.5
        np.testing.assert_allclose(got, expected[5120:10240], atol=2e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
