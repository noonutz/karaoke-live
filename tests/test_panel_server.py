"""What the v0.2 panel asks of its server: separation progress, short error
reasons, the bundled font, live vocal level, starting gains and the demo queue.

Run: .venv/bin/python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import struct
import tempfile
import threading
import textwrap
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from karaokelive import demo, prerender, ui
from karaokelive.engines.center import CenterCancel
from karaokelive.setlist import Item, Setlist
from karaokelive.ui import ControlPanel
from tests.test_panel_transpose import _call, _make_stems, _PanelBase


def _bar(percent: int, unit: str = "seconds/s") -> bytes:
    """One update of tqdm's bar, as demucs 4.1 draws it (`ncols=120`)."""
    blocks = "█" * (percent // 2)
    return (f"\r{percent:3d}%|{blocks:<50}| {percent * 2.41:.1f}/241.8 "
            f"[00:09<01:25,  2.59{unit}]").encode("utf-8")


#: A stand-in for `python -m demucs.separate`: draws bars on stderr, waits for
#: the test, then writes four stems where demucs would.
FAKE_SEPARATE = textwrap.dedent('''
    import os, sys, time, wave
    from pathlib import Path

    args = sys.argv[1:]
    out, track = Path(args[args.index("-o") + 1]), Path(args[-1]).stem
    model = args[args.index("-n") + 1]
    step = os.environ.get("FAKE_BARS", "0 40")
    for percent in step.split():
        sys.stderr.write("\\r%3s%%|####      | 96.7/241.8 [00:09<00:14, 9.9seconds/s]" % percent)
        sys.stderr.flush()
        time.sleep(0.05)
    gate = os.environ.get("FAKE_GATE")
    while gate and not os.path.exists(gate):
        time.sleep(0.02)
    if os.environ.get("FAKE_FAIL"):
        sys.stderr.write("\\nTraceback (most recent call last):\\n")
        sys.stderr.write("RuntimeError: the real reason\\n")
        sys.exit(1)
    folder = out / model / track
    folder.mkdir(parents=True, exist_ok=True)
    for stem in ("vocals", "drums", "bass", "other"):
        with wave.open(str(folder / (stem + ".wav")), "wb") as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(48000)
            w.writeframes(bytes(4 * 4800))
''')


def _wait(condition, seconds: float = 20.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        found = condition()
        if found:
            return found
        time.sleep(0.02)
    raise AssertionError("condition never became true")


class _FakeDemucs(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        package = self.dir / "fake" / "demucs"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / "separate.py").write_text(FAKE_SEPARATE, encoding="utf-8")
        self.gate = self.dir / "go"
        env = mock.patch.dict(os.environ, {"PYTHONPATH": str(package.parent)})
        env.start()
        self.addCleanup(env.stop)
        self.song = self.dir / "song.mp3"
        self.song.write_bytes(b"not read by the stand-in")


class ProgressBarTests(unittest.TestCase):
    def read(self, *chunks: bytes) -> list:
        seen: list = []
        bar = prerender._Bar(seen.append)
        for chunk in chunks:
            bar.feed(chunk)
        return seen

    def test_reads_the_percentage_demucs_draws(self):
        stream = _bar(0, "seconds/s") + _bar(10) + _bar(10) + _bar(100)
        self.assertEqual(self.read(stream), [0, 10, 100])

    def test_bytes_may_arrive_split_anywhere(self):
        stream = _bar(7) + _bar(63)
        pieces = [stream[i:i + 7] for i in range(0, len(stream), 7)]
        self.assertEqual(self.read(*pieces), [7, 63])

    def test_a_slow_rate_is_still_counted_in_seconds(self):
        self.assertEqual(self.read(_bar(3, "s/seconds")), [3])

    def test_a_model_download_is_not_separation(self):
        download = b"\r 55%|#####     | 44.1M/80.2M [00:03<00:02, 15.0MB/s]\n"
        self.assertEqual(self.read(download), [])

    def test_a_second_bar_ends_the_percentage(self):
        stream = _bar(50) + _bar(100) + b"\n" + _bar(0) + _bar(80)
        self.assertEqual(self.read(stream), [50, 100, None])


class SeparationReportTests(_FakeDemucs):
    def test_reports_while_separating_and_returns_the_stems(self):
        seen: list = []
        with mock.patch.dict(os.environ, {"FAKE_BARS": "0 25 75 100"}):
            stems = prerender.separate_file(
                str(self.song), str(self.dir / "out"), on_progress=seen.append)
        self.assertEqual(seen, [0, 25, 75, 100])
        self.assertEqual(set(stems), set(prerender.STEMS))

    def test_the_error_is_the_traceback_not_the_bars(self):
        with mock.patch.dict(os.environ, {"FAKE_FAIL": "1"}):
            with self.assertRaises(RuntimeError) as caught:
                prerender.separate_file(str(self.song), str(self.dir / "out"),
                                        on_progress=lambda _p: None)
        self.assertIn("the real reason", str(caught.exception))
        self.assertNotIn("seconds/s", str(caught.exception))

    def test_a_timeout_still_ends_the_child(self):
        with mock.patch.dict(os.environ, {"FAKE_GATE": str(self.gate)}):
            began = time.monotonic()
            with self.assertRaises(RuntimeError) as caught:
                prerender.separate_file(
                    str(self.song), str(self.dir / "out"), timeout=1.0,
                    on_progress=lambda _p: None)
        self.assertIn("เกินกำหนด", str(caught.exception))
        self.assertLess(time.monotonic() - began, 15.0)


class PanelProgressTests(_FakeDemucs):
    def setUp(self):
        super().setUp()
        patcher = mock.patch("karaokelive.ui.default_state_dir",
                             return_value=self.dir / "state")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.setlist = Setlist(path=self.dir / "setlist.json")
        self.panel = ControlPanel(port=0, demo=True, setlist=self.setlist)
        self.addCleanup(self.panel.shutdown)
        self.item = self.setlist.add(str(self.song))

    def row(self) -> dict:
        self.panel._sync_queue()
        return self.panel.snapshot()["queue"][0]

    def run_with(self, **env):
        patcher = mock.patch.dict(
            os.environ, {"FAKE_GATE": str(self.gate), **env})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.gate.touch)  # let a waiting child go
        self.panel.api_queue_run()

    def test_a_row_shows_what_demucs_reports(self):
        self.run_with(FAKE_BARS="0 40")
        row = _wait(lambda: (r := self.row())["progress"]
                    and r["progress"]["percent"] == 40 and r)
        self.assertEqual(row["status"], "rendering")
        self.assertGreaterEqual(row["progress"]["elapsed_s"], 0.0)
        self.gate.touch()
        row = _wait(lambda: (r := self.row())["status"] == "ready" and r)
        self.assertIsNone(row["progress"])

    def test_without_a_bar_there_is_time_but_no_percentage(self):
        self.run_with(FAKE_BARS="")
        row = _wait(lambda: (r := self.row())["progress"] and r)
        self.assertIsNone(row["progress"]["percent"])
        self.assertIn("elapsed_s", row["progress"])

    def test_a_row_nobody_is_working_on_claims_no_progress(self):
        self.setlist.set_status(self.item.id, "rendering")
        self.assertIsNone(self.row()["progress"])


class ErrorReasonTests(unittest.TestCase):
    def reason(self, error: str, source: str = __file__) -> str:
        return ui._error_summary(
            Item(id="x", title="t", source=source, status="failed",
                 error=error))

    def test_short_thai_reasons(self):
        self.assertIn("demucs", self.reason(
            "demucs failed (exit 1):\n/usr/bin/python: No module named demucs"))
        self.assertEqual(self.reason("boom", "/no/such/song.mp3"),
                         "หาไฟล์เพลงไม่เจอ")
        self.assertEqual(self.reason("x: Invalid data found when processing"),
                         "เปิดไฟล์เสียงไม่ได้")
        self.assertEqual(self.reason("demucs failed (exit -9):\nexit -9)"),
                         "หน่วยความจำไม่พอ")
        self.assertEqual(self.reason("something else"), "ดูสาเหตุในรายละเอียด")
        for text in ("boom", "x"):
            self.assertRegex(self.reason(text), r"[ก-๙]")

    def test_only_failed_items_have_one(self):
        item = Item(id="x", title="t", source=__file__, status="ready")
        self.assertIsNone(ui._error_summary(item))

    def test_a_long_traceback_keeps_how_it_ends(self):
        long = ("demucs failed (exit 1):\n" + "  File x, line 1\n" * 60
                + "ValueError: the end of the story")
        short = prerender._shorten(long)
        self.assertLessEqual(len(short), 300)
        self.assertTrue(short.startswith("demucs failed (exit 1):"))
        self.assertTrue(short.endswith("the end of the story"))


class PanelEndpointTests(_PanelBase):
    def test_the_bundled_font_and_its_licence_are_served(self):
        self.start_panel()
        for name in ("anuphan-thai.woff2", "anuphan-latin.woff2"):
            with urllib.request.urlopen(f"{self.base}/fonts/{name}",
                                        timeout=10) as res:
                self.assertEqual(res.headers["Content-Type"], "font/woff2")
                self.assertEqual(res.read(4), b"wOF2")
        with urllib.request.urlopen(f"{self.base}/fonts/OFL.txt",
                                    timeout=10) as res:
            self.assertIn("SIL OPEN FONT LICENSE", res.read().decode("utf-8"))

    def test_nothing_else_is_served_from_the_font_folder(self):
        self.start_panel()
        for name in ("../index.html", "..%2Findex.html", "nope.woff2", ""):
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(f"{self.base}/fonts/{name}", timeout=10)
            with caught.exception:
                self.assertEqual(caught.exception.code, 404)

    def test_the_vocal_cut_changes_while_live_sound_runs(self):
        self.start_panel()
        _call(self.base, "/api/start", {})
        status, body = _call(self.base, "/api/live", {"vocal_level": 0.3})
        self.assertEqual((status, body), (200, {"vocal_level": 0.3}))
        state = _call(self.base, "/api/state")[1]
        self.assertTrue(state["running"])
        self.assertEqual(state["vocal_level"], 0.3)

    def test_the_running_engine_gets_the_new_level(self):
        self.start_panel()
        engine = CenterCancel(48000, 0.85)
        self.panel._engine = engine
        self.addCleanup(setattr, self.panel, "_engine", None)
        self.panel.api_live({"vocal_level": 0.2})
        self.assertAlmostEqual(engine.vocal_level, 0.2)

    def test_a_level_outside_the_fader_is_refused(self):
        self.start_panel()
        for body in ({}, {"vocal_level": 2}, {"vocal_level": -0.1},
                     {"vocal_level": "loud"}, {"vocal_level": float("nan")}):
            status, reply = _call(self.base, "/api/live", body)
            self.assertEqual(status, 400, body)
            self.assertRegex(reply["error"], r"[ก-๙]")
        self.assertEqual(_call(self.base, "/api/state")[1]["vocal_level"], 0.85)

    def test_a_song_can_start_without_its_singer(self):
        item_id, _stems = self.ready_song()
        self.start_panel()
        status, body = _call(self.base, "/api/queue/play",
                             {"id": item_id, "vocals": 0})
        self.assertEqual(status, 200)
        self.assertEqual(body["stems"]["vocals"], 0.0)
        self.assertEqual(body["stems"]["drums"], 1.0)
        self.assertEqual(self.panel._player.gains["vocals"], 0.0)

    def test_a_bad_starting_gain_plays_nothing(self):
        item_id, _stems = self.ready_song()
        self.start_panel()
        for bad in (1.5, "x", None):
            status, body = _call(self.base, "/api/queue/play",
                                 {"id": item_id, "vocals": bad})
            self.assertEqual(status, 400, bad)
            self.assertRegex(body["error"], r"[ก-๙]")
        self.assertIsNone(_call(self.base, "/api/state")[1]["now_playing"])

    def test_a_queue_row_says_how_the_song_fits(self):
        self.ready_song(song_low=50.0, song_high=74.0)
        self.start_panel()  # demo profile: A2-C5
        row = _call(self.base, "/api/queue")[1]["items"][0]
        self.assertEqual(row["fit"]["verdict"], "too_high")
        self.assertEqual(row["fit"]["song_notes"], "D3-D5")

    def test_the_fit_of_a_stopped_song_is_forgotten(self):
        item_id, _stems = self.ready_song()
        self.start_panel()
        _call(self.base, "/api/queue/play", {"id": item_id})
        self.assertIsNotNone(_call(self.base, "/api/state")[1]["range_fit"])
        _call(self.base, "/api/queue/stop", {})
        self.assertIsNone(_call(self.base, "/api/state")[1]["range_fit"])

    def test_every_screen_hears_about_the_settings(self):
        self.start_panel()
        with urllib.request.urlopen(self.base + "/api/events",
                                    timeout=10) as res:
            line = res.readline()
        frame = json.loads(line[len(b"data:"):])
        for field in ("vocal_level", "engine", "capture", "output"):
            self.assertIn(field, frame)

    def test_there_are_no_demo_scenes_over_a_real_queue(self):
        self.start_panel()
        status, body = _call(self.base, "/api/demo", {"scene": "empty"})
        self.assertEqual(status, 404)
        self.assertRegex(body["error"], r"[ก-๙]")


class DemoQueueTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.state_dir = Path(self._tmp.name) / "state"
        for target in ("karaokelive.ui.default_state_dir",
                       "karaokelive.setlist.default_state_dir",
                       "karaokelive.range.default_state_dir"):
            patcher = mock.patch(target, return_value=self.state_dir)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.panel = ControlPanel(port=0, demo=True).start_in_background()
        self.addCleanup(self.panel.shutdown)
        self.base = f"http://127.0.0.1:{self.panel.bound_port}"

    def rows(self) -> dict:
        return {r["title"]: r
                for r in _call(self.base, "/api/queue")[1]["items"]}

    def scene(self, name: str):
        status, body = _call(self.base, "/api/demo", {"scene": name})
        self.assertEqual(status, 200, body)
        return body

    def test_it_shows_every_kind_of_row_and_leaves_the_real_queue_alone(self):
        rows = self.rows().values()
        self.assertEqual({r["status"] for r in rows},
                         {"ready", "rendering", "failed", "pending"})
        self.assertIn("rendering", {r["transpose_state"] for r in rows})
        self.assertIsNotNone(
            next(r for r in rows if r["status"] == "rendering")["progress"])
        self.assertFalse(self.state_dir.exists())

    def test_its_folder_goes_with_the_panel(self):
        folder = self.panel._stage.root
        self.assertTrue(folder.is_dir())
        self.panel.shutdown()
        self.assertFalse(folder.exists())

    def test_a_sample_song_plays_its_whole_length_and_changes_key(self):
        row = next(iter(self.rows().values()))
        status, body = _call(self.base, "/api/queue/play",
                             {"id": row["id"], "vocals": 0})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["now_playing"]["duration_s"], 216.0)
        self.panel._player.seek(80.0)
        _wait(lambda: self.rows()[row["title"]]["transpose_state"] == "ready")
        _call(self.base, "/api/queue/transpose",
              {"id": row["id"], "semitones": 1})
        state = _wait(lambda: (s := _call(self.base, "/api/state")[1])
                      ["now_playing"]["transpose"] == 1 and s)
        self.assertGreaterEqual(state["now_playing"]["position_s"], 80.0)

    def test_scenes_without_anything_to_play_through(self):
        for name, mentions in (("no_devices", "เลือกอุปกรณ์"),
                               ("no_library", "pip install sounddevice")):
            self.scene(name)
            devices = _call(self.base, "/api/devices")[1]
            self.assertEqual((devices["input"], devices["output"]), ([], []))
            self.assertEqual("error" in devices, name == "no_library")
            status, body = _call(self.base, "/api/start", {})
            self.assertEqual(status, 400)
            self.assertIn(mentions, body["error"])

    def test_empty_error_and_back(self):
        self.assertEqual(self.scene("empty")["queue"], [])
        self.assertTrue(self.scene("error")["error"])
        state = self.scene("songs")
        self.assertIsNone(state["error"])
        self.assertEqual(len(state["queue"]), 6)
        self.assertTrue(_call(self.base, "/api/devices")[1]["input"])
        status, _body = _call(self.base, "/api/demo", {"scene": "nope"})
        self.assertEqual(status, 400)

    def test_separating_is_pretended_to_the_end(self):
        with mock.patch.object(demo, "_PERCENT_PER_S", 400.0):
            _call(self.base, "/api/queue/run", {})
            rows = _wait(lambda: (r := self.rows())
                         and r["แมวส้มบนรั้วบ้านเช่า"]["status"] == "ready" and r)
        self.assertEqual(rows["จดหมายจากตลาดน้ำ"]["status"], "ready")
        self.assertFalse(self.state_dir.exists())

class HungUpTests(_PanelBase):
    """A browser that drops the connection is not an error worth printing."""

    def test_a_connection_reset_mid_request_prints_nothing(self):
        self.start_panel()
        server = self.panel._server
        finished = threading.Event()
        close = server.shutdown_request

        def noted(request):
            close(request)
            finished.set()

        said = io.StringIO()
        with mock.patch.object(server, "shutdown_request", side_effect=noted), \
                contextlib.redirect_stderr(said):
            client = socket.create_connection(
                ("127.0.0.1", self.panel.bound_port), timeout=10)
            client.sendall(b"GET /api/state HTTP/1.1\r\n")
            time.sleep(0.2)  # let the server get to waiting for the rest
            client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                              struct.pack("ii", 1, 0))
            client.close()  # with a reset, not a goodbye
            self.assertTrue(finished.wait(10))
        self.assertEqual(said.getvalue(), "")

    def test_only_hang_ups_are_kept_quiet(self):
        self.start_panel()
        for error, quiet in ((ConnectionResetError(), True),
                             (BrokenPipeError(), True),
                             (RuntimeError("a real fault"), False),
                             (PermissionError("another"), False)):
            said = io.StringIO()
            with self.subTest(error), contextlib.redirect_stderr(said):
                try:
                    raise error
                except Exception:
                    self.panel._server.handle_error(None, ("127.0.0.1", 1))
                if quiet:
                    self.assertEqual(said.getvalue(), "")
                else:
                    self.assertIn("Traceback", said.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
