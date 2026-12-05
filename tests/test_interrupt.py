"""Stopping the program while it works: no traceback, no half-written files.

Run: .venv/bin/python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import contextlib
import io
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from karaokelive import audio_io, cli, transpose
from karaokelive.prerender import PrerenderWorker
from karaokelive.setlist import Setlist, default_state_dir
from karaokelive.stem_player import STEMS
from karaokelive.ui import ControlPanel

ROOT = Path(__file__).resolve().parents[1]
SR = 48000
#: Long enough that a shift is still under way when the test interrupts it.
LONG_S = 60.0
HOUR = 3600.0


def _tone(seconds: float) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    mono = (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    return np.stack([mono, mono], axis=1)


def _make_stems(folder: Path, seconds: float = 2.0) -> dict[str, str]:
    folder.mkdir(parents=True, exist_ok=True)
    data = _tone(seconds)
    paths = {}
    for stem in STEMS:
        paths[stem] = str(folder / f"{stem}.wav")
        audio_io.save(paths[stem], data, SR, bits=16)
    return paths


def _shift_folders(stems: dict) -> list[str]:
    """Finished and half-written shift folders next to the stems."""
    return sorted(p.name for p in Path(stems["vocals"]).parent.iterdir()
                  if p.is_dir())


def _work_folder(folder: Path, name: str, age_s: float,
                 extra: str | None = None) -> Path:
    """A half-written shift folder last touched `age_s` ago."""
    work = folder / name
    work.mkdir()
    files = [work / "vocals.wav"] + ([work / extra] if extra else [])
    for path in files:
        path.write_bytes(b"half")
    then = time.time() - age_s
    for path in (*files, work):
        os.utime(path, (then, then))
    return work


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

    def ready_song(self, seconds: float = 2.0,
                   shift: int = 0) -> tuple[str, dict]:
        stems = _make_stems(self.dir / "song", seconds)
        item = self.setlist.add(stems["vocals"], title="song")
        self.setlist.set_status(item.id, "ready", stems=stems)
        if shift:
            self.setlist.set_transpose(item.id, shift)
        return item.id, stems

    def panel(self) -> ControlPanel:
        panel = ControlPanel(port=0, demo=True, setlist=self.setlist)
        self.addCleanup(panel.shutdown)
        return panel.start_in_background()

    def wait(self, condition, what: str, timeout: float = 60.0):
        end = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > end:
                self.fail(f"timed out waiting for {what}")
            time.sleep(0.02)

    def wait_rendering(self, stems: dict):
        self.wait(lambda: any(n.endswith(".tmp") for n in _shift_folders(stems)),
                  "a render to start")


class CancelTests(_Base):
    def test_a_cancelled_shift_stops_promptly(self):
        cancel = threading.Event()
        asked: list[float] = []

        def ask():
            asked.append(time.monotonic())
            cancel.set()

        audio = _tone(180.0)  # several seconds of work
        timer = threading.Timer(0.4, ask)
        timer.start()
        self.addCleanup(timer.cancel)
        with self.assertRaises(transpose.ShiftCancelled):
            transpose.shift(audio, SR, -2, cancel=cancel)
        self.assertLess(time.monotonic() - asked[0], 1.5)

    def test_cancelled_stems_leave_nothing_behind(self):
        stems = _make_stems(self.dir / "song")
        cancel = threading.Event()
        real = audio_io.save

        def save_then_cancel(*args, **kwargs):
            real(*args, **kwargs)
            cancel.set()

        with mock.patch.object(transpose.audio_io, "save",
                               side_effect=save_then_cancel):
            with self.assertRaises(transpose.ShiftCancelled):
                transpose.shift_stems(stems, -2, cancel=cancel)
        self.assertEqual(_shift_folders(stems), [])
        transpose.shift_stems(stems, -2)  # and it can be done again
        self.assertEqual(_shift_folders(stems), ["transpose_-2"])


class LeftoverTests(_Base):
    def test_old_half_written_folders_are_removed(self):
        stems = _make_stems(self.dir / "song")
        folder = Path(stems["vocals"]).parent
        _work_folder(folder, ".transpose_-2.dead_1.tmp", 2 * HOUR)
        _work_folder(folder, ".transpose_+5.busy.tmp", 60.0)
        _work_folder(folder, ".transpose_+3.mine.tmp", 2 * HOUR, "notes.txt")
        _work_folder(folder, ".something-else.tmp", 2 * HOUR)
        transpose.shift_stems(stems, -2)
        self.assertEqual(_shift_folders(stems), [
            ".something-else.tmp", ".transpose_+3.mine.tmp",
            ".transpose_+5.busy.tmp", "transpose_-2"])
        self.assertTrue((folder / ".transpose_+3.mine.tmp" / "notes.txt").exists())

    def test_tidying_up_a_song_removes_them_too(self):
        stems = _make_stems(self.dir / "song")
        _work_folder(Path(stems["vocals"]).parent, ".transpose_-2.dead.tmp",
                     2 * HOUR)
        transpose.prune_shifts(stems, keep=set())
        self.assertEqual(_shift_folders(stems), [])

    def test_the_panel_removes_them_when_it_starts(self):
        _item_id, stems = self.ready_song()  # in its own key: nothing to render
        _work_folder(Path(stems["vocals"]).parent, ".transpose_-2.dead.tmp",
                     2 * HOUR)
        self.panel()
        self.assertEqual(_shift_folders(stems), [])


class PanelStopTests(_Base):
    def test_closing_mid_render_is_quick_clean_and_resumed(self):
        _item_id, stems = self.ready_song(LONG_S, shift=-2)
        panel = self.panel()
        self.wait_rendering(stems)
        began = time.monotonic()
        panel.shutdown()
        self.assertLess(time.monotonic() - began, 3.0)
        self.assertEqual(_shift_folders(stems), [])
        self.panel()
        self.wait(lambda: transpose.shifted_stem_paths(stems, -2),
                  "the next start to finish the shift")
        self.assertEqual(_shift_folders(stems), ["transpose_-2"])

    def test_closing_does_not_hang_on_a_render_that_will_not_stop(self):
        self.ready_song(shift=-2)
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def stuck(_stems, _semitones, cancel=None):
            started.set()
            release.wait(30)
            raise RuntimeError("released")

        with mock.patch.object(transpose, "shift_stems", side_effect=stuck):
            panel = self.panel()
            self.assertTrue(started.wait(10))
            began = time.monotonic()
            panel.shutdown()
            self.assertLess(time.monotonic() - began, 4.0)

    def test_nothing_new_is_rendered_after_closing(self):
        item_id, stems = self.ready_song()
        panel = self.panel()
        panel.shutdown()
        status, _body = panel.api_queue_transpose({"id": item_id, "semitones": 2})
        self.assertEqual(status, 200)  # the wish is saved for next time
        time.sleep(0.5)
        self.assertEqual(_shift_folders(stems), [])

    def test_removing_a_song_stops_its_render(self):
        item_id, stems = self.ready_song(LONG_S, shift=-2)
        panel = self.panel()
        self.wait_rendering(stems)
        panel.api_queue_remove({"id": item_id})
        self.wait(lambda: not _shift_folders(stems), "the render to be dropped",
                  3.0)
        time.sleep(0.5)
        self.assertEqual(_shift_folders(stems), [])

    def test_a_render_that_finishes_after_removal_is_deleted(self):
        item_id, stems = self.ready_song(shift=-2)
        real = transpose.shift_stems
        started, go, published = (threading.Event(), threading.Event(),
                                  threading.Event())

        def too_late(wanted, semitones, cancel=None):
            started.set()
            go.wait(30)
            result = real(wanted, semitones)  # past the point of stopping
            published.set()
            return result

        with mock.patch.object(transpose, "shift_stems", side_effect=too_late):
            panel = self.panel()
            self.assertTrue(started.wait(10))
            panel.api_queue_remove({"id": item_id})
            go.set()
            self.assertTrue(published.wait(30))
            self.wait(lambda: not _shift_folders(stems), "the cleanup", 5.0)


class QueueWorkerStopTests(_Base):
    def worker(self, separator) -> PrerenderWorker:
        worker = PrerenderWorker(self.setlist, self.dir / "out",
                                 separator=separator, poll_s=0.02)
        self.addCleanup(worker.stop)
        worker.start()
        return worker

    def test_stopping_mid_shift_keeps_the_song_and_the_wish(self):
        stems = _make_stems(self.dir / "song", LONG_S)
        item = self.setlist.add(stems["vocals"], title="song", transpose=-2)
        worker = self.worker(lambda _s, _o: dict(stems))
        self.wait_rendering(stems)
        with self.assertNoLogs("karaokelive.prerender"):
            worker.stop(timeout=5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(_shift_folders(stems), [])
        done = self.setlist.get(item.id)
        self.assertEqual((done.status, done.transpose), ("ready", -2))

    def test_an_interrupted_separation_is_not_a_failure(self):
        item = self.setlist.add(_make_stems(self.dir / "song")["vocals"])
        failing = threading.Event()

        def interrupted(_source, _out):
            # In a terminal, Ctrl-C can kill the separator before we hear of it.
            failing.set()
            raise RuntimeError("demucs exited with -2")

        worker = self.worker(interrupted)
        self.assertTrue(failing.wait(10))
        time.sleep(0.1)
        worker.stop(timeout=5)
        self.assertEqual(self.setlist.get(item.id).status, "rendering")


class CommandStopTests(unittest.TestCase):
    def test_ctrl_c_in_any_command_is_a_short_thai_line(self):
        errors = io.StringIO()
        with mock.patch.object(cli.audio_io, "probe",
                               side_effect=KeyboardInterrupt), \
                contextlib.redirect_stderr(errors):
            self.assertEqual(cli.main(["key", "song.wav"]), 130)
        self.assertRegex(errors.getvalue().strip(), r"^[ก-๙]+$")

    def test_repeats_do_not_interrupt_the_cleanup(self):
        before = signal.getsignal(signal.SIGINT)
        self.addCleanup(signal.signal, signal.SIGINT, before)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        cleaned = False
        with cli._stoppable():
            try:
                signal.raise_signal(signal.SIGINT)
                time.sleep(1)
                self.fail("the first Ctrl-C did nothing")
            except KeyboardInterrupt:
                signal.raise_signal(signal.SIGINT)
                time.sleep(0.05)
                cleaned = True
        self.assertTrue(cleaned)

    def test_the_demo_panel_promises_no_next_time(self):
        """Its invented queue is thrown away, so nothing is picked up later."""
        for demo, promised in ((True, False), (False, True)):
            args = cli.build_parser().parse_args(
                ["ui"] + (["--demo"] if demo else []))
            said = io.StringIO()
            with self.subTest(demo=demo), \
                    mock.patch("karaokelive.ui.ControlPanel") as made, \
                    contextlib.redirect_stdout(said):
                made.return_value.serve_forever.side_effect = KeyboardInterrupt
                made.return_value.rendering_shifts = True
                self.assertEqual(cli.cmd_ui(args), 0)
                self.assertIn("ยกเลิกการเลื่อนคีย์ที่ยังไม่เสร็จ", said.getvalue())
                self.assertEqual("ครั้งหน้า" in said.getvalue(), promised,
                                 said.getvalue())

    def test_handlers_are_put_back_when_nothing_stopped(self):
        before = signal.getsignal(signal.SIGINT)
        with cli._stoppable():
            pass
        self.assertIs(signal.getsignal(signal.SIGINT), before)


@unittest.skipUnless(os.name == "posix", "sends POSIX signals")
class ProcessStopTests(unittest.TestCase):
    """The real ``karaokelive ui``, signalled while it shifts a song."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.env = dict(os.environ, HOME=str(self.dir),
                        XDG_DATA_HOME=str(self.dir / "share"),
                        PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1",
                        PYTHONIOENCODING="utf-8")

    def start(self, port: int) -> subprocess.Popen:
        def listen_to_signals():  # whatever the test runner itself ignores
            for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(number, signal.SIG_DFL)

        process = subprocess.Popen(
            [sys.executable, "-m", "karaokelive", "ui", "--port", str(port)],
            cwd=ROOT, env=self.env, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, encoding="utf-8",
            start_new_session=True, preexec_fn=listen_to_signals)
        self.addCleanup(self.end, process)
        return process

    def end(self, process: subprocess.Popen) -> None:
        if process.poll() is None:
            process.kill()
        process.communicate()

    def test_interrupt_kill_and_closed_terminal(self):
        stems = _make_stems(self.dir / "song", LONG_S)
        with mock.patch.dict(os.environ, self.env):
            queue = Setlist(path=default_state_dir() / "setlist.json")
        item = queue.add(stems["vocals"], title="song")
        queue.set_status(item.id, "ready", stems=stems)
        queue.set_transpose(item.id, -2)
        # (name, signal, whole process group as a terminal does, times)
        cases = (("Ctrl-C pressed repeatedly", signal.SIGINT, True, 4),
                 ("kill", signal.SIGTERM, False, 1),
                 ("terminal closed", signal.SIGHUP, True, 1))
        for name, number, group, times in cases:
            with self.subTest(name):
                with socket.socket() as probe:
                    probe.bind(("127.0.0.1", 0))
                    port = probe.getsockname()[1]
                process = self.start(port)
                end = time.monotonic() + 60
                while not any(n.endswith(".tmp") for n in _shift_folders(stems)):
                    self.assertLess(time.monotonic(), end, "no render started")
                    self.assertIsNone(process.poll())
                    time.sleep(0.02)
                began = time.monotonic()
                for _ in range(times):
                    if process.poll() is None:
                        try:
                            (os.killpg if group else os.kill)(process.pid, number)
                        except PermissionError:
                            # macOS refuses to signal a group whose members
                            # have all exited but are not reaped yet.
                            if process.poll() is None:
                                raise
                    time.sleep(0.01)
                out, err = process.communicate(timeout=30)
                self.assertLess(time.monotonic() - began, 5.0)
                self.assertIn("กำลังหยุดแผงควบคุม", out)
                self.assertIn("หยุดแผงควบคุมแล้ว", out)
                self.assertNotIn("Traceback", err)
                self.assertEqual(_shift_folders(stems), [])

    def test_a_busy_port_is_a_thai_error(self):
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))
            taken.listen()
            process = self.start(taken.getsockname()[1])
            _out, err = process.communicate(timeout=60)
        self.assertEqual(process.returncode, 1)
        self.assertIn("เปิดแผงควบคุมที่พอร์ต", err)
        self.assertNotIn("Traceback", err)


if __name__ == "__main__":
    unittest.main(verbosity=2)
