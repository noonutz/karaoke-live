"""Stopping karaoke-live while demucs separates: nothing of it is left running.

Run: .venv/bin/python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np

from karaokelive import audio_io, cli, doctor
from karaokelive.setlist import Setlist, default_state_dir

ROOT = Path(__file__).resolve().parents[1]

#: A demucs that never finishes and has a helper process of its own. It writes
#: both process ids to the file named in FAKE_PIDS.
FAKE_STUCK_SEPARATE = """
import os, subprocess, sys, time

helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
path = os.environ["FAKE_PIDS"]
with open(path + ".part", "w") as handle:
    handle.write("%d %d" % (os.getpid(), helper.pid))
os.replace(path + ".part", path)
time.sleep(120)
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # on Linux, a process nobody has reaped yet is dead all the same
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return True
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


@unittest.skipUnless(os.name == "posix", "sends POSIX signals")
class StopDuringSeparationTests(unittest.TestCase):
    """The real commands, signalled while a stand-in demucs is stuck."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        package = self.dir / "fake" / "demucs"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / "separate.py").write_text(FAKE_STUCK_SEPARATE)
        self.pids = self.dir / "pids"
        self.log = self.dir / "output.log"
        self.env = dict(
            os.environ, HOME=str(self.dir),
            XDG_DATA_HOME=str(self.dir / "share"), FAKE_PIDS=str(self.pids),
            PYTHONPATH=os.pathsep.join([str(package.parent), str(ROOT)]),
            PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        self.song = self.dir / "song.wav"
        audio_io.save(self.song, np.zeros((4800, 2), np.float32), 48000, 16)
        with mock.patch.dict(os.environ, self.env):
            self.queue = Setlist(path=default_state_dir() / "setlist.json")
        self.item = self.queue.add(str(self.song))

    def start(self, *args: str) -> subprocess.Popen:
        def listen_to_signals():  # whatever the test runner itself ignores
            for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(number, signal.SIG_DFL)

        self.pids.unlink(missing_ok=True)
        with self.log.open("wb") as sink:  # a pipe would stay open in orphans
            process = subprocess.Popen(
                [sys.executable, "-m", "karaokelive", *args], cwd=self.dir,
                env=self.env, stdin=subprocess.DEVNULL, stdout=sink,
                stderr=subprocess.STDOUT, start_new_session=True,
                preexec_fn=listen_to_signals)
        self.addCleanup(self.end, process)
        return process

    def end(self, process: subprocess.Popen) -> None:
        if process.poll() is None:
            process.kill()
            process.wait()

    def demucs_pids(self, process: subprocess.Popen) -> list[int]:
        deadline = time.monotonic() + 60
        while not self.pids.exists():
            self.assertIsNone(process.poll(), self.log.read_text("utf-8"))
            self.assertLess(time.monotonic(), deadline, "demucs never started")
            time.sleep(0.02)
        found = [int(word) for word in self.pids.read_text().split()]
        for pid in found:
            self.addCleanup(self.kill_leftover, pid)
        return found

    def kill_leftover(self, pid: int) -> None:
        if _alive(pid):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)

    def stop_and_check(self, process: subprocess.Popen, number: int,
                       terminal: bool) -> str:
        """Signal the command (or, like a terminal, its whole group)."""
        pids = self.demucs_pids(process)
        began = time.monotonic()
        (os.killpg if terminal else os.kill)(process.pid, number)
        process.wait(timeout=30)
        self.assertLess(time.monotonic() - began, 8.0)
        deadline = time.monotonic() + 3
        while any(map(_alive, pids)) and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual([p for p in pids if _alive(p)], [], "left running")
        said = self.log.read_text("utf-8")
        self.assertNotIn("Traceback", said)
        return said

    SIGNALS = (("kill", signal.SIGTERM, False),
               ("Ctrl-C", signal.SIGINT, True),
               ("SIGINT to the program only", signal.SIGINT, False),
               ("terminal closed", getattr(signal, "SIGHUP", 0), True))

    def test_queue_run(self):
        for name, number, terminal in self.SIGNALS:
            with self.subTest(name):
                process = self.start("queue", "run")
                said = self.stop_and_check(process, number, terminal)
                self.assertIn("หยุดแล้ว", said)
                self.queue.load()
                self.assertEqual(self.queue.get(self.item.id).status,
                                 "rendering")  # done again next time

    def test_prerender(self):
        for name, number, terminal in self.SIGNALS:
            with self.subTest(name):
                process = self.start("prerender", str(self.song),
                                     str(self.dir / "stems"))
                said = self.stop_and_check(process, number, terminal)
                self.assertEqual(process.returncode, 130, said)
                self.assertIn("ยกเลิกแล้ว", said)

    def test_the_panel(self):
        for name, number, terminal in self.SIGNALS:
            with self.subTest(name):
                with socket.socket() as probe:
                    probe.bind(("127.0.0.1", 0))
                    port = probe.getsockname()[1]
                process = self.start("ui", "--port", str(port))
                self.ask_to_separate(process, port)
                said = self.stop_and_check(process, number, terminal)
                self.assertIn("หยุดแผงควบคุมแล้ว", said)

    def ask_to_separate(self, process: subprocess.Popen, port: int) -> None:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/queue/run", data=b"{}",
            headers={"Content-Type": "application/json"})
        deadline = time.monotonic() + 60
        while True:
            try:
                with opener.open(request, timeout=10) as response:
                    json.load(response)
                    return
            except OSError:
                self.assertIsNone(process.poll(), self.log.read_text("utf-8"))
                self.assertLess(time.monotonic(), deadline, "no panel")
                time.sleep(0.1)


@unittest.skipUnless(os.name == "posix", "sends POSIX signals")
class WaysOutTests(unittest.TestCase):
    def test_a_forced_exit_takes_demucs_with_it(self):
        before = signal.getsignal(signal.SIGINT)
        self.addCleanup(signal.signal, signal.SIGINT, before)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        order: list[str] = []
        with mock.patch.object(cli, "_FORCE_STOP_S", 0.0), \
                mock.patch.object(cli, "kill_separations",
                                  side_effect=lambda: order.append("demucs")), \
                mock.patch.object(cli.os, "_exit",
                                  side_effect=lambda c: order.append(f"{c}")):
            with cli._stoppable():
                try:
                    signal.raise_signal(signal.SIGINT)
                    time.sleep(1)
                except KeyboardInterrupt:
                    signal.raise_signal(signal.SIGINT)
                    time.sleep(0.05)
        self.assertEqual(order, ["demucs", "130"])

    def test_doctor_asks_a_command_to_stop_before_killing_it(self):
        """`karaokelive` can only take demucs down if it is not killed first."""
        with tempfile.TemporaryDirectory() as tmp:
            said = Path(tmp) / "asked"
            child = (
                "import signal, sys, time, pathlib\n"
                "def bye(*_):\n"
                f"    pathlib.Path({str(said)!r}).write_text('asked')\n"
                "    sys.exit(0)\n"
                "signal.signal(signal.SIGTERM, bye)\n"
                "print('up', flush=True)\n"
                "time.sleep(60)\n")
            command = [sys.executable, "-c", child]
            with self.subTest("it takes too long"):
                result = doctor.run_command(command, timeout=3.0)
                self.assertIsNone(result.exit_code)
                self.assertTrue(said.exists())
            said.unlink(missing_ok=True)
            with self.subTest("the tester presses Ctrl-C"):
                with mock.patch("builtins.print",
                                side_effect=KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        doctor.run_command(command, timeout=60, echo=True)
                self.assertTrue(said.exists())

    def test_doctor_still_kills_a_command_that_will_not_stop(self):
        child = ("import signal, time\n"
                 "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                 "time.sleep(60)\n")
        began = time.monotonic()
        with mock.patch.object(doctor, "_STOP_WAIT_S", 0.5):
            result = doctor.run_command([sys.executable, "-c", child],
                                        timeout=1.0)
        self.assertIsNone(result.exit_code)
        self.assertLess(time.monotonic() - began, 10.0)


if __name__ == "__main__":
    unittest.main()
