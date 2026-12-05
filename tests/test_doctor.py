"""``karaokelive doctor``: the runner, the report, and the steps with fake tools.

Run: .venv/bin/python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import contextlib
import io
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from karaokelive import audio_io, cli, doctor
from karaokelive.doctor import (CHECKS, Check, CommandResult, Context, Outcome,
                                render_report, run_checks, run_command)
from karaokelive.setlist import Setlist, default_state_dir

BY_ID = {check.id: check for check in CHECKS}


def _answers(*replies: str):
    queue = list(replies)

    def ask(prompt: str) -> str:
        if not queue:
            raise AssertionError(f"unexpected question: {prompt}")
        return queue.pop(0)

    return ask


def _no_questions(prompt: str) -> str:
    raise AssertionError(f"unexpected question: {prompt}")


class _FakeTools:
    """Stands in for `run_command`; `reply(argv)` gives (exit code, output)."""

    def __init__(self, reply):
        self.reply = reply
        self.calls: list[list[str]] = []
        self.envs: list[dict | None] = []

    def __call__(self, argv, timeout=0, env=None, echo=False):
        argv = list(argv)
        self.calls.append(argv)
        self.envs.append(env)
        code, output = self.reply(argv)
        return CommandResult(" ".join(argv), code, output)


class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def run_one(self, check_id: str, reply=lambda _a: (0, ""),
                system: str = "Darwin", ask=_no_questions,
                **options) -> tuple[Outcome, _FakeTools]:
        tools = _FakeTools(reply)
        ctx = Context(self.dir, system=system, runner=tools, **options)
        [(_check, outcome)] = run_checks([BY_ID[check_id]], ctx, ask)
        return outcome, tools


class RunnerTests(_Base):
    def check(self, run, **flags) -> Check:
        return Check("x", "ขั้นทดสอบ", "คาดหวัง", run, **flags)

    def test_a_broken_step_fails_and_the_next_still_runs(self):
        def boom(_ctx, _ask):
            raise ValueError("พังตรงนี้")

        fine = self.check(lambda _c, _a: Outcome("PASS", "ดี"))
        results = run_checks([self.check(boom), fine], Context(self.dir),
                             _no_questions)
        self.assertEqual([o.status for _c, o in results], ["FAIL", "PASS"])
        self.assertIn("พังตรงนี้", results[0][1].actual)
        self.assertNotIn("Traceback", results[0][1].actual)

    def test_ctrl_c_skips_the_rest(self):
        def interrupted(_ctx, _ask):
            raise KeyboardInterrupt

        never = self.check(lambda _c, _a: self.fail("ran after Ctrl-C"))
        results = run_checks([self.check(interrupted), never],
                             Context(self.dir), _no_questions)
        self.assertEqual([o.status for _c, o in results], ["SKIP", "SKIP"])

    def test_no_keyboard_skips(self):
        def asks(_ctx, ask):
            ask("?")

        def closed(_prompt):
            raise EOFError

        [(_c, outcome)] = run_checks([self.check(asks)], Context(self.dir), closed)
        self.assertEqual(outcome.status, "SKIP")
        self.assertIn("--auto", outcome.actual)

    def test_auto_skips_steps_that_need_a_person(self):
        person = self.check(lambda _c, _a: self.fail("ran"), interactive=True)
        [(_c, outcome)] = run_checks([person], Context(self.dir, auto=True),
                                     _no_questions)
        self.assertEqual(outcome.status, "SKIP")

    def test_ml_steps_run_only_when_asked_for(self):
        ml = self.check(lambda _c, _a: Outcome("PASS", "ดี"), needs_ml=True)
        [(_c, without)] = run_checks([ml], Context(self.dir), _no_questions)
        [(_c, with_ml)] = run_checks([ml], Context(self.dir, with_ml=True),
                                     _no_questions)
        self.assertEqual((without.status, with_ml.status), ("SKIP", "PASS"))
        self.assertIn("--with-ml", without.actual)

    def test_missing_tool_and_timeout_are_results(self):
        missing = run_command(["karaokelive-no-such-tool"])
        self.assertIsNone(missing.exit_code)
        self.assertIn("ไม่พบคำสั่ง", missing.output)
        slow = run_command([sys.executable, "-c", "import time; time.sleep(30)"],
                           timeout=0.5)
        self.assertIsNone(slow.exit_code)
        self.assertIn("เกินเวลา", slow.output)
        done = run_command([sys.executable, "-c", "print('สวัสดี'); raise SystemExit(3)"],
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        self.assertEqual((done.exit_code, done.output.strip()), (3, "สวัสดี"))


class ReportTests(unittest.TestCase):
    def test_each_step_is_written_out_in_full(self):
        output = "\n".join(f"บรรทัด {n}" for n in range(1, 101))
        results = [
            (Check("a", "ขั้นแรก", "ควรผ่าน", None),
             Outcome("FAIL", "ไม่ผ่านเพราะ x", "karaokelive devices", 1, output)),
            (Check("b", "ขั้นสอง", "ฟังแล้วดี", None), Outcome("SKIP", "ข้าม")),
        ]
        text = render_report(results, {"ระบบ": "ตัวอย่าง"})
        for wanted in ("ระบบ: ตัวอย่าง", "ไม่ผ่าน 1", "ข้าม 1", "ขั้นแรก", "ขั้นสอง",
                       "ควรผ่าน", "ไม่ผ่านเพราะ x", "`karaokelive devices`",
                       "exit code: 1", "บรรทัด 100\n", "บรรทัด 71\n"):
            self.assertIn(wanted, text)
        self.assertNotIn("บรรทัด 70\n", text)


class StepTests(_Base):
    def test_devices(self):
        found, tools = self.run_one(
            "devices", lambda _a: (0, "[0] BlackHole 2ch  in=2 out=2"))
        self.assertEqual(found.status, "PASS")
        self.assertEqual(found.command, "karaokelive devices")
        absent, _ = self.run_one("devices", lambda _a: (0, "[0] Speakers"))
        self.assertEqual(absent.status, "FAIL")
        self.assertIn("brew install blackhole-2ch", absent.actual)
        broken, _ = self.run_one("devices", lambda _a: (1, "error: no portaudio"))
        self.assertEqual((broken.status, broken.exit_code), ("FAIL", 1))
        self.assertIn("no portaudio", broken.tail)

    def test_mac_steps_skip_elsewhere(self):
        for check_id in ("homebrew", "devices", "live", "latency", "range",
                         "unplug", "hardware"):
            with self.subTest(check=check_id):
                outcome, tools = self.run_one(check_id, system="Linux")
                self.assertEqual(outcome.status, "SKIP")
                self.assertIn("macOS", outcome.actual)
                self.assertEqual(tools.calls, [])

    def test_missing_package_is_reported_not_installed(self):
        def brew(argv):
            return (0, "portaudio 19.7\n") if argv[-1] == "portaudio" else (1, "")

        outcome, tools = self.run_one("homebrew", brew)
        self.assertEqual(outcome.status, "FAIL")
        self.assertIn("brew install blackhole-2ch", outcome.actual)
        self.assertNotIn("portaudio", outcome.actual)
        self.assertFalse(any("install" in call for call in tools.calls))

    def test_live_asks_for_a_verdict_and_remembers_the_speaker(self):
        tools = _FakeTools(lambda _a: (0, "meters"))
        ctx = Context(self.dir, system="Darwin", runner=tools)
        results = run_checks(
            [BY_ID["live"], BY_ID["latency"]], ctx,
            _answers("", "MacBook Pro Speakers", "y", "", "", "n", "สะท้อน"))
        self.assertEqual([o.status for _c, o in results], ["PASS", "FAIL"])
        self.assertIn("สะท้อน", results[1][1].actual)
        for call in tools.calls:
            self.assertIn("BlackHole 2ch", call)
            self.assertIn("MacBook Pro Speakers", call)

    def test_a_crashed_command_fails_without_asking(self):
        outcome, _ = self.run_one("live", lambda _a: (1, "error: busy"),
                                  ask=_answers("", "Speakers"))
        self.assertEqual(outcome.status, "FAIL")

    def test_unclear_answers_are_not_a_pass(self):
        outcome, _ = self.run_one("hardware", ask=_answers("", "?", "ok", "yes"))
        self.assertEqual(outcome.status, "SKIP")

    def test_recording_the_range_leaves_the_saved_one_alone(self):
        outcome, tools = self.run_one("range", ask=_answers("", "s", ""))
        self.assertEqual(outcome.status, "SKIP")
        home = Path(tools.envs[0]["HOME"])
        self.assertTrue(home.is_relative_to(self.dir.resolve()))


class QueueStepTests(_Base):
    def tools(self, status: str, installed: bool = True):
        def reply(argv):
            if argv[1] == "-c":
                return (0 if installed else 1), ""
            if argv[-2:] == ["queue", "list"]:
                return 0, f"[{status}] doctor-sample (abc) 0:16"
            return 0, "ok"

        return reply

    def test_ready_song_passes_and_failed_one_does_not(self):
        for status, wanted in (("พร้อม", "PASS"), ("ผิดพลาด", "FAIL")):
            with self.subTest(status=status):
                outcome, tools = self.run_one("queue", self.tools(status),
                                              auto=True, with_ml=True)
                self.assertEqual(outcome.status, wanted)
                queued = [(c, e) for c, e in zip(tools.calls, tools.envs)
                          if "queue" in c]
                self.assertEqual([c[c.index("queue") + 1] for c, _e in queued],
                                 ["add", "run", "list"])
                for _call, env in queued:  # never the user's own queue
                    self.assertTrue(Path(env["HOME"]).is_relative_to(
                        self.dir.resolve()))

    def test_without_demucs_it_says_what_to_install(self):
        outcome, tools = self.run_one("queue", self.tools("พร้อม", installed=False),
                                      auto=True, with_ml=True)
        self.assertEqual(outcome.status, "FAIL")
        self.assertIn(".[ml]", outcome.actual)
        self.assertEqual(len(tools.calls), 1)


def _stand_in_panel(case: _Base, log: str = "", state=lambda: None):
    """Patches that let a step "run" the panel without starting one."""
    path = case.dir / "stand-in-server.log"
    path.write_text(log, encoding="utf-8")

    @contextlib.contextmanager
    def panel(_ctx, _name, demo=True):
        yield "http://127.0.0.1:1", None, path

    patches = contextlib.ExitStack()
    patches.enter_context(mock.patch.object(doctor, "_panel", panel))
    patches.enter_context(mock.patch.object(doctor, "_fetch",
                                            return_value="200"))
    patches.enter_context(mock.patch.object(
        doctor, "_panel_state", side_effect=lambda _base: state()))
    return patches


class OwnSongStepTests(_Base):
    def setUp(self):
        super().setUp()
        self.song = self.dir / "my song.wav"
        audio_io.save(self.song, np.zeros((48000, 2), np.float32), 48000, 16)

    def tools(self, mine: str):
        def reply(argv):
            if argv[-3:-1] == ["queue", "add"]:
                return 0, "เพิ่มเข้าคิว: my song (abc12345)"
            if argv[-2:] == ["queue", "list"]:
                return 0, ("[พร้อม] doctor-sample (ffff0000) 0:16\n"
                           f"[{mine}] my song (abc12345) 0:01")
            return 0, "ok"

        return reply

    def test_it_reports_the_time_and_key_and_asks_how_it_sounds(self):
        rows = {"queue": [{"id": "abc12345", "key_label": "A minor"}]}
        with _stand_in_panel(self, state=lambda: rows):
            outcome, tools = self.run_one(
                "own-song", self.tools("พร้อม"), with_ml=True,
                ask=_answers(str(self.song), "", "n", "ร้องยังดัง"))
        self.assertEqual(outcome.status, "FAIL")
        for wanted in ("แยกเพลงยาว 0:01", "A minor", "ร้องยังดัง"):
            self.assertIn(wanted, outcome.actual)
        for call, env in zip(tools.calls, tools.envs):
            if "queue" in call:  # never the user's own queue
                self.assertTrue(Path(env["HOME"]).is_relative_to(
                    self.dir.resolve()))

    def test_another_ready_song_does_not_hide_that_this_one_failed(self):
        outcome, _ = self.run_one("own-song", self.tools("ผิดพลาด"),
                                  with_ml=True, ask=_answers(str(self.song)))
        self.assertEqual(outcome.status, "FAIL")

    def test_no_file_no_separation(self):
        for typed, wanted in (("s", "SKIP"), ("", "SKIP"),
                              (str(self.dir / "nowhere.mp3"), "FAIL")):
            with self.subTest(typed=typed):
                outcome, tools = self.run_one("own-song", with_ml=True,
                                              ask=_answers(typed))
                self.assertEqual(outcome.status, wanted)
                self.assertFalse(any("queue" in c for c in tools.calls))


class UnplugStepTests(_Base):
    def test_the_test_song_is_ready_to_play_without_demucs(self):
        ctx = Context(self.dir, system="Darwin")
        stems = doctor._unplug_stems(self.dir / "unplug", seconds=1.0)
        env = ctx.environment(isolated=True)
        added = ctx.runner([sys.executable, "-c", doctor._ADD_READY_SONG,
                            *stems], timeout=60, env=env)
        self.assertEqual(added.exit_code, 0, added.output)
        with mock.patch.dict(os.environ, env):
            [item] = Setlist(path=default_state_dir() / "setlist.json").items()
        self.assertEqual((item.title, item.status, sorted(item.stems)),
                         ("doctor-unplug", "ready",
                          ["bass", "drums", "other", "vocals"]))

    def unplug(self, after: list[dict], log: str = "") -> Outcome:
        playing = {"now_playing": {"position_s": 1.0}, "error": None}
        states = iter([playing, *after])
        with _stand_in_panel(self, log, state=lambda: next(states)), \
                mock.patch.object(doctor, "_unplug_stems",
                                  return_value=["a", "b", "c", "d"]), \
                mock.patch.object(doctor.time, "sleep"):
            outcome, _ = self.run_one("unplug",
                                      ask=_answers("", "", "", "", "y", ""))
        return outcome

    def test_a_thai_message_and_a_yes_pass(self):
        outcome = self.unplug([{"now_playing": None, "error": None},
                               {"now_playing": None, "error": "เล่นเสียงไม่ได้"}])
        self.assertEqual(outcome.status, "PASS", outcome.actual)
        self.assertIn("แผงแจ้ง: เล่นเสียงไม่ได้", outcome.actual)

    def test_a_panel_stuck_without_a_word_fails_whatever_was_answered(self):
        stuck = {"now_playing": {"position_s": 7.5}, "error": None}
        outcome = self.unplug([stuck, stuck])
        self.assertEqual(outcome.status, "FAIL")
        self.assertIn("ตำแหน่งไม่ขยับ", outcome.actual)

    def test_a_traceback_fails(self):
        moving = [{"now_playing": {"position_s": p}, "error": None}
                  for p in (5.0, 7.0)]
        outcome = self.unplug(moving, log="Traceback (most recent call last):")
        self.assertEqual(outcome.status, "FAIL")
        self.assertIn("traceback", outcome.actual)


class UnreachablePanelTests(_Base):
    def test_the_report_keeps_what_the_server_said(self):
        def tools(argv):
            if argv[-2:] == ["queue", "list"]:
                return 0, "[พร้อม] doctor-sample (abc) 0:16"
            return 0, "ok"

        song = self.dir / "song.wav"
        audio_io.save(song, np.zeros((4800, 2), np.float32), 48000, 16)
        steps = (("obs", {}, _no_questions),
                 ("own-song", {"with_ml": True}, _answers(str(song))))
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))  # `karaokelive ui` cannot have it
            port = taken.getsockname()[1]
            for check_id, options, ask in steps:
                with self.subTest(step=check_id), mock.patch.object(
                        doctor, "_free_port", return_value=port):
                    outcome, _ = self.run_one(check_id, tools, ask=ask, **options)
                    self.assertEqual(outcome.status, "FAIL")
                    self.assertIn(f"--port {port}", outcome.command)
                    self.assertIn("เปิดแผงควบคุมที่พอร์ต", outcome.tail)


class CommandTests(_Base):
    def test_auto_run_on_this_machine(self):
        """The real thing: starts the panel and shifts a test tone."""
        code = cli.main(["doctor", "--auto", "--out", str(self.dir)])
        [folder] = list(self.dir.glob("karaoke-doctor-*"))
        report = (folder / "report.md").read_text(encoding="utf-8")
        self.assertIn("| แผงควบคุมและ overlay เปิดได้ | ผ่าน |", report)
        self.assertIn("| เลื่อนคีย์ (เสียงทดสอบ) | ผ่าน |", report)
        self.assertNotIn("Traceback", report)
        # Only a Mac can fail here (missing packages); elsewhere all is well.
        self.assertEqual(code, 1 if "| ไม่ผ่าน |" in report else 0)
        self.assertEqual(len(list(folder.glob("[0-9][0-9]-*.log"))), len(CHECKS))

    def test_unwritable_out_folder_is_a_thai_error(self):
        blocker = self.dir / "file"
        blocker.write_text("x")
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            self.assertEqual(cli.main(["doctor", "--auto", "--out", str(blocker)]), 2)
        self.assertRegex(errors.getvalue(), r"[ก-๙]")

    def test_devices_and_live_without_audio_support_do_not_crash(self):
        missing = RuntimeError("live mode needs sounddevice")
        for argv in (["devices"], ["live", "--capture", "a", "--output", "b"]):
            errors = io.StringIO()
            with self.subTest(command=argv[0]), \
                    mock.patch("karaokelive.cli.list_devices", side_effect=missing), \
                    mock.patch("karaokelive.realtime._sd", side_effect=missing), \
                    contextlib.redirect_stderr(errors):
                self.assertEqual(cli.main(argv), 1)
            self.assertRegex(errors.getvalue(), r"[ก-๙]")


class PathTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "terminal drag-and-drop escaping")
    def test_dragged_paths_are_understood(self):
        for typed in ("/m/My\\ Song.mp3", "'/m/My Song.mp3'", "/m/My Song.mp3 "):
            with self.subTest(typed=typed):
                self.assertEqual(doctor._ask_song(lambda _p: typed, "?"),
                                 "/m/My Song.mp3")


if __name__ == "__main__":
    unittest.main(verbosity=2)
