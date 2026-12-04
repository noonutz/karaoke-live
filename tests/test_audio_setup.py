"""When the audio library is missing, say what to run on this system.

`import sounddevice` is made to fail the two ways it does in real life, so no
audio library or device is needed.

Run: .venv/bin/python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import builtins
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from karaokelive import cli, realtime, ui
from karaokelive.setlist import Setlist
from tests.test_panel_transpose import _make_stems

ADVICE = {"linux": "sudo apt install libportaudio2",
          "darwin": "brew install portaudio",
          "win32": "pip install --force-reinstall sounddevice"}
NO_PORTAUDIO = OSError("PortAudio library not found")
NO_PACKAGE = ModuleNotFoundError("No module named 'sounddevice'",
                                 name="sounddevice")


@contextlib.contextmanager
def sounddevice_fails(error: Exception, platform: str):
    real = builtins.__import__

    def fake(name, *args, **kwargs):
        if name == "sounddevice":
            raise error
        return real(name, *args, **kwargs)

    with mock.patch.object(builtins, "__import__", fake), \
            mock.patch.object(sys, "platform", platform):
        yield


class MessageTests(unittest.TestCase):
    def advice(self, error: Exception, platform: str) -> str:
        with sounddevice_fails(error, platform), \
                self.assertRaises(RuntimeError) as caught:
            realtime.list_devices()
        return str(caught.exception)

    def test_missing_portaudio_names_the_command_for_this_system(self):
        for platform, command in ADVICE.items():
            with self.subTest(platform=platform):
                message = self.advice(NO_PORTAUDIO, platform)
                self.assertIn(command, message)
                self.assertRegex(message, r"[ก-๙]")
                for other in set(ADVICE.values()) - {command}:
                    self.assertNotIn(other, message)

    def test_missing_package_says_to_install_it_and_portaudio(self):
        for platform in ADVICE:
            with self.subTest(platform=platform):
                message = self.advice(NO_PACKAGE, platform)
                self.assertIn("pip install sounddevice", message)
                if platform != "win32":  # its wheel carries PortAudio
                    self.assertIn(ADVICE[platform], message)

    def test_range_record_gives_the_advice_and_the_other_way(self):
        errors = io.StringIO()
        with sounddevice_fails(NO_PORTAUDIO, "linux"), \
                contextlib.redirect_stderr(errors):
            self.assertEqual(cli.main(["range", "--record", "1"]), 1)
        self.assertIn(ADVICE["linux"], errors.getvalue())
        self.assertIn("--from-file", errors.getvalue())


class PanelTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        patcher = mock.patch("karaokelive.range.default_state_dir",
                             return_value=self.dir / "state")
        patcher.start()
        self.addCleanup(patcher.stop)
        broken = sounddevice_fails(NO_PORTAUDIO, "linux")
        broken.__enter__()
        self.addCleanup(broken.__exit__, None, None, None)
        self.setlist = Setlist(path=self.dir / "setlist.json")
        self.panel = ui.ControlPanel(port=0, demo=False, setlist=self.setlist)

    def test_the_device_list_says_why_it_is_empty(self):
        lists = self.panel.device_lists()
        self.assertEqual((lists["input"], lists["output"]), ([], []))
        self.assertIn(ADVICE["linux"], lists["error"])

    def test_start_without_a_chosen_device_gives_the_advice(self):
        status, body = self.panel.api_start()
        self.assertEqual(status, 400)
        self.assertIn(ADVICE["linux"], body["error"])

    def test_start_with_saved_device_names_gives_the_advice(self):
        self.panel.api_config({"capture": "a", "output": "b"})
        status, body = self.panel.api_start()
        self.assertEqual(status, 400)
        self.assertIn(ADVICE["linux"], body["error"])

    def test_playing_a_queued_song_gives_the_advice(self):
        stems = _make_stems(self.dir / "song", seconds=1.0)
        item = self.setlist.add(stems["vocals"], title="song")
        self.setlist.set_status(item.id, "ready", stems=stems)
        status, body = self.panel.api_queue_play({"id": item.id})
        self.assertEqual(status, 400)
        self.assertIn(ADVICE["linux"], body["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
