"""The demucs engine needs demucs 4.1 or newer, and says so in Thai.

demucs 4.0.1 has no `demucs.api`, which the engine imports. Neither demucs nor
torch has to be installed: stand-in modules play both parts.

Run: .venv/bin/python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import contextlib
import io
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from karaokelive import audio_io, cli, ui
from karaokelive.engines.demucs_ml import DemucsEngine
from karaokelive.setlist import Setlist

ROOT = Path(__file__).resolve().parents[1]
UPGRADE = 'pip install -U "demucs>=4.1"'
SR = 48000


@contextlib.contextmanager
def installed(**modules):
    """`sys.modules` with these stand-ins; `None` means "not installed"."""
    with mock.patch.dict(sys.modules, modules):
        sys.modules.pop("demucs.api", None)
        yield


def old_demucs():
    """What demucs 4.0.1 looks like: a package without an `api` module."""
    demucs = types.ModuleType("demucs")
    demucs.__path__ = []
    demucs.__version__ = "4.0.1"
    audio = types.ModuleType("torchaudio")
    audio.__path__ = []
    functional = types.ModuleType("torchaudio.functional")
    audio.functional = functional
    return installed(torch=types.ModuleType("torch"), demucs=demucs,
                     torchaudio=audio, **{"torchaudio.functional": functional})


class RequirementTests(unittest.TestCase):
    def test_the_ml_extra_asks_for_a_demucs_that_has_the_api(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        ml = re.search(r"^ml = \[(.*)\]$", text, re.M)[1]
        self.assertIn('"demucs>=4.1"', ml)


class OldDemucsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def run_cli(self, argv: list[str]) -> tuple[int, str]:
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), \
                contextlib.redirect_stdout(io.StringIO()):
            code = cli.main(argv)
        return code, errors.getvalue()

    def test_the_engine_names_the_version_and_the_upgrade_command(self):
        with old_demucs(), self.assertRaises(RuntimeError) as caught:
            DemucsEngine(SR).process(np.zeros((6 * SR, 2), np.float32))
        message = str(caught.exception)
        self.assertIn("4.0.1", message)
        self.assertIn(UPGRADE, message)
        self.assertRegex(message, r"[ก-๙]")

    def test_without_demucs_it_says_what_to_install(self):
        with installed(demucs=None, torch=None), \
                self.assertRaises(RuntimeError) as caught:
            DemucsEngine(SR).process(np.zeros((6 * SR, 2), np.float32))
        self.assertIn('"demucs>=4.1"', str(caught.exception))
        self.assertRegex(str(caught.exception), r"[ก-๙]")

    def test_the_file_command_ends_with_the_advice_and_no_output(self):
        source, target = self.dir / "song.wav", self.dir / "out.wav"
        audio_io.save(str(source), np.zeros((6 * SR, 2), np.float32), SR)
        with old_demucs():
            code, errors = self.run_cli(
                ["file", str(source), str(target), "--engine", "demucs"])
        self.assertEqual(code, 1)
        self.assertIn(UPGRADE, errors)
        self.assertNotIn("Traceback", errors)
        self.assertFalse(target.exists())

    def test_live_stops_before_any_audio_is_opened(self):
        with old_demucs(), mock.patch("karaokelive.cli.LiveRouter") as router:
            code, errors = self.run_cli(
                ["live", "--engine", "demucs", "--capture", "a",
                 "--output", "b"])
        self.assertEqual(code, 1)
        self.assertIn(UPGRADE, errors)
        router.assert_not_called()

    def test_the_panel_shows_the_advice_when_live_starts(self):
        panel = ui.ControlPanel(port=0, demo=False,
                                setlist=Setlist(path=self.dir / "setlist.json"))
        panel._state["engine"] = "demucs"
        with old_demucs(), \
                mock.patch.dict(sys.modules,
                                sounddevice=types.ModuleType("sounddevice")):
            panel.process_loop()
        self.assertIn(UPGRADE, panel.snapshot()["error"] or "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
