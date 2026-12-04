"""One version number, and release notes that are never empty.

Run: .venv/bin/python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import karaokelive
from karaokelive import cli

try:
    import tomllib
except ImportError:  # Python 3.10
    tomllib = None

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "release_notes.py"


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args],
                          capture_output=True, encoding="utf-8", timeout=60)


class VersionTests(unittest.TestCase):
    def test_command_line_reports_the_package_version(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as end:
            cli.main(["--version"])
        self.assertEqual(end.exception.code, 0)
        self.assertEqual(out.getvalue().strip(),
                         f"karaokelive {karaokelive.__version__}")

    @unittest.skipIf(tomllib is None, "tomllib needs Python 3.11")
    def test_the_build_takes_its_version_from_the_package(self):
        config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertNotIn("version", config["project"])
        self.assertIn("version", config["project"]["dynamic"])
        self.assertEqual(config["tool"]["setuptools"]["dynamic"]["version"],
                         {"attr": "karaokelive.__version__"})


class ReleaseNotesTests(unittest.TestCase):
    def project(self, changelog: str | None, version: str = "2.0.0") -> str:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        package = Path(folder.name) / "karaokelive"
        package.mkdir()
        # Importing this would fail: the script must only read it.
        (package / "__init__.py").write_text(
            f'import no_such_module\n__version__ = "{version}"\n', encoding="utf-8")
        if changelog is not None:
            (Path(folder.name) / "CHANGELOG.md").write_text(changelog,
                                                            encoding="utf-8")
        return folder.name

    def test_this_project_is_ready_to_release(self):
        version = _run("--version")
        self.assertEqual((version.returncode, version.stdout),
                         (0, karaokelive.__version__ + "\n"))
        notes = _run()
        self.assertEqual(notes.returncode, 0, notes.stderr)
        self.assertIn("- ", notes.stdout)
        self.assertNotIn("\n## ", notes.stdout)

    def test_only_this_version_is_printed(self):
        root = self.project(
            "# Changelog\n\n## [Unreleased]\n\n- later\n\n"
            "## [2.0.0] - 2030-01-01\n\n### Added\n\n- ของใหม่ → ดีขึ้น\n\n"
            "## [1.0.0]\n\n- old\n\n[2.0.0]: https://example.invalid/2\n")
        result = _run("--root", root)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "### Added\n\n- ของใหม่ → ดีขึ้น\n")

    def test_links_at_the_end_are_left_out(self):
        root = self.project("## [2.0.0]\n\n- one\n\n"
                            "[2.0.0]: https://example.invalid/2\n")
        self.assertEqual(_run("--root", root).stdout, "- one\n")

    def test_nothing_to_say_stops_the_release(self):
        cases = {
            "no changelog": None,
            "no section": "## [1.0.0]\n\n- old\n",
            "look-alike version": "## [2.0.01]\n\n- other\n",
            "empty section": "## [2.0.0]\n\n## [1.0.0]\n\n- old\n",
            "headings only": "## [2.0.0]\n\n### Added\n\n[2.0.0]: https://x.invalid\n",
        }
        for name, changelog in cases.items():
            with self.subTest(case=name):
                result = _run("--root", self.project(changelog))
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertTrue(result.stderr.startswith("error: "), result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
