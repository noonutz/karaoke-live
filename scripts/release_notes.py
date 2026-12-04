#!/usr/bin/env python3
"""Print the CHANGELOG section of the current version, for the release job.

    python scripts/release_notes.py              # the release notes
    python scripts/release_notes.py --version    # just the version number

Exits non-zero when there is nothing to print, so a release never goes out with
empty notes. Standard library only, and the package is read, not imported.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path


def read_version(root: Path) -> str:
    """``__version__`` as written in ``karaokelive/__init__.py``."""
    source = (root / "karaokelive" / "__init__.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if (isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "__version__"
                        for target in node.targets)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)):
            return node.value.value
    raise ValueError("ไม่พบ __version__ ใน karaokelive/__init__.py")


def release_notes(changelog: str, version: str) -> str:
    """The body under ``## [version]``, up to the next release or the links."""
    heading = re.compile(rf"## \[{re.escape(version)}\](\s|$)")
    body: list[str] = []
    inside = False
    for line in changelog.splitlines():
        if not inside:
            inside = heading.match(line) is not None
        elif line.startswith("## ") or re.match(r"\[[^\]]+\]:\s", line):
            break
        else:
            body.append(line)
    if not inside:
        raise ValueError(f"CHANGELOG.md ไม่มีหัวข้อ ## [{version}]")
    if not any(line.strip() and not line.startswith("#") for line in body):
        raise ValueError(f"หัวข้อ ## [{version}] ใน CHANGELOG.md ยังว่างอยู่")
    return "\n".join(body).strip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="store_true",
                        help="print only the version number")
    parser.add_argument("--root", type=Path,
                        default=Path(__file__).resolve().parents[1],
                        help="project folder (default: the one holding this script)")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    try:
        version = read_version(args.root)
        if args.version:
            text = version + "\n"
        else:
            changelog = (args.root / "CHANGELOG.md").read_text(encoding="utf-8")
            text = release_notes(changelog, version)
    except (OSError, SyntaxError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
