"""Setlist: the persistent pre-render queue (stdlib + numpy only).

A `Setlist` is a small JSON file listing sources waiting for offline vocal
separation, plus the ones already rendered. One `threading.Lock` guards every
mutation, writes go through a temp file + `os.replace` so a crash never leaves
a half-written file, and reads hand out copies so callers cannot mutate the
stored state by accident.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.parse
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from . import audio_io
from .transpose import CLI_RANGE, check_semitones

#: Allowed `Item.status` values.
STATUSES = ("pending", "rendering", "ready", "failed")
#: Longest title or artist a song can be given.
MAX_NAME_CHARS = 200

_URL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def default_state_dir() -> Path:
    """Per-OS directory for karaokelive state (queue file, stems, ...)."""
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home())
        return Path(base) / "karaokelive"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "karaokelive"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "karaokelive"


def _is_url(source: str) -> bool:
    return bool(_URL_RE.match(source))


def _normalize_source(source: str) -> str:
    """Local paths become absolute; URLs are stored exactly as given."""
    if not source:
        raise ValueError("empty source")
    if _is_url(source):
        return source
    return os.path.abspath(os.path.expanduser(source))


def _default_title(source: str) -> str:
    if _is_url(source):
        name = Path(urllib.parse.urlsplit(source).path).stem
    else:
        name = Path(source).stem
    return name or source


def _clean_name(value: object) -> str:
    """`value` as one line of text fit to show; a Thai `ValueError` if unfit."""
    if not isinstance(value, str):
        raise ValueError("ชื่อเพลงและศิลปินต้องเป็นข้อความ")
    kept = "".join(c for c in value
                   if c.isspace() or unicodedata.category(c) != "Cc")
    name = " ".join(kept.split())
    if len(name) > MAX_NAME_CHARS:
        raise ValueError(f"ชื่อยาวเกินไป (สูงสุด {MAX_NAME_CHARS} ตัวอักษร)")
    try:
        name.encode("utf-8")  # half of a surrogate pair cannot be saved
    except UnicodeEncodeError as exc:
        raise ValueError("ชื่อมีอักขระที่บันทึกไม่ได้") from exc
    return name


def _stable_id(source: str) -> str:
    """8 hex chars derived from the source, so the id survives re-adds."""
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:8]


def _copy_item(item: Item) -> Item:
    """A copy safe to hand out: the `stems` dict is copied too."""
    return replace(item,
                   stems=dict(item.stems) if item.stems is not None else None)


@dataclass
class Item:
    """One queued source."""
    id: str  # 8-char hex, stable for a given source
    title: str
    source: str  # absolute path, or a URL exactly as given
    status: str = "pending"  # one of STATUSES
    instrumental: str | None = None  # rendered output path, once ready
    stems: dict[str, str] | None = None  # 4-stem paths, once ready
    bpm: float | None = None  # probed tempo, once rendered
    error: str | None = None  # failure reason, once failed
    added_at: float = field(default_factory=time.time)
    duration_s: float | None = None  # probed at add time, None when unknown
    transpose: int = 0  # wanted key shift; changed by `Setlist.set_transpose`
    auto_fit: bool = False  # the shift follows the singer's range profile
    key: str | None = None  # tonic detected at render time
    mode: str | None = None  # "major" or "minor"
    song_low: float | None = None  # sung range (MIDI) from the vocals stem
    song_high: float | None = None
    artist: str | None = None  # typed by the user; changed by `set_details`


class Setlist:
    """A JSON-backed queue of `Item`s; see the module docstring."""

    def __init__(self, path: str | Path | None = None):
        self._lock = threading.Lock()
        self.path = (Path(path) if path is not None
                     else default_state_dir() / "setlist.json")
        self._items: list[Item] = []
        #: Thai note set when the queue file was corrupt on load ( else None).
        self.load_error: str | None = None
        self.load()

    def add(self, source: str, title: str | None = None,
            transpose: int = 0, auto_fit: bool = False) -> Item:
        """Queue `source`; a source already queued raises `ValueError`.

        `transpose` / `auto_fit` ask for a key shift once the song is rendered.

        The duration is probed when ffprobe can read the file and is `None`
        otherwise -- probing never raises out of `add`.
        """
        norm = _normalize_source(source)
        transpose = check_semitones(transpose)
        with self._lock:
            if any(item.source == norm for item in self._items):
                raise ValueError(f"already queued: {source}")
            item = Item(
                id=_stable_id(norm),
                title=title or _default_title(norm),
                source=norm,
                added_at=time.time(),
                duration_s=self._probe_duration(norm),
                transpose=transpose,
                auto_fit=bool(auto_fit),
            )
            self._items.append(item)
            self._write_locked()
            return _copy_item(item)

    @staticmethod
    def _probe_duration(source: str) -> float | None:
        if _is_url(source) or not os.path.exists(source):
            return None
        try:
            return float(audio_io.probe(source).duration_s)
        except Exception:
            return None

    def remove(self, id: str) -> bool:
        """Drop one item; `False` when the id is not queued."""
        with self._lock:
            for index, item in enumerate(self._items):
                if item.id == id:
                    del self._items[index]
                    self._write_locked()
                    return True
            return False

    def _index_locked(self, id: str) -> int:
        """Caller must hold `self._lock`; unknown ids raise `KeyError`."""
        for index, item in enumerate(self._items):
            if item.id == id:
                return index
        raise KeyError(f"unknown queue id: {id}")

    def _replace_locked(self, index: int, **changes) -> Item:
        updated = replace(self._items[index], **changes)
        self._items[index] = updated
        self._write_locked()
        return _copy_item(updated)

    def set_details(self, id: str, title: str | None = None,
                    artist: str | None = None) -> Item:
        """Rename a song; `None` leaves a field as it is.

        An empty title goes back to the file's name and an empty artist is
        dropped. Unknown ids raise `KeyError`, unusable text a Thai
        `ValueError`.
        """
        title = None if title is None else _clean_name(title)
        artist = None if artist is None else _clean_name(artist)
        with self._lock:
            index = self._index_locked(id)
            changes: dict = {}
            if title is not None:
                changes["title"] = (title or
                                    _default_title(self._items[index].source))
            if artist is not None:
                changes["artist"] = artist or None
            return self._replace_locked(index, **changes)

    def move(self, id: str, before: str | None = None,
             after: str | None = None) -> None:
        """Put a song just before, or just after, another one.

        The order of the queue is the order songs come up and are separated in.
        `ValueError` unless exactly one other song is named, `KeyError` for an
        unknown id.
        """
        if (before is None) == (after is None):
            raise ValueError("move needs one of `before` or `after`")
        other = after if before is None else before
        if other == id:
            raise ValueError("a song cannot move next to itself")
        with self._lock:
            item = self._items[self._index_locked(id)]
            self._index_locked(other)  # refuse before anything has moved
            order = [entry for entry in self._items if entry is not item]
            at = next(n for n, entry in enumerate(order) if entry.id == other)
            order.insert(at if before is not None else at + 1, item)
            self._items = order
            self._write_locked()

    def retry(self, id: str) -> Item:
        """Make a failed song wait to be separated again, where it stands.

        Its name and the wanted key stay. `KeyError` for an unknown id,
        `ValueError` for a song that has not failed.
        """
        with self._lock:
            index = self._index_locked(id)
            item = self._items[index]
            if item.status != "failed":
                raise ValueError(f"not a failed song: {id}")
            length = item.duration_s or self._probe_duration(item.source)
            return self._replace_locked(index, status="pending", error=None,
                                        instrumental=None, stems=None,
                                        duration_s=length)

    def items(self) -> list[Item]:
        """All items in queue order; copies, so mutating them is harmless."""
        with self._lock:
            return [_copy_item(item) for item in self._items]

    def get(self, id: str) -> Item | None:
        """One item by id, or `None`; a copy."""
        with self._lock:
            for item in self._items:
                if item.id == id:
                    return _copy_item(item)
            return None

    def next_pending(self) -> Item | None:
        """The first `pending` item in queue order, or `None` when none waits."""
        with self._lock:
            for item in self._items:
                if item.status == "pending":
                    return _copy_item(item)
            return None

    def set_transpose(self, id: str, semitones: int,
                      auto_fit: bool = False) -> Item:
        """Record the wanted key shift; the only way `transpose` changes.

        Unknown ids raise `KeyError`, shifts outside `transpose.CLI_RANGE`
        a Thai `ValueError`.
        """
        semitones = check_semitones(semitones)
        with self._lock:
            for index, item in enumerate(self._items):
                if item.id == id:
                    updated = replace(item, transpose=semitones,
                                      auto_fit=bool(auto_fit))
                    self._items[index] = updated
                    self._write_locked()
                    return _copy_item(updated)
            raise KeyError(f"unknown queue id: {id}")

    def set_status(self, id: str, status: str,
                   instrumental: str | None = None,
                   error: str | None = None,
                   stems: dict[str, str] | None = None,
                   bpm: float | None = None,
                   key: str | None = None,
                   mode: str | None = None,
                   song_low: float | None = None,
                   song_high: float | None = None) -> Item:
        """Move an item to `status`; unknown ids raise `KeyError`.

        Fields not passed reset to `None` (so a 4-stem `ready` mark clears
        any legacy `instrumental` and vice versa); `instrumental` keeps its
        2-stem meaning for already-rendered items. `transpose` and `auto_fit`
        are the user's wishes and are never touched here.
        """
        if status not in STATUSES:
            raise ValueError(f"bad status {status!r} "
                             f"(choose from {', '.join(STATUSES)})")
        with self._lock:
            for index, item in enumerate(self._items):
                if item.id == id:
                    updated = replace(
                        item, status=status,
                        instrumental=instrumental, error=error,
                        stems=(dict(stems) if stems is not None else None),
                        bpm=bpm, key=key, mode=mode,
                        song_low=song_low, song_high=song_high)
                    self._items[index] = updated
                    self._write_locked()
                    return _copy_item(updated)
            raise KeyError(f"unknown queue id: {id}")

    def clear(self, status: str | None = None) -> int:
        """Drop every item (or only the `status` ones); returns how many went."""
        if status is not None and status not in STATUSES:
            raise ValueError(f"bad status {status!r} "
                             f"(choose from {', '.join(STATUSES)})")
        with self._lock:
            before = len(self._items)
            if status is None:
                self._items = []
            else:
                self._items = [item for item in self._items
                               if item.status != status]
            self._write_locked()
            return before - len(self._items)

    def save(self) -> None:
        """Write the queue file now (mutations already save on their own)."""
        with self._lock:
            self._write_locked()

    def _write_locked(self) -> None:
        """Caller must hold `self._lock`; writes atomically via tmp + replace."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps([asdict(item) for item in self._items],
                             indent=2, ensure_ascii=False)
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent),
                                   prefix=self.path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def load(self) -> None:
        """Re-read the queue file; a missing file means empty.

        A corrupt file is renamed to `<name>.corrupt-<timestamp>` and the
        queue starts empty; `self.load_error` carries a Thai note and the
        corrupt copy is never overwritten by a later write.
        """
        with self._lock:
            self.load_error = None
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                self._items = []
                return
            except (OSError, ValueError, UnicodeDecodeError):
                self._items = []
                try:
                    stamp = time.strftime("%Y%m%d-%H%M%S")
                    backup = self.path.with_name(
                        f"{self.path.name}.corrupt-{stamp}")
                    os.replace(self.path, backup)
                    self.load_error = (
                        "ไฟล์คิวเสียหาย — เก็บสำรองไว้ที่ "
                        f"{backup.name}")
                except OSError:
                    self.load_error = "ไฟล์คิวเสียหาย — เริ่มคิวใหม่"
                return
            known = {entry.name for entry in fields(Item)}
            items = []
            for entry in raw if isinstance(raw, list) else []:
                if not isinstance(entry, dict):
                    continue
                if not all(key in entry for key in ("id", "title", "source")):
                    continue
                item = Item(**{k: v for k, v in entry.items() if k in known})
                if not isinstance(item.artist, str) or not item.artist.strip():
                    item.artist = None
                shift = item.transpose
                if not (type(shift) is int
                        and CLI_RANGE[0] <= shift <= CLI_RANGE[1]):
                    item.transpose = 0  # hand-edited file: ignore the value
                items.append(item)
            self._items = items


__all__ = ["Item", "MAX_NAME_CHARS", "Setlist", "STATUSES",
           "default_state_dir"]
