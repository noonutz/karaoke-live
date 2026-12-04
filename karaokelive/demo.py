"""The invented setlist behind `karaokelive ui --demo`.

Nothing here touches the user's queue, a sound device or demucs: the songs live
in a temporary folder that goes away with the panel, their stems are a moment of
silence, and "separating" one only counts up. The panel can be switched between
scenes to show what it looks like with no songs, after an error, or on a
computer with nothing to play through.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import threading
import time
import wave
from dataclasses import asdict
from pathlib import Path

from . import realtime
from .setlist import Item, Setlist, _stable_id
from .stem_player import STEMS

SCENES = ("songs", "empty", "error", "no_devices", "no_library")

#: The queue as it opens: title, status, seconds, key, mode, bpm, sung range
#: (MIDI), wanted shift, whether the shift follows the singer's range.
_SONGS = (
    ("ร่มเหลืองกับรถเที่ยวดึก", "ready", 216.0, "A", "minor", 92.0, 50.0, 74.0, -2, True, "วงป้ายรถเมล์"),
    ("ลมเช้าบนดาดฟ้าสีมิ้นต์", "ready", 252.0, "C", "major", 104.0, 50.0, 69.0, 0, False, "กระถางใบเล็ก"),
    ("หมอนข้างของนักบินอวกาศ", "ready", 198.0, "E", "minor", 80.0, 47.0, 73.0, -1, False, "ดาวเทียมหลงทาง"),
    ("จดหมายจากตลาดน้ำ", "rendering", 224.0, "G", "major", 96.0, 48.0, 69.0, 0, False, "เรือพายสีคราม"),
    ("ฝนแรกที่สถานีปลายทาง", "failed", 205.0, None, None, None, None, None, 0, False, None),
    ("แมวส้มบนรั้วบ้านเช่า", "pending", 189.0, "D", "minor", 88.0, 49.0, 70.0, 0, False, None),
)
#: The song whose key shift is shown as still rendering.
_HELD_SHIFT = "หมอนข้างของนักบินอวกาศ"
#: What a song added by the visitor turns out to be once "separated".
_FOUND = ("F", "major", 100.0, 50.0, 71.0)
_FAILURE = ("demucs failed (exit 1):\n…\n"
            "RuntimeError: Failed to decode {source}: "
            "Invalid data found when processing input")
_ERROR_SCENE = ("เล่นเสียงไม่ได้ (Error opening OutputStream: "
                "Invalid sample rate [PaErrorCode -9997])")
_NO_CHOICE = "กรุณาเลือกอุปกรณ์รับเสียงและอุปกรณ์เล่นเสียงก่อนกดเริ่ม"

CAPTURE = "ไมค์จำลอง"
OUTPUT = "ลำโพงจำลอง"

_START_PERCENT = 62.0
_PERCENT_PER_S = 0.4


class DemoStage:
    """One temporary folder with a queue in it, and the scene being shown."""

    def __init__(self):
        self.root = Path(tempfile.mkdtemp(prefix="karaokelive-demo-"))
        self.setlist = Setlist(path=self.root / "setlist.json")
        self.scene = "songs"
        self._lock = threading.Lock()
        self._round = 0
        self._work: tuple[str, float, float] | None = None  # id, since, from %
        self._facts: dict[str, tuple] = {}  # id -> what "separating" finds

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    # -- scenes -------------------------------------------------------
    def fill(self, scene: str = "songs") -> tuple[str, int] | None:
        """Set the stage for `scene`.

        Returns `(item id, semitones)` of the key shift to show as rendering.
        """
        with self._lock:
            self.scene = scene
            self._round += 1
            folder = self.root / f"round-{self._round}"
            folder.mkdir()
            items, held, self._work, self._facts = [], None, None, {}
            for number, song in enumerate(() if scene == "empty" else _SONGS):
                item = self._item(folder, number, song)
                items.append(item)
                if item.status == "rendering":
                    self._work = (item.id, time.monotonic(), _START_PERCENT)
                if item.title == _HELD_SHIFT:
                    held = (item.id, item.transpose)
            self.setlist.path.write_text(
                json.dumps([asdict(i) for i in items], ensure_ascii=False),
                encoding="utf-8")
            self.setlist.load()
            return held

    def _item(self, folder: Path, number: int, song: tuple) -> Item:
        (title, status, seconds, key, mode, bpm, low, high, shift, auto,
         artist) = song
        source = folder / f"{title}.mp3"
        source.touch()  # a file that is there but is not audio
        item = Item(id=_stable_id(str(source)), title=title, source=str(source),
                    status=status, added_at=float(number), duration_s=seconds,
                    transpose=shift, auto_fit=auto, artist=artist)
        if status == "ready":
            item.stems = _silent_stems(folder / item.id)
            item.bpm, item.key, item.mode = bpm, key, mode
            item.song_low, item.song_high = low, high
        elif status == "failed":
            item.error = _FAILURE.format(source=source)
        else:
            self._facts[item.id] = (key, mode, bpm, low, high)
        return item

    def error(self) -> str | None:
        """The panel error this scene opens with."""
        return _ERROR_SCENE if self.scene == "error" else None

    # -- devices ------------------------------------------------------
    def devices(self) -> tuple[list[dict], str | None]:
        """The pretend device table, and why it is empty when it is."""
        if self.scene == "no_library":
            return [], self.problem()
        if self.scene == "no_devices":
            return [], None
        row = {"hostapi": "โหมดทดลอง", "default_samplerate": 48000}
        return ([{**row, "index": 0, "name": CAPTURE, "inputs": 2, "outputs": 0},
                 {**row, "index": 1, "name": OUTPUT, "inputs": 0, "outputs": 2}],
                None)

    def problem(self) -> str | None:
        """Why nothing could be played, in the scene without the audio library."""
        if self.scene != "no_library":
            return None
        return realtime.audio_advice(
            ModuleNotFoundError("No module named 'sounddevice'",
                                name="sounddevice"))

    def start_problem(self) -> str | None:
        """Why live sound cannot start in this scene."""
        if self.scene == "no_devices":
            return _NO_CHOICE
        return self.problem()

    # -- pretend separation -------------------------------------------
    def run(self) -> None:
        """Start "separating" the next waiting song, unless one is under way."""
        with self._lock:
            if self._work is None:
                self._next()

    def progress(self, item_id: str) -> dict | None:
        with self._lock:
            if self._work is None or self._work[0] != item_id:
                return None
            _id, since, start = self._work
            spent = time.monotonic() - since
            return {"percent": int(min(99.0, start + spent * _PERCENT_PER_S)),
                    "elapsed_s": round(spent + start / _PERCENT_PER_S, 1)}

    def tick(self) -> str | None:
        """Finish the song under way when its time is up; returns its id."""
        with self._lock:
            if self._work is None:
                return None
            item_id, since, start = self._work
            item = self.setlist.get(item_id)
            if item is None:  # removed by the visitor
                self._next()
                return None
            if start + (time.monotonic() - since) * _PERCENT_PER_S < 100.0:
                return None
            key, mode, bpm, low, high = self._facts.get(item_id, _FOUND)
            folder = Path(item.source).parent
            if not folder.is_relative_to(self.root):
                folder = self.root / f"round-{self._round}"
            self.setlist.set_status(
                item_id, "ready", stems=_silent_stems(folder / item_id),
                bpm=bpm, key=key, mode=mode, song_low=low, song_high=high)
            self._next()
            return item_id

    def _next(self) -> None:
        item = self.setlist.next_pending()
        if item is None:
            self._work = None
            return
        self.setlist.set_status(item.id, "rendering")
        self._work = (item.id, time.monotonic(), 0.0)


def _silent_stems(folder: Path) -> dict[str, str]:
    """Four tiny silent stem files; the panel plays them as a whole song."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for stem in STEMS:
        paths[stem] = str(folder / f"{stem}.wav")
        with wave.open(paths[stem], "wb") as out:
            out.setnchannels(2)
            out.setsampwidth(2)
            out.setframerate(48000)
            out.writeframes(bytes(4 * 12000))
    return paths


__all__ = ["SCENES", "CAPTURE", "OUTPUT", "DemoStage"]
