"""Local web control panel for karaoke-live (stdlib HTTP only).

One `ControlPanel` owns a single processor pipeline and an HTTP server:

* `process_loop()` runs in a worker thread. When `running` it opens the
  audio stream, copies blocks through `engine.process`, measures input and
  output RMS in dB (clamped at -90), feeds a `RollingKeyDetector`, and stores
  everything in a lock-protected state dict. Any exception lands in
  `state["error"]` and stops the run. Device lookup (`find_device`) and the
  high-latency ring buffers (`Ring`) are reused from `realtime.py`; the
  zero-latency path mirrors `LiveRouter`'s inline callback.
* `demo=True` needs no audio device at all: a thread synthesises plausible
  meters (a slow random walk between -45 and -6 dB) and rotates the detected
  key every ~8 s, so the whole UI can be exercised on a headless machine.
  Without a setlist of its own it also gets an invented queue in a temporary
  folder (`demo.DemoStage`) and never touches the user's.

Routes (all JSON is `application/json; charset=utf-8`):

* `GET /`             -> the single-file UI in `karaokelive/web/index.html`
* `GET /fonts/<name>` -> the bundled Thai/Latin font and its licence
* `GET /api/state`    -> the state dict (includes `demo`: bool,
  `queue`: list, `now_playing`: dict | None, `activity`: "queue" | "live" |
  "idle", `next`: `{"id", "title", "artist"}` of the song after the playing one
  or null). A playing song carries `original_key` (`{"key", "mode"}` | None)
  and `pending` (`{"transpose", "key", "mode"}` while that key renders)
* `POST /api/config`  -> partial config update; 409 while running
* `POST /api/live {"vocal_level"}` -> the vocal cut of the live sound, 0..1,
  also while it is running
* `POST /api/start` / `POST /api/stop` -> new state, or 400 + device list
* `GET /api/devices`  -> `{"input": [...], "output": [...]}`
  (plus `"error"` when the audio library is missing)
* `GET /api/queue`    -> `{"items": [...]}` (the pre-render queue). A row
  carries `fit` (the song against the singer's range at its wanted key),
  `progress` (`{"percent": int | None, "elapsed_s"}` while this panel separates
  it, else `None`) and `error_summary` (a short Thai reason beside `error`)
* `POST /api/queue/add {"source", "title"?}` -> 200 `{"item": ...}`;
  400 (Thai) on duplicate source or missing file
* `POST /api/queue/remove {"id"}` -> 200 `{"items": [...]}`
* `POST /api/queue/edit {"id", "title"?, "artist"?}` -> 200 `{"item": ...}`;
  an empty title goes back to the file's name. 400 (Thai) for text that cannot
  be used, 404 unknown id
* `POST /api/queue/move {"id", "before": id}` or `{"id", "after": id}` -> 200
  `{"items": [...]}` in the new queue order
* `POST /api/queue/retry {"id"}` -> 200 `{"item": ...}`: a failed song waits to
  be separated again, in its place; 409 when it has not failed
* `POST /api/queue/run` -> starts/reuses the PrerenderWorker, 200
* `POST /api/queue/play {"id", "vocals"?, "drums"?}` -> playback of a `ready`
  item: four stems via `StemPlayer` (starting at those gains, 0..1), else the
  `FilePlayer` mix; 409 (Thai) when not ready, 400 when something else is
  playing
* `POST /api/queue/transpose {"id", "semitones"}` or `{"id", "auto": true}`
  -> 200 `{"item": ...}` at once; the shifted stems render in the background
  (one job at a time) and a playing song switches to them when they are done.
  400 (Thai) for a shift that is not a whole number in -6..+6, or `auto`
  without a range profile / sung range; 404 unknown id; 409 for a failed or
  legacy 2-stem item
* `POST /api/queue/stop` -> stops file playback (`now_playing` -> null)
* `POST /api/playback {"drums", "vocals", "loop_bars"}` -> live stem gains
  + 4-bar loop; 409 (Thai) without stems playing; returns the `stems` block
* `POST /api/panic` -> silence everything (playback + live run off, error
  cleared); 200, the panel restarts immediately afterwards
* `POST /api/demo {"scene"}` -> only with the invented queue: show the panel
  with songs, empty, after an error, without devices or without the audio
  library (404 otherwise)
* `GET /api/events`   -> Server-Sent Events, one frame every 500 ms
  (payload also carries `now_playing`, `activity`, `next`, `queue_count`,
  `stems` and the settings another screen may have changed)

Anything else is a 404.

Only the panel's own pages and local programs are answered, so that another web
page open in the same browser can neither command the panel nor read it:

* every request: `Host` names this panel (`localhost`, `127.0.0.1`, `[::1]`,
  or what `allow_hosts` lists; any numeric address once `host` faces the
  network) with the panel's port, which a DNS name rebound to this computer
  cannot do, and an `Origin`, when sent, is `http://` that same address: 403
* every POST: `Content-Type: application/json`, which another origin cannot
  send without a preflight that is never granted: 415

No CORS headers are ever sent.
"""
from __future__ import annotations

import collections
import functools
import ipaddress
import json
import logging
import math
import os
import queue
import random
import re
import socketserver
import sys
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from . import audio_io, realtime, transpose
from .demo import CAPTURE as DEMO_CAPTURE
from .demo import OUTPUT as DEMO_OUTPUT
from .demo import SCENES as DEMO_SCENES
from .demo import DemoStage
from .engines import ENGINES, create_engine
from .engines.demucs_ml import require_demucs
from .errors import SetupProblem
from .keydetect import RollingKeyDetector, estimate_chord, transpose_key
from .mastering import Limiter
from .prerender import PrerenderWorker, auto_shift
from .range import Profile, estimate_range, fit_song, midi_to_name
from .setlist import Setlist, default_state_dir
from .stem_player import STEMS as STEM_NAMES
from .stem_player import StemPlayer
from .tempo import RollingTempoDetector

SAMPLE_RATE = 48000
BLOCKSIZE = 512
SSE_INTERVAL_S = 0.5
MIN_DB = -90.0

#: Largest accepted JSON request body (1 MiB); larger declared bodies are
#: rejected without being read.
MAX_JSON_BODY_BYTES = 1024 * 1024

WEB_DIR = Path(__file__).resolve().parent / "web"
#: The only files served from `web/fonts`.
_FONT_FILES = {"anuphan-thai.woff2": "font/woff2",
               "anuphan-latin.woff2": "font/woff2",
               "OFL.txt": "text/plain; charset=utf-8"}

#: The names this computer's own browser and programs use for it.
_LOCAL_NAMES = frozenset({"localhost", "127.0.0.1", "::1"})
#: `name`, `name:port` or `[v6]:port`, lower case: a `Host` header.
_AUTHORITY = re.compile(r"(?:\[(?P<v6>[0-9a-f:.]+)\]|(?P<name>[a-z0-9_.-]+))"
                        r"(?::(?P<port>[0-9]{1,5}))?")


def _address(name: str):
    """`name` as an IP address, or None when it is a name."""
    try:
        return ipaddress.ip_address(name)
    except ValueError:
        return None


def _canonical_name(name: str) -> str:
    """One spelling per host: lower case, no brackets or final dot."""
    name = name.strip().lower().strip("[]").rstrip(".")
    address = _address(name)
    return name if address is None else str(address)


def _split_authority(value: str) -> tuple[str, int] | None:
    """`(name, port)` of a `Host` value (port 80 when left out), else None."""
    found = _AUTHORITY.fullmatch(value.strip().lower())
    if found is None:
        return None
    name = _canonical_name(found["v6"] or found["name"])
    return (name, int(found["port"] or 80)) if name else None


def _listed_name(value: str) -> str:
    """The name in an `allow_hosts` entry; a pasted address is fine too."""
    text = value.strip().lower()
    if "://" in text:
        text = text.split("://", 1)[1].split("/", 1)[0]
    if _address(text) is not None:  # a bare IPv6 address has its own colons
        return _canonical_name(text)
    found = _split_authority(text)
    if found is None:
        raise SetupProblem(f"ชื่อเครื่องใน --allow-host ใช้ไม่ได้: {value!r} "
                           f"(ตัวอย่างที่ใช้ได้: studio.local)")
    return found[0]


#: Keys cycled through in demo mode: (tonic, mode, camelot).
_DEMO_KEYS = (
    ("A", "minor", "8A"),
    ("C", "major", "8B"),
    ("G", "major", "9B"),
    ("D", "minor", "7A"),
    ("F", "major", "7B"),
    ("E", "minor", "9A"),
)

#: Chords cycled through in demo mode: A minor's diatonic set.
_DEMO_CHORDS = ("Am", "F", "C", "G")


def _bar_seconds(bpm: float) -> float:
    """Seconds per 4/4 bar at `bpm` (four beats)."""
    return 60.0 / float(bpm) * 4.0


def _snap_loop(position: float, bpm: float, bars: int) -> tuple[float, float]:
    """`(start_s, end_s)` of a `bars`-bar loop starting at/before `position`.

    The start snaps DOWN to the 2-bar phrase grid (bar-aligned, so a 4-bar
    loop always begins on an even bar — e.g. 7.3 s at 120 BPM gives
    (4.0, 12.0)) and runs `bars` bars forward from there.
    """
    bar = _bar_seconds(bpm)
    grid = 2.0 * bar
    start = math.floor(float(position) / grid) * grid
    start = max(0.0, start)
    end = start + int(bars) * bar
    return (float(start), float(end))


def _empty_stems() -> dict:
    """Fresh `state["stems"]` block: nothing available, unity gains, no loop."""
    return {"available": False, "drums": 1.0, "vocals": 1.0, "loop": None}


def _db(block: np.ndarray) -> float:
    """RMS level of a float block in dBFS, floored at -90."""
    x = np.asarray(block, dtype=np.float32)
    if x.size == 0:
        return MIN_DB
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    if rms <= 1e-9:
        return MIN_DB
    return max(MIN_DB, 20.0 * math.log10(rms))


def _empty_key() -> dict:
    return {"key": None, "mode": None, "confidence": 0.0,
            "camelot": "", "updated_at": None}


def _profile_payload(profile: Profile | None = None) -> dict | None:
    """Panel-friendly profile view, or `None` when unset."""
    if profile is None:
        try:
            profile = Profile.load()
        except Exception:
            return None
    if profile is None:
        return None
    return {"low": float(profile.low), "high": float(profile.high),
            "notes": (f"{midi_to_name(profile.low)}-"
                      f"{midi_to_name(profile.high)}")}


def _demo_profile() -> Profile:
    """Fixed demo profile (A2-C5) so the UI can be exercised headless."""
    return Profile(low=45.0, high=72.0, updated_at=0.0)


def _demo_range_fit() -> dict:
    """Plausible demo pair: song A3-E5 against profile A2-C5 (too high)."""
    profile = _demo_profile()
    fit = fit_song(57.0, 76.0, profile)
    return {"song_low": 57.0, "song_high": 76.0, "song_notes": "A3-E5",
            "shift": int(fit.shift), "verdict": fit.verdict,
            "message": fit.message, "approximate": False}


def _item_tempo(item) -> dict | None:
    """`state["tempo"]` for a queued song: what was measured when it was
    separated, or `None` when there is no usable figure."""
    try:
        bpm = float(item.bpm)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(bpm) and bpm > 0):
        return None
    return {"bpm": bpm, "confidence": None, "source": "item"}


def _range_fit_payload(song_low: float, song_high: float,
                       profile: Profile | None = None) -> dict | None:
    """Fit dict for the panel state, or `None` when no profile is set."""
    if profile is None:
        try:
            profile = Profile.load()
        except Exception:
            return None
    if profile is None:
        return None
    fit = fit_song(song_low, song_high, profile)
    return {"song_low": float(song_low), "song_high": float(song_high),
            "shift": int(fit.shift), "verdict": fit.verdict,
            "message": fit.message}


def estimate_song_range(item_id: str | None = None,
                        setlist: Setlist | None = None,
                        approximate: bool = False) -> dict | None:
    """Estimate a song's range for the panel (vocal stem when available).

    A 4-stem item is estimated from its ``vocals`` stem. For a legacy
    2-stem item the ``vocals.*`` sibling next to the instrumental is used;
    without one, the instrumental/mix itself is estimated and the result is
    marked approximate.
    """
    path: str | None = None
    if item_id is not None and setlist is not None:
        try:
            item = setlist.get(item_id)
        except Exception:
            item = None
        stem = (item.stems or {}).get("vocals") if item is not None else None
        if stem and Path(stem).is_file():
            path = str(stem)
            approximate = False
        elif item is not None and item.instrumental:
            inst = Path(item.instrumental)
            vocals: Path | None = None
            for candidate in inst.parent.glob("vocals.*"):
                vocals = candidate
                break
            if vocals is not None and vocals.is_file():
                path = str(vocals)
                approximate = False
            elif inst.is_file():
                path = str(inst)
                approximate = True
    if path is None:
        return None
    try:
        data = audio_io.load(path, SAMPLE_RATE)
        result = estimate_range(data, SAMPLE_RATE)
    except ValueError:
        return None
    except Exception:
        return None
    payload = _range_fit_payload(result.low_midi, result.high_midi)
    if payload is None:
        return None
    payload["song_notes"] = result.notes
    payload["approximate"] = bool(approximate)
    return payload


_QUEUE_STATUS_TH = {
    "pending": "รอคิว",
    "rendering": "กำลังแยก",
    "ready": "พร้อม",
    "failed": "ผิดพลาด",
}


def _error_summary(item) -> str | None:
    """A short Thai reason for a failed item; `item.error` keeps the details."""
    if item.status != "failed":
        return None
    error = (item.error or "").lower()
    if "no module named" in error:
        return "ยังติดตั้ง demucs ไม่ครบ"
    if "://" not in item.source and not os.path.exists(item.source):
        return "หาไฟล์เพลงไม่เจอ"
    if "เกินกำหนด" in error:
        return "ใช้เวลานานเกินกำหนด"
    if any(mark in error for mark in ("out of memory", "memoryerror",
                                      "exit -9)", "exit 137)")):
        return "หน่วยความจำไม่พอ"
    if any(mark in error for mark in ("invalid data", "could not load",
                                      "failed to decode")):
        return "เปิดไฟล์เสียงไม่ได้"
    return "ดูสาเหตุในรายละเอียด"


def _shifted_key(item, shift: int) -> dict | None:
    """`{"key", "mode"}` of a song `shift` semitones away, if its key is known."""
    if not (item.key and item.mode):
        return None
    try:
        tonic, _camelot = transpose_key(item.key, item.mode, shift)
    except ValueError:
        return None
    return {"key": tonic, "mode": item.mode}


def _item_payload(item) -> dict:
    """The stored part of one queue row; `ControlPanel._row` adds the rest."""
    return {
        "id": item.id,
        "title": item.title,
        "artist": item.artist,
        "source": item.source,
        "status": item.status,
        "duration_s": item.duration_s,
        "instrumental": item.instrumental,
        "error": item.error,
        "error_summary": _error_summary(item),
    }


#: Demo playback wakes this often, and makes up at most this much lost time at
#: once: after a longer stall it carries on instead of jumping ahead.
_DEMO_STEP_S = 0.1
_DEMO_CATCH_UP_S = 1.0


def _demo_ticks(stop: threading.Event) -> Iterator[float]:
    """Yield the seconds of audio that are due, until `stop` is set.

    A sound device keeps real time. A timer thread does so only if it counts
    the time that really passed: sleeps run long (more on macOS, or while a key
    is rendering), and counting the time asked for makes playback fall behind.
    """
    last = time.monotonic()
    while not stop.is_set():
        time.sleep(_DEMO_STEP_S)
        if stop.is_set():
            return
        now = time.monotonic()
        yield min(now - last, _DEMO_CATCH_UP_S)
        last = now


class FilePlayer:
    """Plays one rendered instrumental file.

    Real mode preloads the whole file with `audio_io.load` and serves an
    `sd.OutputStream` callback from that array in a loop, so the stream can
    never under-run. Demo mode never touches an audio device: a timer thread
    just advances `position_s` and stops at the end. Device selection comes
    from the panel's current `output`. Any failure is returned as an error
    string so the panel can put it in `state["error"]` and stop playback.
    """

    def __init__(self, panel: "ControlPanel", item_id: str, title: str,
                 path: str, duration_s: float, demo: bool, output: str):
        self._panel = panel
        self.item_id = item_id
        self.title = title
        self.path = path
        self.duration_s = float(duration_s)
        self._demo = demo
        self._output = output
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream = None
        self._data: np.ndarray | None = None
        self._pos = 0
        # Panel parity with `StemPlayer`: stored (no audio effect on a mix),
        # so `/api/playback` can treat both players alike.
        self._gains = {"drums": 1.0, "vocals": 1.0}
        self._loop: tuple[float | None, float | None] | None = None

    def set_gain(self, stem: str, value: float) -> None:
        """Remember a stem gain (a mix has no stems: no audio effect)."""
        self._gains[str(stem)] = float(min(1.0, max(0.0, value)))

    def set_loop(self, start_s: float | None,
                 end_s: float | None) -> None:
        """Remember a loop range (a mix loops whole: no audio effect)."""
        if start_s is None and end_s is None:
            self._loop = None
            return
        self._loop = (start_s, end_s)

    @property
    def position_s(self) -> float:
        """Current playback position in seconds (from the panel state)."""
        return self._panel._now_playing_position(self.item_id)

    def start(self) -> str | None:
        """Start playback; returns an error message, or `None` on success."""
        if self._demo:
            self._thread = threading.Thread(
                target=self._demo_run, name="file-player", daemon=True)
            self._thread.start()
            return None
        try:
            data = audio_io.load(self.path, SAMPLE_RATE)
        except Exception as exc:
            return f"เปิดไฟล์เสียงไม่ได้ ({exc})"
        if data.size == 0 or data.ndim != 2:
            return "เปิดไฟล์เสียงไม่ได้ (ไฟล์เสียงไม่ถูกต้อง)"
        try:
            sd = realtime._sd()
        except SetupProblem as exc:
            return str(exc)
        try:
            dev = None
            if self._output:
                try:
                    dev = realtime.find_device(self._output, want_input=False)
                except realtime.DeviceNotFound as exc:
                    return str(exc)
                except Exception as exc:
                    return f"เริ่มเล่นไม่สำเร็จ: {type(exc).__name__}"
            self._data = np.ascontiguousarray(data, dtype=np.float32)
            self._stream = sd.OutputStream(
                samplerate=SAMPLE_RATE, channels=2, dtype="float32",
                device=dev, blocksize=BLOCKSIZE, latency="low",
                callback=self._callback)
            self._stream.start()
        except Exception as exc:
            self._stream = None
            return f"เล่นเสียงไม่ได้ ({exc})"
        return None

    def stop(self) -> None:
        """Stop playback and release the device/thread (safe when idle)."""
        self._stop.set()
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        thread, self._thread = self._thread, None
        if (thread is not None and thread.is_alive()
                and thread is not threading.current_thread()):
            thread.join(timeout=5)

    # -- internals -----------------------------------------------------
    def _callback(self, outdata, frames, _time_info, _status) -> None:
        if self._stop.is_set() or self._data is None:
            outdata.fill(0)
            return
        data = self._data
        total = len(data)
        idx = (self._pos + np.arange(frames)) % total
        outdata[:] = self._panel._limit_block(
            np.asarray(data[idx], dtype=np.float32))
        self._pos = (self._pos + frames) % total
        try:
            self._panel._advance_playback(
                frames / SAMPLE_RATE, loop=True,
                item_id=self.item_id, block=np.asarray(outdata))
        except Exception:
            pass

    def _demo_run(self) -> None:
        for due_s in _demo_ticks(self._stop):
            try:
                ended = self._panel._advance_playback(
                    due_s, loop=False, item_id=self.item_id)
            except Exception:
                break
            if ended:
                break


class StemPlayback(StemPlayer):
    """A `StemPlayer` the panel can start/stop like a `FilePlayer`.

    Real mode drives `read()` from an `sd.OutputStream` callback; demo mode
    advances through `read()` on a timer thread (so loops wrap exactly as on
    device) and mirrors the position into the panel state. Gains and the loop
    are the inherited `StemPlayer` ones, so `/api/playback` applies live.
    """

    def __init__(self, panel: "ControlPanel", item_id: str, title: str,
                 paths: dict[str, str], demo: bool, output: str):
        super().__init__(paths, sample_rate=SAMPLE_RATE)
        self._panel = panel
        self.item_id = item_id
        self.title = title
        self.duration_s = float(self.duration_s)
        self._demo = demo
        self._output = output
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream = None
        self._finished = False
        self.shift = 0  # semitones of the files being played

    def start(self) -> str | None:
        """Start playback; returns an error message, or `None` on success."""
        if self._demo:
            self._thread = threading.Thread(
                target=self._demo_run, name="stem-player", daemon=True)
            self._thread.start()
            return None
        try:
            sd = realtime._sd()
        except SetupProblem as exc:
            return str(exc)
        try:
            dev = None
            if self._output:
                try:
                    dev = realtime.find_device(self._output, want_input=False)
                except realtime.DeviceNotFound as exc:
                    return str(exc)
                except Exception as exc:
                    return f"เริ่มเล่นไม่สำเร็จ: {type(exc).__name__}"
            self._stream = sd.OutputStream(
                samplerate=SAMPLE_RATE, channels=2, dtype="float32",
                device=dev, blocksize=BLOCKSIZE, latency="low",
                callback=self._callback)
            self._stream.start()
        except Exception as exc:
            self._stream = None
            return f"เล่นเสียงไม่ได้ ({exc})"
        return None

    def stop(self) -> None:
        """Stop playback and release the device/thread (safe when idle)."""
        self._stop.set()
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        thread, self._thread = self._thread, None
        if (thread is not None and thread.is_alive()
                and thread is not threading.current_thread()):
            thread.join(timeout=5)

    @property
    def _at_end(self) -> bool:
        """True when the song is over (a loop wraps forever, never ending)."""
        return self._loop is None and self._pos >= self._frames

    # -- internals -----------------------------------------------------
    def _callback(self, outdata, frames, _time_info, _status) -> None:
        if self._stop.is_set():
            outdata.fill(0)
            return
        try:
            data = self._panel._limit_block(
                np.asarray(self.read(frames), dtype=np.float32))
        except Exception:
            outdata.fill(0)
            return
        got = data.shape[0]
        if got >= frames:
            outdata[:] = data[:frames]
        else:
            if got:
                outdata[:got] = data
            outdata[got:] = 0
        try:
            self._panel._sync_stem_position(
                self, self.item_id, finished=self._at_end,
                block=np.asarray(outdata))
        except Exception:
            pass
        if self._at_end and not self._finished:
            # End of song on the audio thread: go silent now, release the
            # device from a helper thread (never block the callback).
            self._finished = True
            helper = threading.Thread(target=self._delayed_stop,
                                      name="stem-player-stop", daemon=True)
            helper.start()

    def _delayed_stop(self) -> None:
        time.sleep(0.3)
        try:
            self.stop()
        except Exception:
            pass

    def _demo_run(self) -> None:
        due = 0.0  # frames owed, keeping the fraction for the next round
        for due_s in _demo_ticks(self._stop):
            due += due_s * self.sample_rate
            frames = int(due)
            due -= frames
            try:
                self.read(frames)
                ended = self._at_end
                self._panel._sync_stem_position(
                    self, self.item_id, finished=ended)
            except Exception:
                break
            if ended:
                break


class _SamplePlayback(StemPlayback):
    """A song of the invented queue: its stems are a moment of silence, played
    for the whole length the queue shows, with a pretend level on the meter.
    """

    def __init__(self, *args, length_s: float, problem: str | None):
        super().__init__(*args)
        self._length_s = float(length_s)
        self._problem = problem
        self._stretch()

    def start(self) -> str | None:
        return self._problem or super().start()

    def retarget(self, paths) -> None:
        here = self._pos
        super().retarget(paths)
        self._stretch()
        self._pos = here

    def _stretch(self) -> None:
        self.duration_s = self._length_s
        self._frames = int(self._length_s * self.sample_rate)

    def _read_chunk(self, chunk: int) -> np.ndarray:
        return np.zeros((chunk, 2), dtype=np.float32)

    def _demo_run(self) -> None:
        level = 0.12
        for due_s in _demo_ticks(self._stop):
            self.read(int(due_s * self.sample_rate))
            level = min(0.35, max(0.03, level * random.uniform(0.8, 1.25)))
            block = np.full((8, 2), level, dtype=np.float32)
            if self._panel._sync_stem_position(
                    self, self.item_id, finished=self._at_end, block=block):
                break


#: How long `ControlPanel.shutdown` waits for a cancelled key shift to tidy up.
_SHIFT_STOP_S = 2.5


class _ShiftRunner:
    """Runs key-shift jobs one after another on a daemon thread.

    Each job comes with an event that asks it to stop and clean up. The thread
    is a daemon and the caller bounds its `join`, so closing the panel never
    hangs on a render, even one that does not listen.
    """

    def __init__(self):
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._closed = False
        self._running: threading.Event | None = None  # its cancel event
        self._thread = threading.Thread(target=self._run, name="transpose",
                                        daemon=True)
        self._thread.start()

    def submit(self, job: Callable[[], None], cancel: threading.Event) -> None:
        self._jobs.put((job, cancel))

    def cancel(self) -> None:
        """Start nothing more and ask the running job to stop."""
        with self._lock:
            self._closed = True
            if self._running is not None:
                self._running.set()
        self._jobs.put(None)

    def join(self, timeout: float) -> None:
        self._thread.join(timeout)

    def _run(self) -> None:
        while (entry := self._jobs.get()) is not None:
            job, cancel = entry
            with self._lock:
                if self._closed:
                    return
                self._running = cancel
            try:
                job()
            except Exception as exc:  # the next job must still run
                log.warning("งานเลื่อนคีย์ทำงานไม่สำเร็จ: %s", exc)
            finally:
                with self._lock:
                    self._running = None


class ControlPanel:
    """Owns one processor pipeline and the HTTP server in front of it."""

    def __init__(self, port: int = 8765, host: str = "127.0.0.1",
                 demo: bool = False, setlist: Setlist | None = None,
                 prerender: PrerenderWorker | None = None,
                 allow_hosts: tuple[str, ...] | list[str] = ()):
        self.host = host
        self.port = int(port)
        #: Further names, beside this computer's own, a request may be for.
        self.allow_hosts = frozenset(_listed_name(n) for n in allow_hosts)
        self.demo = bool(demo)
        # Demo mode without a queue of its own: an invented one, thrown away at
        # shutdown, so trying the panel never touches the user's songs.
        self._stage = DemoStage() if self.demo and setlist is None else None
        self._lock = threading.Lock()
        # One safety limiter per panel, reset on every run: every block that
        # leaves toward a device (live engine output, file/stem playback)
        # runs through it so OBS never sees more than 0 dBFS.
        self._limiter = Limiter(SAMPLE_RATE)
        self._state: dict = {
            "capture": "",
            "output": "",
            "engine": "center",
            "vocal_level": 0.85,
            "bass_hz": 140.0,
            "mono_guard": True,
            "running": False,
            "latency_ms": 0.0,
            "error": None,
            "demo": self.demo,
            "meters": {"in_db": MIN_DB, "out_db": MIN_DB},
            "limiter": {"gain_reduction_db": 0.0, "active": False},
            "key": _empty_key(),
            "tempo": None,
            "chord": None,
            "devices": [],
            "queue": [],
            "now_playing": None,
            "stems": _empty_stems(),
            "panicked_at": None,
            "range_fit": (_demo_range_fit()
                          if self.demo and self._stage is None else None),
            "profile": (_profile_payload(_demo_profile())
                        if self.demo else _profile_payload()),
        }
        if self._stage is not None:
            self.setlist = self._stage.setlist
            self._state.update(capture=DEMO_CAPTURE, output=DEMO_OUTPUT,
                               demo_scene=self._stage.scene)
        else:
            self.setlist = (setlist if setlist is not None else
                            Setlist(path=default_state_dir() / "setlist.json"))
        self.prerender = prerender
        # Key shifts: one background job at a time. `_jobs` holds what is
        # rendering or failed, per item; the rest of a row's state is read from
        # the setlist and the files. `_adopt_lock` covers choosing, swapping
        # and deleting shifted files.
        self._jobs: dict[str, dict] = {}
        self._jobs_lock = threading.Lock()
        self._adopt_lock = threading.Lock()
        self._runner: _ShiftRunner | None = None
        self._closing = False  # no new jobs once shutdown has begun
        self._player: FilePlayer | StemPlayer | None = None
        self._engine = None  # the live engine while it runs
        if self._stage is not None:
            self._hold_shift(self._stage.fill())
        self._sync_queue()
        try:
            self._state["devices"] = realtime.list_devices()
        except Exception:
            self._state["devices"] = []
        self._index_html: bytes | None = None
        self._server: ThreadingHTTPServer | None = None
        self._serving = False  # `serve_forever` is in its loop
        self._server_thread: threading.Thread | None = None
        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._engine_failures = 0
        self._in_dev: int | None = None
        self._out_dev: int | None = None

    # -- state ---------------------------------------------------------
    def snapshot(self) -> dict:
        """A JSON-serialisable copy of the state dict, with what viewers see:
        `activity`, `next` and the playing song's `pending` key.
        """
        with self._lock:
            state = self.snapshot_locked()
        now = state["now_playing"]
        state["activity"] = ("queue" if now else
                             "live" if state["running"] else "idle")
        state["next"] = self._next_song(now["id"]) if now else None
        if now:
            now["pending"] = self._pending_key(now)
        return state

    def _next_song(self, now_id: str) -> dict | None:
        """The next song after `now_id` that is ready to play, going round the
        queue; the panel picks the same one.
        """
        items = self.setlist.items()
        at = next((n for n, i in enumerate(items) if i.id == now_id), -1)
        for item in items[at + 1:] + items[:max(at, 0)]:
            if item.status == "ready" and (item.instrumental
                                           or self._stem_paths(item)):
                return {"id": item.id, "title": item.title,
                        "artist": item.artist}
        return None

    def _pending_key(self, now: dict) -> dict | None:
        """The key a render under way will switch the playing song to."""
        with self._jobs_lock:
            job = self._jobs.get(now["id"]) or {}
            wanted = (job.get("semitones")
                      if job.get("state") == "rendering" else None)
        if wanted is None or wanted == now.get("transpose"):
            return None
        item = self.setlist.get(now["id"])
        named = item and _shifted_key(item, wanted)
        return {"transpose": wanted, **(named or {"key": None, "mode": None})}

    def _sync_queue(self) -> None:
        """Refresh `state["queue"]` from the setlist (caller need not hold)."""
        if self._stage is not None:
            separated = self._stage.tick()
            if separated is not None:
                self._after_sample_render(separated)
        try:
            profile = self._profile()
            items = [self._row(item, profile) for item in self.setlist.items()]
        except Exception:
            items = []
        with self._lock:
            self._state["queue"] = items

    def _set(self, **fields) -> None:
        with self._lock:
            self._state.update(fields)

    def _set_meters(self, in_db: float, out_db: float) -> None:
        with self._lock:
            self._state["meters"] = {"in_db": float(in_db),
                                     "out_db": float(out_db)}
            self._state["limiter"] = self._limiter_snapshot_locked()

    def _limit_block(self, block: np.ndarray) -> np.ndarray:
        """Run one output block through the panel limiter (zero latency)."""
        return self._limiter.process(block)

    def _limiter_snapshot_locked(self) -> dict:
        """Fresh `state["limiter"]` block; caller must hold the lock.

        `active` is True while the reduction is deeper than -0.1 dB.
        """
        try:
            reduction = float(self._limiter.gain_reduction_db)
        except Exception:
            reduction = 0.0
        return {"gain_reduction_db": reduction,
                "active": bool(reduction < -0.1)}

    def _set_key_result(self, result) -> None:
        with self._lock:
            self._state["key"] = {
                "key": result.key,
                "mode": result.mode,
                "confidence": float(result.confidence),
                "camelot": result.camelot,
                "chroma": [float(v) for v in result.chroma],
                "updated_at": time.time(),
            }

    def _set_tempo_result(self, result) -> None:
        with self._lock:
            self._state["tempo"] = {
                "bpm": float(result.bpm),
                "confidence": float(result.confidence),
            }

    def _set_chord(self, chord: str) -> None:
        with self._lock:
            self._state["chord"] = chord

    def _is_running(self) -> bool:
        with self._lock:
            return bool(self._state["running"])

    def _fail(self, message: str) -> None:
        with self._lock:
            self._state["error"] = message
            self._state["running"] = False

    def _engine_failure(self, exc: BaseException) -> None:
        """Record one failed `engine.process` call.

        Fires `self._fail(...)` (and requests a stream stop) only on the 5th
        consecutive failure, so a transient glitch does not kill the run while
        a persistent torch/demucs error cannot stay silent forever.
        """
        self._engine_failures += 1
        if self._engine_failures >= 5:
            reason = str(exc) or repr(exc)
            self._fail(f"แยกเสียงไม่สำเร็จ: {reason} — หยุดเล่นแล้ว")
            self._stop_event.set()

    def _engine_ok(self) -> None:
        self._engine_failures = 0

    def device_lists(self) -> dict:
        """Split the device table into capture/playback candidates.

        `error` is added when the audio library itself is missing, with the
        command that fixes it.
        """
        problem = None
        try:
            if self._stage is not None:
                rows, problem = self._stage.devices()
            else:
                rows = realtime.list_devices()
        except SetupProblem as exc:
            rows, problem = [], str(exc)
        except Exception:
            rows = []
        with self._lock:
            self._state["devices"] = rows
        return {
            "input": [r for r in rows if r.get("inputs", 0) > 0],
            "output": [r for r in rows if r.get("outputs", 0) > 0],
            **({"error": problem} if problem else {}),
        }

    def index_html(self) -> bytes:
        if self._index_html is None:
            self._index_html = (WEB_DIR / "index.html").read_bytes()
        return self._index_html

    def overlay_html(self) -> bytes:
        if not hasattr(self, "_overlay_html") or self._overlay_html is None:
            self._overlay_html = (WEB_DIR / "overlay.html").read_bytes()  # type: ignore[attr-defined]
        return self._overlay_html  # type: ignore[attr-defined]

    # -- API -----------------------------------------------------------
    def api_config(self, body: dict) -> tuple[int, dict]:
        """Partial config update; rejected with 409 while running."""
        updates: dict = {}
        if "capture" in body:
            updates["capture"] = str(body["capture"])
        if "output" in body:
            updates["output"] = str(body["output"])
        if "engine" in body:
            kind = str(body["engine"]).lower()
            if kind not in ENGINES:
                return 400, {"error": (
                    f"เอนจิน {body['engine']!r} ไม่ถูกต้อง "
                    f"(เลือกจาก: {', '.join(ENGINES)})")}
            updates["engine"] = kind
        if "vocal_level" in body:
            try:
                level = float(body["vocal_level"])
            except (TypeError, ValueError):
                return 400, {"error": "ระดับเสียงร้องต้องเป็นตัวเลข 0-100"}
            if level > 1.0:  # accept percent as well as 0..1
                level /= 100.0
            updates["vocal_level"] = float(np.clip(level, 0.0, 1.0))
        if "bass_hz" in body:
            try:
                bass = float(body["bass_hz"])
            except (TypeError, ValueError):
                return 400, {"error": "ความถี่เบสต้องเป็นตัวเลข"}
            if bass <= 0:
                return 400, {"error": "ความถี่เบสต้องมากกว่า 0 Hz"}
            updates["bass_hz"] = bass
        if "mono_guard" in body:
            updates["mono_guard"] = bool(body["mono_guard"])
        # The running check and the write share one lock hold, so a start
        # that lands in between cannot mutate config under a live engine.
        with self._lock:
            if self._state["running"]:
                return 409, {
                    "error": ("กำลังเล่นอยู่ กรุณากดหยุดก่อนเปลี่ยน"
                              "การตั้งค่า"),
                    "state": self.snapshot_locked(),
                }
            self._state.update(updates)
            return 200, self.snapshot_locked()

    def api_live(self, body: dict) -> tuple[int, dict]:
        """Change the vocal cut of the live sound, also while it is running.

        Everything else about a run (devices, engine) still needs a stop first,
        see `api_config`.
        """
        try:
            level = float(body["vocal_level"])
        except (KeyError, TypeError, ValueError):
            level = math.nan
        if not 0.0 <= level <= 1.0:
            return 400, {"error": "ระดับตัดเสียงร้องต้องเป็นตัวเลข 0 ถึง 1"}
        with self._lock:
            self._state["vocal_level"] = level
            if self._engine is not None:
                self._engine.set_vocal_level(level)
        return 200, {"vocal_level": level}

    def api_demo(self, body: dict) -> tuple[int, dict]:
        """Show another scene of the invented queue (`karaokelive ui --demo`)."""
        if self._stage is None:
            return 404, {"error": "ใช้ได้เฉพาะ karaokelive ui --demo"}
        scene = body.get("scene")
        if scene not in DEMO_SCENES:
            return 400, {"error": f"ไม่รู้จักฉาก (เลือกจาก: {', '.join(DEMO_SCENES)})"}
        self.stop_audio()
        self.api_queue_stop()
        with self._jobs_lock:
            for job in self._jobs.values():
                job["cancel"].set()
            self._jobs.clear()
        self._hold_shift(self._stage.fill(scene))
        chosen = scene != "no_devices" and scene != "no_library"
        with self._lock:
            self._state.update(
                demo_scene=scene, error=self._stage.error(), range_fit=None,
                key=_empty_key(), tempo=None, chord=None,
                capture=DEMO_CAPTURE if chosen else "",
                output=DEMO_OUTPUT if chosen else "")
        self._resume_shifts()
        self._sync_queue()
        return 200, self.snapshot()

    def _hold_shift(self, held: tuple[str, int] | None) -> None:
        """Show one invented song as still having its new key rendered."""
        if held is None:
            return
        item_id, semitones = held
        with self._jobs_lock:
            self._jobs[item_id] = {"semitones": semitones,
                                   "state": "rendering", "error": None,
                                   "cancel": threading.Event()}

    def _after_sample_render(self, item_id: str) -> None:
        """What the worker does for a real song once it turns ready."""
        item = self.setlist.get(item_id)
        if item is None:
            return
        if item.auto_fit and item.song_low is not None:
            self.setlist.set_transpose(
                item_id, auto_shift(item.song_low, item.song_high,
                                    _demo_profile()), auto_fit=True)
        self._request_shift(item_id)

    def _stems_snapshot_locked(self) -> dict:
        """Copy of `state["stems"]`; caller must hold the lock."""
        stems = self._state.get("stems") or {}
        loop = stems.get("loop")
        return {"available": bool(stems.get("available", False)),
                "drums": float(stems.get("drums", 1.0)),
                "vocals": float(stems.get("vocals", 1.0)),
                "loop": dict(loop) if isinstance(loop, dict) else None}

    def snapshot_locked(self) -> dict:
        """Copy of state; caller must hold the lock (see `api_config`)."""
        st = self._state
        tempo = st["tempo"]
        now = st.get("now_playing")
        if not st.get("demo"):
            # Pick up profiles saved by `karaokelive range` while running.
            st["profile"] = _profile_payload()
        range_fit = st.get("range_fit")
        profile = st.get("profile")
        return {**st, "meters": dict(st["meters"]),
                "key": dict(st["key"]),
                "tempo": dict(tempo) if tempo is not None else None,
                "devices": list(st["devices"]),
                "queue": [dict(item) for item in st.get("queue", [])],
                "now_playing": dict(now) if now is not None else None,
                "stems": self._stems_snapshot_locked(),
                "range_fit": (dict(range_fit)
                              if isinstance(range_fit, dict) else None),
                "profile": (dict(profile)
                            if isinstance(profile, dict) else None)}

    def api_start(self) -> tuple[int, dict]:
        """Start processing; 400 (Thai) when no device can be resolved."""
        if self._is_running():
            return 200, self.snapshot()
        self.stop_audio()
        with self._lock:
            capture = self._state["capture"]
            output = self._state["output"]
        problem = (self._stage.start_problem()
                   if self._stage is not None else None)
        if problem is not None:
            self._fail(problem)
            return 400, {"error": problem, "devices": self.device_lists()}
        if not self.demo:
            if not capture or not output:
                devices = self.device_lists()
                msg = devices.get("error") or (
                    "กรุณาเลือกอุปกรณ์รับเสียงและอุปกรณ์เล่นเสียงก่อนกดเริ่ม")
                self._fail(msg)
                return 400, {"error": msg, "devices": devices}
            try:
                self._in_dev = realtime.find_device(capture, want_input=True)
                self._out_dev = realtime.find_device(output, want_input=False)
            except (realtime.DeviceNotFound, SetupProblem) as exc:
                msg = str(exc)
                self._fail(msg)
                return 400, {"error": msg, "devices": self.device_lists()}
            except Exception as exc:
                msg = f"เริ่มเล่นไม่สำเร็จ: {type(exc).__name__}"
                self._fail(msg)
                return 400, {"error": msg, "devices": self.device_lists()}
        self.api_queue_stop()  # one source at a time: live replaces the queue
        self._engine_failures = 0  # per-run counter (see _engine_failure)
        with self._lock:
            self._state.update({
                "running": True,
                "error": None,
                "meters": {"in_db": MIN_DB, "out_db": MIN_DB},
                "key": _empty_key(),
                "tempo": None,
                "chord": None,
                "range_fit": _demo_range_fit() if self.demo else None,
                "latency_ms": BLOCKSIZE / SAMPLE_RATE * 1000.0,
            })
        self._stop_event.clear()
        worker = threading.Thread(target=self.process_loop,
                                  name="panel-audio", daemon=True)
        with self._lock:
            self._worker = worker
        worker.start()
        return 200, self.snapshot()

    def api_stop(self) -> tuple[int, dict]:
        self.stop_audio()
        return 200, self.snapshot()

    # -- queue ---------------------------------------------------------
    def api_queue_add(self, body: dict) -> tuple[int, dict]:
        """Queue `body["source"]`; 400 (Thai) on duplicates/missing files."""
        source = str(body.get("source") or "").strip()
        title = body.get("title")
        title = str(title).strip() if title is not None else None
        if not source:
            return 400, {"error": "กรุณาระบุไฟล์เพลง (source)"}
        try:
            item = self.setlist.add(source, title=title or None)
        except ValueError:
            return 400, {"error": "เพลงนี้อยู่ในคิวแล้ว"}
        self._sync_queue()
        return 200, {"item": self._row(item, self._profile())}

    def api_queue_remove(self, body: dict) -> tuple[int, dict]:
        """Drop one queue item; 400 (Thai) when the id is missing."""
        item_id = str(body.get("id") or "").strip()
        if not item_id:
            return 400, {"error": "กรุณาระบุรหัสเพลง (id)"}
        if item_id == self._now_playing_id():
            self.api_queue_stop()
        item = self.setlist.get(item_id)
        self.setlist.remove(item_id)
        with self._jobs_lock:
            job = self._jobs.pop(item_id, None)
        if job is not None:
            job["cancel"].set()
        if item is not None and item.stems:
            with self._adopt_lock:
                transpose.prune_shifts(item.stems, keep=set())
        self._sync_queue()
        return 200, {"items": self.snapshot()["queue"]}

    def api_queue_edit(self, body: dict) -> tuple[int, dict]:
        """Rename a queued song: `title`, `artist` or both."""
        item_id = str(body.get("id") or "").strip()
        if not item_id:
            return 400, {"error": "กรุณาระบุรหัสเพลง (id)"}
        given = {k: body[k] for k in ("title", "artist") if k in body}
        if not given or not all(isinstance(v, str) for v in given.values()):
            return 400, {"error": 'ต้องส่ง "title" หรือ "artist" เป็นข้อความ'}
        try:
            item = self.setlist.set_details(item_id, **given)
        except KeyError:
            return 404, {"error": "ไม่พบเพลงนี้ในคิว"}
        except ValueError as exc:
            return 400, {"error": str(exc)}
        with self._lock:
            now = self._state.get("now_playing")
            if isinstance(now, dict) and now.get("id") == item_id:
                self._state["now_playing"] = {**now, "title": item.title,
                                              "artist": item.artist}
        self._sync_queue()
        return 200, {"item": self._row(item, self._profile())}

    def api_queue_move(self, body: dict) -> tuple[int, dict]:
        """Move a song `before` or `after` another one."""
        item_id = str(body.get("id") or "").strip()
        place = {k: body[k] for k in ("before", "after") if k in body}
        if (not item_id or len(place) != 1 or item_id in place.values()
                or not all(isinstance(v, str) and v for v in place.values())):
            return 400, {"error": ('ต้องส่ง "id" และ "before" หรือ "after" '
                                   "(รหัสของอีกเพลง) อย่างใดอย่างหนึ่ง")}
        try:
            self.setlist.move(item_id, **place)
        except KeyError:
            return 404, {"error": "ไม่พบเพลงนี้ในคิว"}
        self._sync_queue()
        return 200, {"items": self.snapshot()["queue"]}

    def api_queue_retry(self, body: dict) -> tuple[int, dict]:
        """Separate a failed song again, keeping its place, name and key."""
        item_id = str(body.get("id") or "").strip()
        if not item_id:
            return 400, {"error": "กรุณาระบุรหัสเพลง (id)"}
        item = self.setlist.get(item_id)
        if item is None:
            return 404, {"error": "ไม่พบเพลงนี้ในคิว"}
        refused = 409, {"error": "ลองแยกใหม่ได้เฉพาะเพลงที่แยกไม่สำเร็จ"}
        if item.status != "failed":
            return refused
        if "://" not in item.source and not os.path.isfile(item.source):
            return 400, {"error": f"ไม่พบไฟล์เพลง: {item.source}"}
        try:
            item = self.setlist.retry(item_id)
        except KeyError:
            return 404, {"error": "ไม่พบเพลงนี้ในคิว"}
        except ValueError:
            return refused
        self._sync_queue()
        return 200, {"item": self._row(item, self._profile())}

    def api_queue_run(self) -> tuple[int, dict]:
        """Start the pre-render worker (reused while it is alive)."""
        if self._stage is not None:
            self._stage.run()
            self._sync_queue()
            return 200, {"started": True}
        worker = self.prerender
        if worker is None or not worker.is_alive():
            worker = PrerenderWorker(
                self.setlist, str(default_state_dir() / "stems"), poll_s=1.0,
                on_shift=self._request_shift, report_progress=True)
            worker.start()
            self.prerender = worker
        return 200, {"started": True}

    def _stem_paths(self, item) -> dict[str, str] | None:
        """The four stem paths when `item` carries all of them, else `None`."""
        stems = getattr(item, "stems", None)
        if not isinstance(stems, dict):
            return None
        if not all(stems.get(name) for name in STEM_NAMES):
            return None
        return {name: str(stems[name]) for name in STEM_NAMES}

    # -- key shift -----------------------------------------------------
    def _profile(self) -> Profile | None:
        if self.demo:
            return _demo_profile()
        try:
            return Profile.load()
        except Exception:
            return None

    def _row(self, item, profile: Profile | None) -> dict:
        """One queue row for `/api/queue` and `/api/state`.

        `transpose_state` is derived here from the item, the files on disk and
        the job registry: "off" (nothing to shift), "rendering", "ready",
        "failed" or "missing" (wanted, but not rendered and not queued).
        """
        key = camelot = key_label = target_label = target_camelot = None
        if item.key and item.mode:
            try:
                key, camelot = transpose_key(item.key, item.mode, 0)
                tonic, target_camelot = transpose_key(item.key, item.mode,
                                                      item.transpose)
                key_label = f"{key} {item.mode}"
                target_label = f"{tonic} {item.mode}"
            except ValueError:
                camelot = target_camelot = None
        stems = self._stem_paths(item) if item.status == "ready" else None
        suggested = None
        if (stems is not None and profile is not None
                and item.song_low is not None and item.song_high is not None):
            suggested = auto_shift(item.song_low, item.song_high, profile)
        state, error = "off", None
        if stems is not None and item.transpose:
            with self._jobs_lock:
                job = dict(self._jobs.get(item.id) or {})
            if job.get("semitones") != item.transpose:
                job = {}
            if job.get("state") == "rendering":
                state = "rendering"
            elif transpose.shifted_stem_paths(stems, item.transpose):
                state = "ready"
            elif job.get("state") == "failed":
                state, error = "failed", job.get("error")
            else:
                state = "missing"
        return {**_item_payload(item),
                "four_stems": stems is not None,
                "transpose": item.transpose, "auto_fit": item.auto_fit,
                "key_label": key_label, "target_key_label": target_label,
                "camelot": camelot, "target_camelot": target_camelot,
                "suggested_shift": suggested,
                "transpose_state": state, "transpose_error": error,
                "transpose_method": (transpose.DEFAULT_METHOD
                                     if state == "ready" else None),
                "fit": self._row_fit(item, profile),
                "progress": self._row_progress(item)}

    def _row_fit(self, item, profile: Profile | None) -> dict | None:
        """The song against the singer's range, at its wanted key."""
        if profile is None or item.song_low is None or item.song_high is None:
            return None
        low = item.song_low + item.transpose
        high = item.song_high + item.transpose
        payload = _range_fit_payload(low, high, profile)
        payload["song_notes"] = f"{midi_to_name(low)}-{midi_to_name(high)}"
        return payload

    def _row_progress(self, item) -> dict | None:
        """How far this panel is with separating `item`, when it is."""
        if item.status != "rendering":
            return None
        if self._stage is not None:
            return self._stage.progress(item.id)
        worker = self.prerender
        if worker is None or not worker.is_alive():
            return None
        work = worker.progress()
        if work is None or work["id"] != item.id:
            return None
        return {"percent": work["percent"],
                "elapsed_s": round(work["elapsed_s"], 1)}

    def _item_key(self, item, shift: int) -> dict:
        """`state["key"]` while a queued song plays `shift` semitones away."""
        if not (item.key and item.mode):
            return {**_empty_key(), "source": "item"}
        try:
            tonic, camelot = transpose_key(item.key, item.mode, shift)
        except ValueError:
            return {**_empty_key(), "source": "item"}
        return {"key": tonic, "mode": item.mode, "confidence": None,
                "camelot": camelot, "chroma": None, "updated_at": time.time(),
                "source": "item", "transpose": shift}

    def _item_range_fit(self, item, shift: int) -> dict | None:
        """Range advice for a queued song as it sounds, `shift` included."""
        low, high = item.song_low, item.song_high
        approximate = False
        if low is None or high is None:  # not analysed at render time
            if self.demo:
                return _demo_range_fit()
            try:  # never let range estimation break queue playback
                found = estimate_song_range(item.id, self.setlist)
            except Exception:
                found = None
            if found is None:
                return None
            low, high = found["song_low"], found["song_high"]
            approximate = found["approximate"]
        profile = self._profile()
        if profile is None:
            return None
        low, high = low + shift, high + shift
        payload = _range_fit_payload(low, high, profile)
        if payload is not None:
            payload["song_notes"] = f"{midi_to_name(low)}-{midi_to_name(high)}"
            payload["approximate"] = approximate
        return payload

    def api_queue_transpose(self, body: dict) -> tuple[int, dict]:
        """Change the wanted key of a queued song; see the module docstring."""
        item_id = str(body.get("id") or "").strip()
        if not item_id:
            return 400, {"error": "กรุณาระบุรหัสเพลง (id)"}
        item = self.setlist.get(item_id)
        if item is None:
            return 404, {"error": "ไม่พบเพลงนี้ในคิว"}
        if item.status == "failed":
            return 409, {"error": "เพลงนี้แยกเสียงไม่สำเร็จ เลื่อนคีย์ไม่ได้"}
        if item.status == "ready" and self._stem_paths(item) is None:
            return 409, {"error": ("เพลงนี้ไม่ได้แยกเป็น 4 สเต็ม — "
                                   "ลบแล้วเพิ่มใหม่เพื่อเลื่อนคีย์")}
        low, high = transpose.PANEL_RANGE
        wrong = {"error": (f'ต้องส่ง "semitones" เป็นจำนวนเต็ม {low} ถึง +{high} '
                           'หรือ "auto": true อย่างใดอย่างหนึ่ง')}
        if "auto" in body:
            if body["auto"] is not True or "semitones" in body:
                return 400, wrong
            profile = self._profile()
            if profile is None:
                return 400, {"error": ("ยังไม่ได้ตั้งช่วงเสียง "
                                       "(karaokelive range)")}
            if item.song_low is None or item.song_high is None:
                return 400, {"error": (
                    "ยังไม่รู้ช่วงเสียงของเพลงนี้ — ต้องแยกเสียงให้เสร็จก่อน "
                    "(เพลงที่แยกไว้ก่อนหน้า: ลบแล้วเพิ่มใหม่)")}
            shift = auto_shift(item.song_low, item.song_high, profile)
        else:
            shift = body.get("semitones")
            if type(shift) is not int or not low <= shift <= high:
                return 400, wrong
        try:
            self.setlist.set_transpose(item_id, shift,
                                       auto_fit="auto" in body)
        except KeyError:
            return 404, {"error": "ไม่พบเพลงนี้ในคิว"}
        self._apply_transpose(item_id)
        item = self.setlist.get(item_id)
        if item is None:
            return 404, {"error": "ไม่พบเพลงนี้ในคิว"}
        return 200, {"item": self._row(item, self._profile())}

    def _apply_transpose(self, item_id: str) -> None:
        """Act on a new wish: switch at once if the files exist, else render."""
        item = self.setlist.get(item_id)
        stems = (self._stem_paths(item)
                 if item is not None and item.status == "ready" else None)
        if stems is not None:
            if transpose.shifted_stem_paths(stems, item.transpose):
                with self._jobs_lock:
                    self._jobs.pop(item_id, None)
                error = self._adopt(item_id)
                if error:
                    self._set(error=error)
            else:
                self._request_shift(item_id)
        self._sync_queue()

    def _request_shift(self, item_id: str) -> None:
        """Queue a render of the item's wanted shift (once per wish)."""
        item = self.setlist.get(item_id)
        if (item is None or item.status != "ready" or not item.transpose
                or self._stem_paths(item) is None):
            return
        with self._jobs_lock:
            if self._closing:
                return  # the wish is saved; the next start renders it
            job = self._jobs.get(item_id)
            if (job is not None and job["state"] == "rendering"
                    and job["semitones"] == item.transpose):
                return
            job = {"semitones": item.transpose, "state": "rendering",
                   "error": None, "cancel": threading.Event()}
            self._jobs[item_id] = job
            if self._runner is None:
                self._runner = _ShiftRunner()
            self._runner.submit(functools.partial(self._run_shift, item_id, job),
                                job["cancel"])
        self._sync_queue()

    def _run_shift(self, item_id: str, job: dict) -> None:
        """Job thread: render one wish unless a newer one replaced it."""
        with self._jobs_lock:
            if self._jobs.get(item_id) is not job:
                return
        item = self.setlist.get(item_id)
        stems = self._stem_paths(item) if item is not None else None
        error = None
        if stems is not None:
            try:
                transpose.shift_stems(stems, job["semitones"],
                                      cancel=job["cancel"])
                error = self._adopt(item_id)
            except transpose.ShiftCancelled:
                pass  # closing, or the song was removed
            except Exception as exc:  # shown on the row, song stays playable
                error = str(exc) or type(exc).__name__
            if self.setlist.get(item_id) is None:
                # Removed while rendering: nobody else will delete these.
                with self._adopt_lock:
                    transpose.prune_shifts(stems, keep=set())
        with self._jobs_lock:
            if self._jobs.get(item_id) is job:
                if error:
                    job.update(state="failed", error=error[:300])
                else:
                    del self._jobs[item_id]
        self._sync_queue()

    def _adopt(self, item_id: str) -> str | None:
        """Move a playing song to its wanted files and drop unused shifts.

        Returns a Thai message when the player could not switch.
        """
        with self._adopt_lock:
            item = self.setlist.get(item_id)
            stems = self._stem_paths(item) if item is not None else None
            if stems is None:
                return None
            wanted = transpose.shifted_stem_paths(stems, item.transpose)
            keep = {item.transpose}
            with self._lock:
                player = self._player
            if isinstance(player, StemPlayback) and player.item_id == item_id:
                if wanted is not None and player.shift != item.transpose:
                    try:
                        player.retarget(wanted)
                    except (ValueError, OSError) as exc:
                        return f"สลับคีย์ระหว่างเล่นไม่ได้ ({exc})"
                    player.shift = item.transpose
                    key = self._item_key(item, player.shift)
                    fit = self._item_range_fit(item, player.shift)
                    with self._lock:
                        now = self._state.get("now_playing")
                        if self._player is player and now is not None:
                            self._state.update({
                                "now_playing": {**now,
                                                "transpose": player.shift},
                                "key": key, "range_fit": fit})
                keep.add(player.shift)
            transpose.prune_shifts(stems, keep)
        return None

    def _resume_shifts(self) -> None:
        """At server start: clear what a killed run left half written, and render
        wanted shifts whose files are not there.
        """
        for item in self.setlist.items():
            stems = self._stem_paths(item) if item.status == "ready" else None
            if stems is None:
                continue
            transpose.remove_stale_work(stems)
            if (item.transpose
                    and not transpose.shifted_stem_paths(stems, item.transpose)):
                self._request_shift(item.id)

    @property
    def rendering_shifts(self) -> bool:
        """True while a key shift is rendering or waiting its turn."""
        with self._jobs_lock:
            return any(job["state"] == "rendering" for job in self._jobs.values())

    def _drop_item_readouts_locked(self) -> None:
        """Forget what was said about a song that is no longer playing."""
        if self._state["key"].get("source") == "item":
            self._state.update(key=_empty_key(), tempo=None, chord=None,
                               range_fit=None)

    def api_queue_play(self, body: dict) -> tuple[int, dict]:
        """Play a `ready` item; live engine is bypassed.

        Items with four stems play through a `StemPlayback` (per-stem gains
        and a loop, driven by `/api/playback`); anything else falls back to
        the `FilePlayer` mix. Returns 404 when the id is unknown, 409 (Thai)
        when the item is not ready yet or has failed, and 400 when something
        else is playing or the stream cannot be opened.
        """
        item_id = str(body.get("id") or "").strip()
        if not item_id:
            return 400, {"error": "กรุณาระบุรหัสเพลง (id)"}
        gains = {"drums": 1.0, "vocals": 1.0}
        for stem in gains:
            if stem not in body:
                continue
            try:
                gains[stem] = float(body[stem])
            except (TypeError, ValueError):
                gains[stem] = math.nan
            if not 0.0 <= gains[stem] <= 1.0:
                return 400, {"error": "ระดับเสียงกลอง/เสียงร้องต้องอยู่ระหว่าง 0 ถึง 1"}
        item = self.setlist.get(item_id)
        if item is None:
            return 404, {"error": "ไม่พบเพลงนี้ในคิว"}
        if item.status == "failed":
            return 409, {"error": f"แยกเสียงไม่สำเร็จ ({item.error or 'ดูรายละเอียดในคิว'})"}
        stem_paths = self._stem_paths(item) if item.status == "ready" else None
        if item.status != "ready" or (stem_paths is None
                                      and not item.instrumental):
            label = _QUEUE_STATUS_TH.get(item.status, item.status)
            return 409, {"error": f"เพลงนี้ยังไม่พร้อม (สถานะ: {label})"}
        with self._lock:
            if self._state["now_playing"] is not None:
                return 400, {"error": "กำลังเล่นเพลงอื่นอยู่ กรุณากดหยุดก่อน"}
        with self._lock:
            output = self._state["output"]
        # Held from choosing the files until the player is published, so a
        # finishing key job can neither delete them nor miss this player.
        with self._adopt_lock:
            item = self.setlist.get(item_id) or item
            shift = 0
            if stem_paths is not None:
                files = stem_paths
                if item.transpose:
                    shifted = transpose.shifted_stem_paths(stem_paths,
                                                           item.transpose)
                    if shifted is not None:
                        files, shift = shifted, item.transpose
                if self._stage is not None:
                    player: FilePlayer | StemPlayer = _SamplePlayback(
                        self, item.id, item.title, files, self.demo, output,
                        length_s=item.duration_s or 200.0,
                        problem=self._stage.problem())
                else:
                    player = StemPlayback(
                        self, item.id, item.title, files, self.demo, output)
                player.shift = shift
                for stem, value in gains.items():
                    player.set_gain(stem, value)
                try:
                    duration_s = float(item.duration_s) if item.duration_s else 0.0
                except Exception:
                    duration_s = 0.0
                if not duration_s or duration_s <= 0:
                    duration_s = player.duration_s
                if not duration_s or duration_s <= 0:
                    try:
                        player.stop()
                    except Exception:
                        pass
                    if isinstance(player, StemPlayer):
                        try:
                            player.close()
                        except Exception:
                            pass
                    return 400, {"error": "อ่านความยาวเพลงไม่ได้ กรุณาลองใหม่อีกครั้ง"}
            else:
                assert item.instrumental is not None
                if not os.path.exists(item.instrumental):
                    return 400, {"error": "ไม่พบไฟล์เสียงที่แยกไว้ กรุณารันแยกเสียงใหม่"}
                try:
                    duration_s = float(item.duration_s) \
                        if item.duration_s else self._probe_duration(item.instrumental)
                except Exception:
                    duration_s = 0.0
                if not duration_s or duration_s <= 0:
                    return 400, {"error": "อ่านความยาวเพลงไม่ได้ กรุณาลองใหม่อีกครั้ง"}
                player = FilePlayer(self, item.id, item.title, item.instrumental,
                                    duration_s, self.demo, output)
            # Switch to file playback first: the player thread only advances
            # a `now_playing` row that already exists, so the state must be
            # in place before `start()` lets the thread tick. The live
            # `vocal_level` is left alone; a queued song has its own vocal
            # fader (`stems.vocals`).
            self.stop_audio()
            range_fit = self._item_range_fit(item, shift)
            key = self._item_key(item, shift)
            with self._lock:
                self._state.update({
                    "tempo": _item_tempo(item),
                    "chord": None,  # chords are only heard on live sound
                    "running": False,
                    "error": None,
                    "now_playing": {"id": item.id, "title": item.title,
                                    "artist": item.artist,
                                    "original_key": _shifted_key(item, 0),
                                    "position_s": 0.0,
                                    "duration_s": duration_s,
                                    "transpose": shift},
                    "stems": ({"available": True, **gains, "loop": None}
                              if stem_paths is not None else _empty_stems()),
                    "key": key,
                    "range_fit": range_fit,
                })
                self._player = player
        error = player.start()
        if error is not None:
            try:
                player.stop()
            except Exception:
                pass
            with self._lock:
                if self._player is player:
                    self._player = None
                self._state["now_playing"] = None
                self._state["stems"] = _empty_stems()
                self._state["error"] = error
                self._drop_item_readouts_locked()
            return 400, {"error": error}
        if stem_paths is not None and item.transpose != shift:
            self._request_shift(item.id)  # original key until it is ready
        return 200, self.snapshot()

    def api_playback(self, body: dict) -> tuple[int, dict]:
        """Live stem mixing: gains plus a 4-bar loop; 409 without stems.

        `body` carries the panel's full values (`drums`/`vocals` in 0..1 and
        `loop_bars` 4 or 0) so a stale toggle can never desync the server.
        `loop_bars == 4` loops four bars snapped DOWN to the bar grid from the
        item's `bpm`; `0` clears the loop. Returns the new `stems` block.
        """
        if not isinstance(body, dict):
            return 400, {"error": "ข้อมูล playback ต้องเป็น JSON object"}
        with self._lock:
            player = self._player
            now = self._state.get("now_playing")
            stems = self._stems_snapshot_locked()
        if (player is None or now is None or not stems["available"]
                or not isinstance(player, StemPlayer)):
            return 409, {"error": "ยังไม่มีเพลงแบบแยกสเต็มกำลังเล่น"}
        try:
            drums = float(body.get("drums", stems["drums"]))
            vocals = float(body.get("vocals", stems["vocals"]))
        except (TypeError, ValueError):
            return 400, {"error": "ระดับเสียงกลอง/เสียงร้องต้องเป็นตัวเลข 0-1"}
        if not 0.0 <= drums <= 1.0 or not 0.0 <= vocals <= 1.0:
            return 400, {"error": "ระดับเสียงกลอง/เสียงร้องต้องอยู่ระหว่าง 0 ถึง 1"}
        current_bars = 0
        current_loop = stems["loop"]
        if isinstance(current_loop, dict) and current_loop.get("active"):
            try:
                current_bars = int(current_loop.get("bars", 4))
            except (TypeError, ValueError):
                current_bars = 4
        try:
            loop_bars = int(body.get("loop_bars", current_bars))
        except (TypeError, ValueError):
            return 400, {"error": "วนลูปได้เฉพาะ 0 หรือ 4 ห้อง"}
        if loop_bars not in (0, 4):
            return 400, {"error": "วนลูปได้เฉพาะ 0 หรือ 4 ห้อง"}
        loop: dict | None = None
        if loop_bars == 4:
            try:
                item = self.setlist.get(str(now.get("id") or ""))
            except Exception:
                item = None
            bpm = getattr(item, "bpm", None) if item is not None else None
            try:
                bpm_f = float(bpm) if bpm is not None else 0.0
            except (TypeError, ValueError):
                bpm_f = 0.0
            if bpm_f <= 0:
                return 400, {"error": "เพลงนี้ไม่มีข้อมูลจังหวะ (bpm) วนลูปไม่ได้"}
            try:
                position = float(player.position_s)
            except Exception:
                position = 0.0
            start_s, end_s = _snap_loop(position, bpm_f, loop_bars)
            try:
                player.set_loop(start_s, end_s)
            except Exception as exc:
                return 400, {"error": f"ตั้งวนลูปไม่ได้ ({exc})"}
            loop = {"active": True, "start_s": float(start_s),
                    "end_s": float(end_s), "bars": loop_bars}
        else:
            try:
                player.set_loop(None, None)
            except Exception as exc:
                return 400, {"error": f"ยกเลิกวนลูปไม่ได้ ({exc})"}
        try:
            player.set_gain("drums", drums)
            player.set_gain("vocals", vocals)
        except Exception as exc:
            return 400, {"error": f"ปรับเสียงสเต็มไม่ได้ ({exc})"}
        with self._lock:
            self._state["stems"] = {"available": True, "drums": float(drums),
                                    "vocals": float(vocals), "loop": loop}
            return 200, self._stems_snapshot_locked()

    def api_panic(self) -> tuple[int, dict]:
        """Silence everything: stop playback and the live run, clear errors.

        Records `panicked_at` and returns 200; start/queue-play work again
        immediately afterwards.
        """
        self.stop_audio()
        self.api_queue_stop()
        with self._lock:
            self._state["error"] = None
            self._state["panicked_at"] = time.time()
        return 200, self.snapshot()

    def api_queue_stop(self) -> tuple[int, dict]:
        """Stop file playback; `now_playing` becomes null."""
        with self._lock:
            player, self._player = self._player, None
        if player is not None:
            try:
                player.stop()
            except Exception:
                pass
            if isinstance(player, StemPlayer):
                try:
                    player.close()
                except Exception:
                    pass
        with self._lock:
            self._state["now_playing"] = None
            self._state["stems"] = _empty_stems()
            self._state["meters"] = {"in_db": MIN_DB, "out_db": MIN_DB}
            self._drop_item_readouts_locked()
        return 200, self.snapshot()

    @staticmethod
    def _probe_duration(path: str) -> float:
        try:
            return float(audio_io.probe(path).duration_s)
        except Exception:
            return 0.0

    def _now_playing_id(self) -> str | None:
        with self._lock:
            now = self._state.get("now_playing")
            return now.get("id") if isinstance(now, dict) else None

    def _now_playing_position(self, item_id: str) -> float:
        """Current `now_playing.position_s` for `item_id` (0 when not live)."""
        with self._lock:
            now = self._state.get("now_playing")
            if isinstance(now, dict) and now.get("id") == item_id:
                try:
                    return max(0.0, float(now.get("position_s") or 0.0))
                except (TypeError, ValueError):
                    return 0.0
            return 0.0

    def _sync_stem_position(self, player: StemPlayer, item_id: str,
                            finished: bool, block=None) -> bool:
        """Mirror a stem player's position into `now_playing`.

        `finished` comes from the driver (end of song with no loop); a loop
        wraps inside the player so it never finishes. Returns True when the
        driver should exit (finished or superseded).
        """
        with self._lock:
            now = self._state.get("now_playing")
            if now is None or now.get("id") != item_id:
                return True  # superseded or stopped; let the driver exit
            if finished:
                self._state["now_playing"] = None
                self._drop_item_readouts_locked()
                if self._player is player:
                    self._player = None
            else:
                try:
                    position = max(0.0, float(player.position_s))
                except Exception:
                    position = float(now.get("position_s") or 0.0)
                self._state["now_playing"] = {**now,
                                              "position_s": position}
                if block is not None:
                    self._state["meters"] = {
                        "in_db": MIN_DB,
                        "out_db": _db(np.asarray(block))}
            return finished

    def _advance_playback(self, delta_s: float, loop: bool,
                          item_id: str, block=None) -> bool:
        """Advance `now_playing.position_s`; returns True when finished."""
        with self._lock:
            now = self._state.get("now_playing")
            if now is None or now.get("id") != item_id:
                return True  # superseded or stopped; let the player exit
            duration = float(now.get("duration_s") or 0.0)
            position = float(now.get("position_s") or 0.0) + float(delta_s)
            if loop and duration > 0:
                position %= duration
            finished = duration > 0 and position >= duration
            if finished:
                position = duration
            self._state["now_playing"] = {**now, "position_s": position}
            if block is not None:
                self._state["meters"] = {"in_db": MIN_DB,
                                         "out_db": _db(np.asarray(block))}
            ended = finished and not loop
            if ended:
                self._state["now_playing"] = None
                self._drop_item_readouts_locked()
        if ended:
            with self._lock:
                player = self._player
                if player is None or player.item_id != item_id:
                    # Superseded: another song started after this block was
                    # queued; leave the new player alone.
                    return ended
                self._player = None
            if player is not None:
                try:
                    player.stop()
                except Exception:
                    pass
        return ended

    def stop_audio(self) -> None:
        """Signal the worker to stop and wait for it (safe when idle)."""
        self._stop_event.set()
        with self._lock:
            self._state["running"] = False
            worker = self._worker
            self._worker = None
        if worker and worker.is_alive() \
                and worker is not threading.current_thread():
            worker.join(timeout=5)

    # -- audio worker --------------------------------------------------
    def process_loop(self) -> None:
        """Worker thread: open the stream and process until stopped."""
        if self.demo:
            self._demo_loop()
            return
        try:
            self._run_audio()
        except (realtime.DeviceNotFound, SetupProblem) as exc:
            self._fail(str(exc))
        except Exception as exc:
            self._fail(f"เริ่มเล่นไม่สำเร็จ: {type(exc).__name__}")
        finally:
            with self._lock:
                self._engine = None
                self._state["running"] = False

    def _build_engine(self):
        with self._lock:
            kind = self._state["engine"]
            level = self._state["vocal_level"]
            bass = self._state["bass_hz"]
            guard = self._state["mono_guard"]
        if kind == "center":
            return create_engine("center", SAMPLE_RATE, level,
                                 bass_hz=bass, mono_guard=guard)
        if kind == "demucs":
            require_demucs()  # fail now, not inside the audio callback
        return create_engine(kind, SAMPLE_RATE, level)

    def _run_audio(self) -> None:
        sd = realtime._sd()
        engine = self._build_engine()
        # Reset engine state so a second run never starts with a biquad tail
        # or a half-filled demucs buffer (a no-op for a fresh engine).
        engine.reset()
        with self._lock:  # from here `api_live` reaches the engine
            self._engine = engine
            engine.set_vocal_level(self._state["vocal_level"])
        assert self._in_dev is not None and self._out_dev is not None
        self._set(latency_ms=(engine.latency_frames + BLOCKSIZE)
                  / SAMPLE_RATE * 1000.0)
        detector = RollingKeyDetector(SAMPLE_RATE)
        tempo_detector = RollingTempoDetector(SAMPLE_RATE)
        pending: collections.deque = collections.deque()  # input blocks
        if engine.latency_frames == 0:
            def callback(indata, outdata, frames, _time_info, _status):
                block = np.asarray(indata, dtype=np.float32)
                try:
                    out = np.asarray(engine.process(block), dtype=np.float32)
                    self._engine_ok()
                except Exception as exc:
                    self._engine_failure(exc)
                    out = np.zeros_like(block)
                if out.shape[0] < frames:
                    pad = np.zeros((frames - out.shape[0], out.shape[1]),
                                   dtype=np.float32)
                    out = np.concatenate([out, pad], axis=0)
                outdata[:] = out[:frames]
                self._set_meters(_db(block), _db(outdata))
                pending.append(block.copy())

            with sd.Stream(samplerate=SAMPLE_RATE, blocksize=BLOCKSIZE,
                           device=(self._in_dev, self._out_dev), channels=2,
                           dtype="float32", latency="low", callback=callback):
                self._drain_loop(detector, tempo_detector, pending)
            return

        # Engines with lookahead (demucs): rings + engine worker, mirroring
        # LiveRouter's threaded path; the audio callback only copies.
        ring_in = realtime.Ring.for_engine(engine, BLOCKSIZE)
        ring_out = realtime.Ring.for_engine(engine, BLOCKSIZE)
        # No prefill: the delayed engine already returns latency_frames of
        # silence at the head of its own output, so prefilling would add the
        # delay twice.
        stop = self._stop_event

        def threaded_callback(indata, outdata, frames, _time_info, _status):
            block = np.asarray(indata, dtype=np.float32)
            ring_in.write(block)
            pending.append(block.copy())
            data, _short = ring_out.read(frames)
            self._set_meters(_db(block), _db(data))
            outdata[:] = data

        def engine_worker() -> None:
            while not stop.is_set():
                if ring_in.count >= BLOCKSIZE:
                    blk, _ = ring_in.read(BLOCKSIZE)
                    try:
                        out = engine.process(blk)
                        self._engine_ok()
                    except Exception as exc:
                        self._engine_failure(exc)
                        out = np.zeros_like(blk)
                    ring_out.write(np.asarray(out, dtype=np.float32))
                else:
                    time.sleep(0.002)

        worker = threading.Thread(target=engine_worker, name="panel-engine",
                                  daemon=True)
        worker.start()
        try:
            with sd.Stream(samplerate=SAMPLE_RATE, blocksize=BLOCKSIZE,
                           device=(self._in_dev, self._out_dev), channels=2,
                           dtype="float32", latency="high",
                           callback=threaded_callback):
                self._drain_loop(detector, tempo_detector, pending)
        finally:
            stop.set()
            worker.join(timeout=5)

    def _set_range_fit(self, payload: dict | None) -> None:
        with self._lock:
            self._state["range_fit"] = payload

    def _drain_loop(self, detector: RollingKeyDetector,
                    tempo_detector: RollingTempoDetector,
                    pending: collections.deque) -> None:
        """Feed queued input blocks to the key/tempo detectors until stopped."""
        mix: collections.deque = collections.deque()
        mixed = 0
        since_mix = 0
        need = 8 * SAMPLE_RATE
        every = 4 * SAMPLE_RATE
        window = 8 * SAMPLE_RATE
        while self._is_running() and not self._stop_event.is_set():
            try:
                while True:
                    block = pending.popleft()
                    result = detector.feed(block)
                    if result is not None:
                        self._set_key_result(result)
                    tempo = tempo_detector.feed(block)
                    if tempo is not None:
                        self._set_tempo_result(tempo)
                    try:
                        self._set_chord(estimate_chord(block, SAMPLE_RATE))
                    except Exception:
                        pass
                    try:
                        mono = np.asarray(block, dtype=np.float32)
                        if mono.ndim == 2:
                            mono = mono.mean(axis=1)
                        mono = mono.reshape(-1)
                    except Exception:
                        mono = None
                    if mono is not None and mono.size:
                        mix.append(mono.copy())
                        mixed += len(mono)
                        since_mix += len(mono)
                        while mix and mixed - len(mix[0]) >= window:
                            mixed -= len(mix.popleft())
            except IndexError:
                pass
            if mixed >= need and since_mix >= every:
                since_mix = 0
                try:
                    audio = np.concatenate(list(mix))[-window:]
                    song = estimate_range(audio, SAMPLE_RATE)
                    payload = _range_fit_payload(song.low_midi,
                                                 song.high_midi)
                    if payload is not None:
                        payload["song_notes"] = song.notes
                        payload["approximate"] = True
                        self._set_range_fit(payload)
                except ValueError:
                    pass
                except Exception:
                    pass
            time.sleep(0.05)

    def _demo_loop(self) -> None:
        """Synthesise meters + rotating keys; no audio device needed."""
        index = 0
        chord_index = 0
        bpm = 120.0
        self._set_demo_key(index, 0.82)
        self._set_demo_tempo_chord(bpm, _DEMO_CHORDS[chord_index])
        next_switch = time.time() + 8.0
        next_chord = time.time() + 2.0
        in_db, out_db = -24.0, -26.0
        while self._is_running() and not self._stop_event.is_set():
            now = time.time()
            if now >= next_switch:
                index = (index + 1) % len(_DEMO_KEYS)
                self._set_demo_key(index, 0.6 + 0.35 * random.random())
                next_switch = now + 8.0
            if now >= next_chord:
                chord_index = (chord_index + 1) % len(_DEMO_CHORDS)
                bpm = min(128.0, max(118.0,
                                     bpm + random.uniform(-2.0, 2.0)))
                self._set_demo_tempo_chord(bpm, _DEMO_CHORDS[chord_index])
                next_chord = now + 2.0
            in_db = min(-6.0, max(-45.0, in_db + random.uniform(-2.5, 2.5)))
            out_db = min(-6.0, max(-45.0, out_db + random.uniform(-2.5, 2.5)))
            self._set_meters(in_db, out_db)
            time.sleep(0.1)

    def _set_demo_tempo_chord(self, bpm: float, chord: str) -> None:
        with self._lock:
            self._state["tempo"] = {
                "bpm": float(bpm),
                "confidence": 0.8,
            }
            self._state["chord"] = chord

    def _set_demo_key(self, index: int, confidence: float) -> None:
        from .keydetect import NOTE_NAMES

        key, mode, camelot = _DEMO_KEYS[index]
        # Believable triad chroma: tonic/third/fifth high, the rest low noise.
        tonic = NOTE_NAMES.index(key)
        third = tonic + (3 if mode == "minor" else 4)
        triad = {tonic % 12, third % 12, (tonic + 7) % 12}
        chroma = [0.02 + 0.01 * random.random() for _ in range(12)]
        for pitch in triad:
            chroma[pitch] = 0.25 + 0.08 * random.random()
        total = sum(chroma)
        chroma = [v / total for v in chroma]
        with self._lock:
            self._state["key"] = {
                "key": key,
                "mode": mode,
                "confidence": float(confidence),
                "camelot": camelot,
                "chroma": chroma,
                "updated_at": time.time(),
            }

    # -- server ----------------------------------------------------------
    @property
    def bound_port(self) -> int:
        if self._server is not None:
            return self._server.server_address[1]
        return self.port

    def _takes_name(self, name: str) -> bool:
        if name in _LOCAL_NAMES or name in self.allow_hosts:
            return True
        bind = _canonical_name(self.host)
        if name == bind:
            return True
        address = _address(bind)
        if bind == "localhost" or (address is not None and address.is_loopback):
            return False
        # Facing the network (`--host`): any address typed as numbers. A page
        # from elsewhere cannot pose as one the way a DNS name can.
        return _address(name) is not None

    def allows_host(self, header: str) -> bool:
        """Whether a request whose `Host` is `header` is for this panel."""
        asked = _split_authority(header)
        return (asked is not None and asked[1] == self.bound_port
                and self._takes_name(asked[0]))

    def refusal(self, hosts: list[str], origins: list[str]) -> str | None:
        """Why a request with these headers goes unanswered, in Thai."""
        asked = _split_authority(hosts[0]) if len(hosts) == 1 else None
        if asked is None:
            return "ปฏิเสธคำขอ: ไม่ได้บอกที่อยู่ของแผง (Host) หรือบอกมาผิดรูปแบบ"
        name, port = asked
        if not self._takes_name(name):
            return (f"ปฏิเสธคำขอ: แผงนี้ไม่รับชื่อที่อยู่ “{name}” "
                    f"ถ้าเป็นชื่อเครื่องของคุณเอง "
                    f"ให้เปิดแผงใหม่ด้วย --allow-host {name}")
        if port != self.bound_port:
            return ("ปฏิเสธคำขอ: เลขพอร์ตในที่อยู่ไม่ตรงกับพอร์ตของแผง "
                    f"({self.bound_port})")
        if not origins:
            return None
        origin = origins[0].strip().lower()
        if (len(origins) == 1 and origin.startswith("http://")
                and _split_authority(origin[len("http://"):]) == asked):
            return None
        return "ปฏิเสธคำขอ: คำสั่งมาจากหน้าเว็บอื่น ไม่ใช่หน้าแผงนี้"

    def _create_server(self) -> ThreadingHTTPServer:
        server = _PanelServer((self.host, self.port), _PanelHandler)
        server.panel = self  # type: ignore[attr-defined]
        with self._jobs_lock:
            self._closing = False
        self._resume_shifts()
        return server

    def start_in_background(self) -> "ControlPanel":
        """Bind and serve in a daemon thread (used by tests)."""
        if self._server is None:
            self._server = self._create_server()
            self._server_thread = threading.Thread(
                target=self._server.serve_forever,
                kwargs={"poll_interval": 0.2},
                name="panel-http", daemon=True)
            self._server_thread.start()
        return self

    def serve_forever(self) -> None:
        """Bind and serve in the current thread (used by the CLI).

        `KeyboardInterrupt` comes through; call `shutdown` afterwards.
        """
        if self._server is None:
            self._server = self._create_server()
        self._serving = True
        try:
            self._server.serve_forever(poll_interval=0.2)
        finally:
            self._serving = False

    def shutdown(self) -> None:
        """Stop everything, within a few seconds even while a key is rendering.

        An unfinished shift is dropped, leaving no partial files; the wish stays
        in the queue, so the next start renders it again.
        """
        # Ask the background work to stop first, wait for it last.
        with self._jobs_lock:
            self._closing = True
            runner, self._runner = self._runner, None
            self._jobs.clear()  # queued jobs find themselves replaced
        if runner is not None:
            runner.cancel()
        if self.prerender is not None:
            self.prerender.request_stop()
        self.stop_audio()
        try:
            self.api_queue_stop()
        except Exception:
            pass
        worker = self.prerender
        self.prerender = None
        if worker is not None and worker.is_alive():
            try:
                worker.stop(timeout=2)
            except Exception:
                pass
        if runner is not None:
            runner.join(_SHIFT_STOP_S)
        server, self._server = self._server, None
        thread = self._server_thread
        if server is not None:
            try:
                # Only a running loop can answer; waiting on any other hangs.
                if self._serving or (thread is not None and thread.is_alive()):
                    server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
        thread, self._server_thread = self._server_thread, None
        if thread and thread.is_alive() \
                and thread is not threading.current_thread():
            thread.join(timeout=5)
        if self._stage is not None:
            self._stage.close()


class _PanelServer(ThreadingHTTPServer):
    """The panel's HTTP server."""

    daemon_threads = True

    def server_bind(self) -> None:
        """Bind without looking up this computer's name.

        `HTTPServer.server_bind` calls `socket.getfqdn` between bind and listen,
        for a name nothing here reads. Where that reverse lookup goes unanswered
        (about 35 s on macOS CI) nobody can connect until it gives up.
        """
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address) -> None:
        """Say nothing when the browser hung up; report everything else."""
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class _PanelHandler(BaseHTTPRequestHandler):
    server_version = "karaoke-live-ui/0.2"

    def log_message(self, *args) -> None:  # keep test output clean
        pass

    # -- helpers ------------------------------------------------------
    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # the browser closed the tab or the SSE reader went away -- normal
            # for a local control panel, and not worth a traceback in the log
            pass

    def _text(self, code: int, message: str) -> None:
        body = message.encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _drain(self) -> None:
        """Take the body in before refusing, or the answer is lost to a reset."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return
        if 0 < length <= MAX_JSON_BODY_BYTES:
            self.rfile.read(length)

    def _refuse(self, code: int, why: str) -> None:
        if self.command == "POST":
            self._drain()
        if self.path.startswith("/api/"):
            self._json(code, {"error": why})
        else:
            self._text(code, why)

    def _from_elsewhere(self) -> bool:
        """Refuse, and say so, a request another web page could be making."""
        panel: ControlPanel = self.server.panel  # type: ignore[attr-defined]
        why = panel.refusal(self.headers.get_all("Host") or [],
                            self.headers.get_all("Origin") or [])
        if why is None:
            return False
        self._refuse(403, why)
        return True

    def _read_json_body(self) -> tuple[int | None, dict]:
        raw_value = self.headers.get("Content-Length")
        try:
            length = int(raw_value) if raw_value not in (None, "") else 0
        except (TypeError, ValueError):
            return 400, {"error": "ความยาวข้อมูลไม่ถูกต้อง (Content-Length)"}
        if length < 0:
            return 400, {"error": "ความยาวข้อมูลไม่ถูกต้อง (Content-Length)"}
        if length > MAX_JSON_BODY_BYTES:
            return 413, {"error": "ข้อมูลใหญ่เกินไป (สูงสุด 1 MB)"}
        raw = self.rfile.read(length) if length > 0 else b""
        if not raw.strip():
            return None, {}
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            return 400, {"error": "อ่านข้อมูล JSON ไม่ได้ (invalid JSON)"}
        if not isinstance(body, dict):
            return 400, {"error": "ข้อมูล config ต้องเป็น JSON object"}
        return None, body

    # -- routes ---------------------------------------------------------
    def do_GET(self) -> None:
        if self._from_elsewhere():
            return
        path = urlsplit(self.path).path
        panel: ControlPanel = self.server.panel  # type: ignore[attr-defined]
        if path == "/":
            try:
                page = panel.index_html()
            except FileNotFoundError:
                self._json(500, {"error": "ไม่พบไฟล์หน้าเว็บ (web/index.html)"})
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
            except (BrokenPipeError, ConnectionResetError):
                pass  # tab closed while the page was in flight
        elif path == "/overlay":
            try:
                page = panel.overlay_html()
            except FileNotFoundError:
                self._json(500, {"error": "ไม่พบไฟล์โอเวอร์เลย์ (web/overlay.html)"})
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
            except (BrokenPipeError, ConnectionResetError):
                pass  # tab closed while the page was in flight
        elif path.startswith("/fonts/"):
            self._font(path[len("/fonts/"):])
        elif path == "/api/state":
            self._json(200, panel.snapshot())
        elif path == "/api/devices":
            self._json(200, panel.device_lists())
        elif path == "/api/queue":
            panel._sync_queue()
            self._json(200, {"items": panel.snapshot()["queue"]})
        elif path == "/api/events":
            self._events(panel)
        else:
            self._json(404, {"error": "ไม่พบเส้นทางนี้ (404)"})

    def do_POST(self) -> None:
        if self._from_elsewhere():
            return
        path = urlsplit(self.path).path
        panel: ControlPanel = self.server.panel  # type: ignore[attr-defined]
        if path not in ("/api/config", "/api/start", "/api/stop",
                        "/api/live", "/api/demo",
                        "/api/queue/add", "/api/queue/remove",
                        "/api/queue/run", "/api/queue/play", "/api/queue/stop",
                        "/api/queue/transpose", "/api/queue/edit",
                        "/api/queue/move", "/api/queue/retry",
                        "/api/playback", "/api/panic"):
            self._refuse(404, "ไม่พบเส้นทางนี้ (404)")
            return
        kind = (self.headers.get("Content-Type") or "").split(";")[0]
        if kind.strip().lower() != "application/json":
            self._refuse(415, "คำขอต้องส่ง Content-Type: application/json")
            return
        fail, body = self._read_json_body()
        if fail is not None:
            self._json(fail, body)
            return
        if path == "/api/config":
            code, obj = panel.api_config(body)
        elif path == "/api/live":
            code, obj = panel.api_live(body)
        elif path == "/api/demo":
            code, obj = panel.api_demo(body)
        elif path == "/api/start":
            code, obj = panel.api_start()
        elif path == "/api/stop":
            code, obj = panel.api_stop()
        elif path == "/api/queue/add":
            code, obj = panel.api_queue_add(body)
        elif path == "/api/queue/remove":
            code, obj = panel.api_queue_remove(body)
        elif path == "/api/queue/run":
            code, obj = panel.api_queue_run()
        elif path == "/api/queue/play":
            code, obj = panel.api_queue_play(body)
        elif path == "/api/queue/transpose":
            code, obj = panel.api_queue_transpose(body)
        elif path == "/api/queue/edit":
            code, obj = panel.api_queue_edit(body)
        elif path == "/api/queue/move":
            code, obj = panel.api_queue_move(body)
        elif path == "/api/queue/retry":
            code, obj = panel.api_queue_retry(body)
        elif path == "/api/playback":
            code, obj = panel.api_playback(body)
        elif path == "/api/panic":
            code, obj = panel.api_panic()
        else:
            code, obj = panel.api_queue_stop()
        self._json(code, obj)

    def _font(self, name: str) -> None:
        content_type = _FONT_FILES.get(name)
        try:
            data = ((WEB_DIR / "fonts" / name).read_bytes()
                    if content_type else None)
        except OSError:
            data = None
        if data is None:
            self._json(404, {"error": "ไม่พบเส้นทางนี้ (404)"})
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "max-age=86400")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # tab closed while the font was in flight

    def _events(self, panel: ControlPanel) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        try:
            while True:
                st = panel.snapshot()
                payload = {
                    "meters": st["meters"],
                    "key": st["key"],
                    "tempo": st["tempo"],
                    "chord": st["chord"],
                    "running": st["running"],
                    "activity": st["activity"],
                    "next": st["next"],
                    "error": st["error"],
                    "latency_ms": st["latency_ms"],
                    "now_playing": st.get("now_playing"),
                    "queue_count": len(st.get("queue", [])),
                    "stems": st.get("stems"),
                    "range_fit": st.get("range_fit"),
                    "profile": st.get("profile"),
                    "vocal_level": st["vocal_level"],
                    "engine": st["engine"],
                    "capture": st["capture"],
                    "output": st["output"],
                    "demo_scene": st.get("demo_scene"),
                }
                frame = ("data: " + json.dumps(payload, ensure_ascii=False)
                         + "\n\n").encode("utf-8")
                self.wfile.write(frame)
                self.wfile.flush()
                end = time.time() + SSE_INTERVAL_S
                while time.time() < end:
                    time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError, ValueError, OSError):
            pass  # client disconnected; end the stream cleanly
