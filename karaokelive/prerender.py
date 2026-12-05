"""Offline pre-rendering: separate stems with the demucs CLI in a subprocess.

Torch is never imported here -- everything demucs-related runs in
`sys.executable -m demucs.separate`, so the calling process stays light and a
crash in the model cannot take the queue down with it.

demucs gets a process group of its own (POSIX), so it hears no signal meant for
us: `run_demucs` and `kill_separations` take the group down on every way out
that a program can notice. `kill -9` is not one of them.
"""
from __future__ import annotations

import atexit
import contextlib
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from . import audio_io
from . import tempo
from . import transpose
from .keydetect import detect_key
from .range import Profile, estimate_range, fit_song
from .setlist import Setlist

log = logging.getLogger(__name__)
#: See `PrerenderWorker._interrupted`.
_STOP_GRACE_S = 0.5

_ERROR_TAIL_LINES = 20
_ERROR_MAX_CHARS = 300

#: The four stems demucs writes per track.
STEMS = ("vocals", "drums", "bass", "other")

#: demucs draws a tqdm bar counted in seconds of audio, e.g.
#: ` 10%|###    | 23.4/245.7 [00:09<01:25,  2.59seconds/s]`. A bar without that
#: unit (a model download, say) is not the separation.
_BAR_RE = re.compile(rb"(\d{1,3})%\|[^\r\n]*?seconds")
#: How much of demucs' stderr is kept for the error message.
_STDERR_KEEP = 64 * 1024
#: How often a running demucs is checked on.
_POLL_S = 0.1
#: Windows has no process groups to signal; its console tells the children.
_OWN_GROUP = os.name == "posix"
#: Every demucs under way.
_running: set[subprocess.Popen] = set()


class _Bar:
    """Reads demucs' progress off its stderr, as the bytes arrive.

    A model made of several networks draws one bar for each, and how many is not
    known here. So once the figure goes backwards there is no honest percentage
    for the whole song, and `report(None)` is the last thing said.
    """

    def __init__(self, report: Callable[[int | None], None]):
        self._report = report
        self._line = b""  # what may still be growing
        self._last: int | None = None
        self._lost = False

    def feed(self, chunk: bytes) -> None:
        text = self._line + chunk
        for found in _BAR_RE.finditer(text):
            self._seen(int(found[1]))
        cut = max(text.rfind(b"\r"), text.rfind(b"\n"))
        self._line = text[cut + 1:][-1024:]

    def _seen(self, percent: int) -> None:
        if self._lost or percent > 100 or percent == self._last:
            return
        if self._last is not None and percent < self._last:
            self._lost = True
            self._report(None)
            return
        self._last = percent
        self._report(percent)


def _kill_group(proc: subprocess.Popen) -> None:
    """Kill demucs and everything it started."""
    if _OWN_GROUP:
        with contextlib.suppress(OSError):  # all of it is gone already
            os.killpg(proc.pid, signal.SIGKILL)
    else:
        proc.kill()


def kill_separations() -> None:
    """Take down every demucs under way. For the last moment of the program."""
    for proc in _running.copy():  # no lock: a signal handler calls this
        _kill_group(proc)


atexit.register(kill_separations)


def _asked_to_stop() -> bool:
    """Whether this thread is a worker that has been asked to stop."""
    thread = threading.current_thread()
    return isinstance(thread, PrerenderWorker) and thread.stopping


def _wait(proc: subprocess.Popen, cmd: list[str], timeout: float | None) -> None:
    deadline = None if timeout is None else time.monotonic() + timeout
    while proc.poll() is None:
        if _asked_to_stop():
            _kill_group(proc)
        if deadline is not None and time.monotonic() >= deadline:
            raise subprocess.TimeoutExpired(cmd, timeout)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=_POLL_S)


def run_demucs(cmd: list[str], timeout: float | None = None,
               on_progress: Callable[[int | None], None] | None = None,
               capture: bool = True) -> subprocess.CompletedProcess:
    """Run a demucs command in a process group of its own.

    Whatever ends the wait early (the timeout, Ctrl-C, SIGTERM, a closed
    terminal, the worker being asked to stop) kills the whole group. With
    `capture` the end of stderr comes back and `on_progress` reads demucs' bar
    off it; without, demucs writes straight to our own output. Raises
    `subprocess.TimeoutExpired` as `subprocess.run` does.
    """
    pipe = subprocess.PIPE if capture else None
    proc = subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL if capture else None, stderr=pipe,
        start_new_session=_OWN_GROUP)
    pump = None
    kept = bytearray()
    try:
        _running.add(proc)
        if capture:
            bar = _Bar(on_progress or (lambda _percent: None))

            def drain() -> None:
                for chunk in iter(lambda: proc.stderr.read1(4096), b""):
                    kept.extend(chunk)
                    del kept[:-_STDERR_KEEP]
                    bar.feed(chunk)

            pump = threading.Thread(target=drain, name="demucs-stderr",
                                    daemon=True)
            pump.start()
        _wait(proc, cmd, timeout)
    except BaseException:
        _kill_group(proc)
        proc.wait()
        raise
    finally:
        _running.discard(proc)
        if pump is not None:
            pump.join(timeout=5)
            if not pump.is_alive():
                proc.stderr.close()
    return subprocess.CompletedProcess(
        cmd, proc.returncode, "", bytes(kept).decode("utf-8", "replace"))


def _shorten(message: str) -> str:
    """Fit an error into the queue file, keeping its first line and its end.

    The end of a traceback is where it says what went wrong.
    """
    if len(message) <= _ERROR_MAX_CHARS:
        return message
    head, newline, _rest = message.partition("\n")
    if not newline:
        return message[:_ERROR_MAX_CHARS]
    head = head[:100] + "\n…\n"
    return head + message[-(_ERROR_MAX_CHARS - len(head)):]


def separate_file(source: str, out_dir: str, model: str = "htdemucs",
                  timeout: float = 3600.0,
                  on_progress: Callable[[int | None], None] | None = None
                  ) -> dict[str, str]:
    """Separate `source` into four stems and return `{stem: path}`.

    Runs demucs **without** `--two-stems`, so it writes `vocals.wav`,
    `drums.wav`, `bass.wav` and `other.wav` under
    `<out_dir>/<model>/<track name>/`. Each stem is then transcoded to a
    sibling `<stem>-pcm.wav` (16-bit, 48 kHz, stereo plain PCM via
    `audio_io.to_pcm_wav`) and a dict of those four PCM absolute paths is
    returned -- demucs writes IEEE-float WAVs that stdlib `wave` (and
    therefore `StemPlayer`) cannot open, so the player must see the PCM
    copies. The demucs originals stay on disk untouched.

    Raises `RuntimeError` (carrying the last 20 lines of stderr) when demucs
    is missing or the separation fails, a Thai `RuntimeError` naming the
    model and the file when demucs takes longer than `timeout` seconds, a
    Thai `RuntimeError` when any of the four stems is missing afterwards,
    and a `RuntimeError` naming the stem when its PCM transcode fails.
    No extra mix files are written -- the player mixes at playback time.

    `on_progress` is called with demucs' own percentage as it separates, or with
    `None` when that stops meaning anything (see `_Bar`).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "demucs.separate",
           "-n", model,
           "-o", str(out), str(source)]
    try:
        proc = run_demucs(cmd, timeout=timeout, on_progress=on_progress)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"demucs ใช้เวลานานเกินกำหนด (timeout {timeout:g} วินาที) "
            f"โมเดล {model} ไฟล์ {source}") from exc
    except OSError as exc:
        raise RuntimeError(f"demucs failed to start: {exc}") from exc
    if proc.returncode != 0:
        lines = [line for line in (proc.stderr or "").strip().splitlines()
                 if line and not _BAR_RE.search(line.encode("utf-8"))]
        tail = lines[-_ERROR_TAIL_LINES:]
        detail = "\n".join(tail) if tail else f"exit code {proc.returncode}"
        raise RuntimeError(f"demucs failed (exit {proc.returncode}):\n{detail}")
    track = Path(source).stem or Path(source).name
    roots = [out / model / track]
    if not roots[0].is_dir():
        roots = [p for p in out.rglob(track) if p.is_dir()]
    stems: dict[str, str] = {}
    for stem in STEMS:
        found = next((p for root in roots
                      for p in root.glob(f"{stem}.*")), None)
        if found is None or not found.is_file():
            raise RuntimeError(
                f"แยกเสียงไม่สมบูรณ์ — ไม่พบสเต็ม {stem} ของโมเดล {model} "
                f"ไฟล์ {source} ใน {out}")
        pcm = found.with_name(f"{found.stem}-pcm.wav")
        try:
            stems[stem] = audio_io.to_pcm_wav(
                found, pcm, sample_rate=48000, bits=16)
        except RuntimeError as exc:
            raise RuntimeError(
                f"แปลงสเต็ม {stem} ({found}) เป็น PCM WAV ไม่สำเร็จ: {exc}"
            ) from exc
    return stems


def detect_bpm(source: str) -> float | None:
    """Probe `source` for its BPM; `None` when probing fails.

    Decodes at 22050 Hz mono via `audio_io.load` to keep
    `tempo.detect_tempo` fast, and rounds to one decimal. Never raises.
    """
    try:
        audio = audio_io.load(source, sample_rate=22050, channels=1)
        if audio.size == 0:
            return None
        return round(float(tempo.detect_tempo(audio, 22050).bpm), 1)
    except Exception:
        return None


@dataclass(frozen=True)
class SongInfo:
    """What the worker learns about a song; `None` where it could not tell."""

    bpm: float | None = None
    key: str | None = None  # tonic, e.g. "A"
    mode: str | None = None  # "major" or "minor"
    song_low: float | None = None  # MIDI, from the vocals stem
    song_high: float | None = None


def analyze(source: str, stems: Mapping[str, str] | None) -> SongInfo:
    """Tempo and key of `source`, sung range of the vocals stem. Never raises."""
    key = mode = low = high = None
    try:
        rate = audio_io.probe(source).sample_rate or 48000
        found = detect_key(audio_io.load(source, rate), rate)
        key, mode = found.key, found.mode
    except Exception:
        pass
    try:
        vocals = audio_io.load(stems["vocals"], 48000)
        sung = estimate_range(vocals, 48000)
        low, high = round(sung.low_midi, 2), round(sung.high_midi, 2)
    except Exception:  # no stems, unreadable, or hardly any singing
        pass
    return SongInfo(bpm=detect_bpm(source), key=key, mode=mode,
                    song_low=low, song_high=high)


def auto_shift(song_low: float, song_high: float, profile: Profile) -> int:
    """The shift `fit_song` advises, limited to what the panel offers."""
    low, high = transpose.PANEL_RANGE
    return max(low, min(high, int(fit_song(song_low, song_high, profile).shift)))


class PrerenderWorker(threading.Thread):
    """Drain a `Setlist` in the background, one item at a time, in queue order.

    `separator` is `(source, out_dir) -> stems dict or instrumental path`
    and defaults to `separate_file`; pass a stub in tests. Its `out_dir` is the
    song's own folder, `<out_dir>/<item id>`. A dict result is
    stored as 4-stem `stems` (plus what `analyze` finds, never failing the
    render); a plain string result is stored as the legacy 2-stem
    `instrumental` path. Failed items stay failed (no retries) until the user
    re-adds them.

    A 4-stem item that wants a key shift gets it right after it turns ready:
    `on_shift(item_id)` is called when given (the panel runs it as one of its
    jobs), otherwise the stems are shifted here. A failed shift is only
    logged -- the item stays ready and plays in its own key.

    With `report_progress` (and the default separator) `progress()` carries the
    percentage demucs itself reports.
    """

    def __init__(self, setlist: Setlist, out_dir: str | Path,
                 separator=None, poll_s: float = 2.0, on_shift=None,
                 report_progress: bool = False):
        super().__init__(name="prerender", daemon=True)
        self.setlist = setlist
        self.out_dir = str(out_dir)
        self.separator = separator or separate_file
        self._report_progress = report_progress and separator is None
        self._progress: dict | None = None  # of the separation in hand
        self.poll_s = poll_s
        self.on_shift = on_shift
        self._stop_event = threading.Event()
        self._working = threading.Event()

    @property
    def busy(self) -> bool:
        """True while an item is being separated, analysed or shifted."""
        return self._working.is_set()

    @property
    def stopping(self) -> bool:
        """True once the worker has been asked to stop."""
        return self._stop_event.is_set()

    def progress(self) -> dict | None:
        """`{"id", "percent", "elapsed_s"}` of the song being worked on.

        `percent` is `None` while demucs has not reported a usable figure.
        """
        work = self._progress
        if work is None:
            return None
        return {"id": work["id"], "percent": work["percent"],
                "elapsed_s": time.monotonic() - work["since"]}

    def run(self) -> None:
        # Items stuck in "rendering" (e.g. from an interrupted run) go back
        # to pending so they are picked up again.
        for item in self.setlist.items():
            if item.status == "rendering":
                self._mark(item.id, "pending")
        while not self._stop_event.is_set():
            item = self.setlist.next_pending()
            if item is None:
                self._stop_event.wait(self.poll_s)
                continue
            self._working.set()
            try:
                self._render(item)
            finally:
                self._progress = None
                self._working.clear()

    def _render(self, item) -> None:
        try:
            self.setlist.set_status(item.id, "rendering")
        except KeyError:
            return  # removed while we were looking
        work = {"id": item.id, "percent": None, "since": time.monotonic()}
        self._progress = work
        extra = {}
        if self._report_progress:
            extra["on_progress"] = lambda percent: work.update(percent=percent)
        # One folder per song: demucs names a track's folder after the file
        # name alone, so `a/song.mp3` and `b/song.mp3` would otherwise share it.
        out_dir = str(Path(self.out_dir) / item.id)
        try:
            result = self.separator(item.source, out_dir, **extra)
        except Exception as exc:  # every failure becomes a failed item
            if self._interrupted():
                return  # stays "rendering": the next run does it again
            message = str(exc) or type(exc).__name__
            self._mark(item.id, "failed", error=_shorten(message))
            return
        if not isinstance(result, dict):  # legacy 2-stem separator
            self._mark(item.id, "ready", instrumental=str(result))
            return
        # Shifted files from an earlier render belong to the old stems.
        transpose.prune_shifts(result, keep=set())
        info = analyze(item.source, result)
        self._mark(item.id, "ready", stems=result, **asdict(info))
        try:
            self._apply_shift(item.id)
        except transpose.ShiftCancelled:
            pass  # stopping; the wish is kept
        except Exception as exc:  # the song stays ready in its own key
            if not self._interrupted():
                log.warning("เลื่อนคีย์ %s ไม่สำเร็จ: %s", item.title, exc)

    def _apply_shift(self, item_id: str) -> None:
        item = self.setlist.get(item_id)
        if item is None or item.status != "ready" or not item.stems:
            return
        if item.auto_fit:
            profile = Profile.load()
            if profile is None or item.song_low is None:
                log.warning("ตั้งคีย์อัตโนมัติให้ %s ไม่ได้: %s", item.title,
                            "ยังไม่ได้ตั้งช่วงเสียง (karaokelive range)"
                            if profile is None else "ไม่รู้ช่วงเสียงของเพลง")
            else:
                item = self.setlist.set_transpose(
                    item_id, auto_shift(item.song_low, item.song_high, profile),
                    auto_fit=True)
        if item.transpose == 0:
            return
        if self.on_shift is not None:
            self.on_shift(item_id)
        else:
            transpose.shift_stems(item.stems, item.transpose,
                                  cancel=self._stop_event)

    def _mark(self, id: str, status: str, **kwargs) -> None:
        try:
            self.setlist.set_status(id, status, **kwargs)
        except KeyError:
            pass  # removed mid-render; nothing left to mark

    def _interrupted(self) -> bool:
        """Whether a step failed because we are being stopped.

        Ctrl-C in a terminal reaches the ffmpeg children too, and one of them can
        die a moment before anyone calls `stop`.
        """
        return self._stop_event.wait(_STOP_GRACE_S)

    def request_stop(self) -> None:
        """Signal the loop to exit (and its demucs to die), without waiting."""
        self._stop_event.set()

    def stop(self, timeout: float | None = 5.0) -> None:
        """Signal the loop to exit and wait for the thread to finish."""
        self.request_stop()
        self.join(timeout=timeout)


__all__ = ["STEMS", "PrerenderWorker", "SongInfo", "analyze", "auto_shift",
           "detect_bpm", "kill_separations", "run_demucs", "separate_file"]
