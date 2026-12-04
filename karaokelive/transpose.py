"""Offline pitch shifting through ffmpeg (numpy + ffmpeg only).

Raising the pitch of a recording without changing its length is done as
"stretch it, then play it back faster" (or the reverse for lowering it).
Three methods differ in who does the stretching:

* ``hybrid`` (default) -- stretched here, in numpy; ffmpeg only resamples.
  The audio is split near 300 Hz with a complementary linear-phase filter.
  The low band goes through a phase vocoder, which keeps even a 41 Hz bass
  note in tune. The rest goes through waveform-similarity overlap-add (WSOLA)
  that copies every struck note from exactly where it belongs, so hits stay
  on time whatever surrounds them.
* ``resample`` -- ffmpeg's ``asetrate`` + ``aresample`` + ``atempo``. Notes
  below about 80 Hz can be badly wrong, and when lowering the key continuous
  music comes out up to about 28 ms late.
* ``rubberband`` -- the ``rubberband`` filter, only in builds compiled with
  librubberband (Homebrew's plain ``ffmpeg`` is not one). On ffmpeg 8 it is
  inaccurate on low notes and makes some sustained notes wobble.

The ffmpeg filters of the last two move audio in time by an amount that depends
on the ratio (tens of milliseconds) and ffmpeg does not report it, so it is
measured: a train of short bursts goes through the same filters once per
(method, semitones, sample rate) and the middle of the spread of their energy
centroids is undone. ``hybrid`` needs no such correction.

All of this was measured on synthetic signals. Shifts near an octave sound
clearly processed.
"""
from __future__ import annotations

import functools
import itertools
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from . import audio_io
from .errors import UnreadableInput
from .stem_player import STEMS

#: Semitones accepted by the command line and by this module.
CLI_RANGE = (-12, 12)
#: Semitones offered by the panel (larger shifts sound artificial).
PANEL_RANGE = (-6, 6)

Method = Literal["hybrid", "resample", "rubberband"]
METHODS = ("hybrid", "resample", "rubberband")
DEFAULT_METHOD: Method = "hybrid"

#: Sample rate of the shifted stem files (what `StemPlayer` plays).
STEM_RATE = 48000

#: Silence added on both sides so the filters never start or end on content.
_PAD_S = 0.5
#: Frames handed to ffmpeg and to the band splitter at a time.
_BLOCK = 1 << 16

#: Where ``hybrid`` splits the spectrum: a quarter tone between D4 and D#4, so
#: no note in standard tuning sits on the seam, where the two bands can cancel.
_SPLIT_HZ = 302.0
#: Length of the splitting filter in seconds (its transition is ~33 Hz wide).
_SPLIT_S = 8192 / 48000
#: The low band holds nothing above ~320 Hz, so it is processed at ~3 kHz.
_LOW_RATE = 3000
#: Vocoder window: long enough to tell bass harmonics apart, short enough for kicks.
_VOCODER_S = 4096 / 48000
#: Overlap-add frame of the upper band, and how far from its proper place a
#: frame may be taken so that it continues the one before.
_FRAME_S = 0.04
_SEARCH_S = 0.021
#: A struck note: a short block this many times (mean square) louder than every
#: block in the history before it, and above a floor of -50 dBFS. The history
#: (60 ms) outlasts the beating between harmonics of the lowest notes.
_ONSET_BLOCK_S = 0.0025
_ONSET_HISTORY = 24
_ONSET_RATIO = 2.5
_ONSET_FLOOR = 1e-5

_SHIFT_DIR_RE = re.compile(r"^transpose_([+-]\d{1,2})$")
#: Where `shift_stems` writes before it publishes. One that nobody has touched
#: for `_STALE_WORK_S` belongs to a process that was killed mid-render (a live
#: one adds to it every few seconds).
_WORK_DIR_RE = re.compile(r"^\.transpose_[+-]\d{1,2}\.[^.]+\.tmp$")
_STALE_WORK_S = 3600.0
_publish_lock = threading.Lock()


class ShiftCancelled(Exception):
    """A shift was asked to stop; nothing was published."""


def _check(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise ShiftCancelled("ยกเลิกการเลื่อนคีย์")


@dataclass(frozen=True)
class Shifted:
    """One pitch-shift result."""

    samples: np.ndarray  # same shape as the input
    method: Method | None  # None when semitones == 0 (ffmpeg not called)


def check_semitones(semitones: int) -> int:
    """`semitones` as an int within `CLI_RANGE`; Thai `ValueError` otherwise."""
    if isinstance(semitones, bool) or not isinstance(semitones, (int, np.integer)):
        raise ValueError("จำนวน semitone ต้องเป็นจำนวนเต็ม")
    low, high = CLI_RANGE
    if not low <= semitones <= high:
        raise ValueError(f"เลื่อนคีย์ได้ตั้งแต่ {low} ถึง +{high} semitone "
                         f"(ได้ {int(semitones):+d})")
    return int(semitones)


@functools.lru_cache(maxsize=None)
def has_rubberband() -> bool:
    """Whether this ffmpeg has the ``rubberband`` filter (probed once)."""
    try:
        listing = subprocess.run(
            [audio_io._ffmpeg(), "-hide_banner", "-filters"],
            capture_output=True, text=True, check=True).stdout
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return False
    return any(line.split()[1:2] == ["rubberband"]
               for line in listing.splitlines())


def shift(samples: np.ndarray, sample_rate: int, semitones: int,
          method: Method = DEFAULT_METHOD, *,
          cancel: threading.Event | None = None) -> Shifted:
    """Shift `samples` by `semitones`, keeping length and timing.

    `samples` is float audio shaped ``(frames,)`` or ``(frames, channels)``;
    the result has the same shape. ``semitones == 0`` returns a copy without
    calling ffmpeg. Raises a Thai `ValueError` for a shift outside
    `CLI_RANGE`, an unknown method, or ``rubberband`` on an ffmpeg without it,
    and a Thai `RuntimeError` when ffmpeg fails. Setting `cancel` from another
    thread makes it raise `ShiftCancelled` promptly, with ffmpeg stopped.
    """
    semitones = check_semitones(semitones)
    if method not in METHODS:
        raise ValueError(f"ไม่รู้จักวิธีเลื่อนคีย์ {method!r} "
                         f"(เลือกจาก: {', '.join(METHODS)})")
    audio = np.asarray(samples, dtype=np.float32)
    if semitones == 0:
        return Shifted(audio.copy(), None)
    if method == "rubberband" and not has_rubberband():
        raise ValueError(
            "ffmpeg ตัวนี้ไม่มี filter rubberband — ใช้ --method hybrid "
            "หรือติดตั้ง ffmpeg ที่มี librubberband (Homebrew: สูตร ffmpeg-full)")
    if audio.size == 0:
        return Shifted(audio.copy(), method)
    frames = audio if audio.ndim == 2 else audio[:, None]
    rate = int(sample_rate)
    _check(cancel)
    if method == "hybrid":
        out = _hybrid(frames, rate, semitones, cancel)
    else:
        out = _filtered(frames, rate, method, semitones,
                        _delay_frames(method, semitones, rate), cancel)
    return Shifted(out.reshape(audio.shape), method)


# -- ffmpeg ------------------------------------------------------------------

def _filter_chain(method: str, semitones: int, sample_rate: int) -> str:
    ratio = 2.0 ** (semitones / 12.0)
    if method == "rubberband":
        return f"rubberband=pitch={ratio:.12f}"
    claimed = int(round(sample_rate * ratio))
    return (f"asetrate={claimed},aresample={sample_rate},"
            f"atempo={sample_rate / claimed:.12f}")


def _blocks(frames: np.ndarray) -> Iterator[np.ndarray]:
    for start in range(0, len(frames), _BLOCK):
        yield frames[start:start + _BLOCK]


def _pipe(blocks: Iterable[np.ndarray], channels: int, in_rate: int,
          out_rate: int, chain: str, skip: int, out: np.ndarray,
          cancel: threading.Event | None = None) -> None:
    """Stream `blocks` through an ffmpeg filter chain and add the result to `out`.

    The input is padded with `_PAD_S` of silence on both sides; `skip` output
    frames are dropped before `out[0]`. Audio is streamed both ways, so a whole
    song is never held a second time.
    """
    silence = np.zeros((int(in_rate * _PAD_S), channels), dtype=np.float32)
    command = [audio_io._ffmpeg(), "-v", "error",
               "-f", "f32le", "-ar", str(in_rate), "-ac", str(channels),
               "-i", "-", "-af", chain,
               "-f", "f32le", "-ar", str(out_rate), "-ac", str(channels), "-"]
    failure: list[BaseException] = []
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=errors)

        def feed() -> None:
            try:
                for piece in itertools.chain((silence,), blocks, (silence,)):
                    _check(cancel)
                    proc.stdin.write(np.ascontiguousarray(piece, dtype="<f4"))
            except OSError:
                pass  # ffmpeg quit early; its exit status says why
            except BaseException as exc:
                failure.append(exc)
                proc.kill()
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        writer = threading.Thread(target=feed, name="ffmpeg-feed", daemon=True)
        writer.start()
        finished = False
        try:
            width = 4 * channels
            position, rest = 0, b""
            while chunk := proc.stdout.read(1 << 20):
                _check(cancel)
                data = rest + chunk
                count = len(data) // width
                rest = data[count * width:]
                wet = np.frombuffer(data, dtype="<f4",
                                    count=count * channels).reshape(count, channels)
                low = max(skip, position)
                high = min(skip + len(out), position + count)
                if high > low:
                    out[low - skip:high - skip] += wet[low - position:high - position]
                position += count
            finished = True
        finally:
            if not finished:  # interrupted: do not leave ffmpeg running
                proc.kill()
            writer.join()
            proc.stdout.close()
            proc.wait()
        _check(cancel)  # a stopped ffmpeg is not a failure
        if failure:
            raise failure[0]
        if proc.returncode != 0:
            errors.seek(0)
            tail = errors.read().decode("utf-8", "replace").strip().splitlines()[-5:]
            raise RuntimeError("ffmpeg เลื่อนคีย์ไม่สำเร็จ: "
                               + (" / ".join(tail) or f"exit {proc.returncode}"))


def _filtered(frames: np.ndarray, sample_rate: int, method: str,
              semitones: int, delay: int,
              cancel: threading.Event | None = None) -> np.ndarray:
    """Run `(frames, channels)` audio through one filter chain, `delay` undone.

    `delay` is how many frames late (negative: early) the filter puts things.
    """
    out = np.zeros(frames.shape, dtype=np.float32)
    pad = int(sample_rate * _PAD_S)
    _pipe(_blocks(frames), frames.shape[1], sample_rate, sample_rate,
          _filter_chain(method, semitones, sample_rate), max(0, pad + delay),
          out, cancel)
    return out


# -- hybrid: two bands --------------------------------------------------------

def _decimation(sample_rate: int) -> int:
    """Whole step that brings `sample_rate` down to about `_LOW_RATE`."""
    step = max(1, sample_rate // _LOW_RATE)
    while sample_rate % step:
        step -= 1
    return step


def _lowpassed(frames: np.ndarray,
               sample_rate: int) -> Iterator[tuple[int, np.ndarray]]:
    """Yield `(start, low band)` blocks, time-aligned with `frames`.

    A windowed-sinc FIR applied by FFT overlap-save. ``frames - low`` is the
    high band, so the two always add back up to the input.
    """
    half = int(round(sample_rate * _SPLIT_S / 2))
    taps = 2 * half + 1
    m = np.arange(taps) - half
    kernel = np.sinc(2.0 * _SPLIT_HZ / sample_rate * m) * np.blackman(taps)
    kernel /= kernel.sum()
    size = 1 << int(np.ceil(np.log2(4 * taps)))
    block = size - taps + 1
    response = np.fft.rfft(kernel, size)[:, None]
    total = len(frames)
    for start in range(0, total, block):
        segment = _take(frames, start - half, size).astype(np.float64)
        wet = np.fft.irfft(np.fft.rfft(segment, axis=0) * response, size, axis=0)
        count = min(block, total - start)
        yield start, wet[taps - 1:taps - 1 + count].astype(np.float32)


def _split(frames: np.ndarray, sample_rate: int,
           cancel: threading.Event | None = None
           ) -> tuple[np.ndarray, np.ndarray]:
    """`(low band decimated to ~3 kHz, high band at full rate)`."""
    step = _decimation(sample_rate)
    small = np.zeros((len(range(0, len(frames), step)), frames.shape[1]),
                     dtype=np.float32)
    high = np.empty(frames.shape, dtype=np.float32)
    for start, low in _lowpassed(frames, sample_rate):
        _check(cancel)
        picked = low[-start % step::step]
        index = (start + step - 1) // step
        small[index:index + len(picked)] = picked
        high[start:start + len(low)] = frames[start:start + len(low)] - low
    return small, high


def _take(signal: np.ndarray, start: int, count: int) -> np.ndarray:
    """`signal[start:start + count]`, with silence wherever that is outside it."""
    if 0 <= start and start + count <= len(signal):
        return signal[start:start + count]
    out = np.zeros((count,) + signal.shape[1:], dtype=signal.dtype)
    low, high = max(start, 0), min(start + count, len(signal))
    if high > low:
        out[low - start:high - start] = signal[low:high]
    return out


def _onsets(frames: np.ndarray, sample_rate: int, min_gap: int) -> np.ndarray:
    """Frame indices where something is struck, at least `min_gap` apart."""
    block = max(1, int(round(sample_rate * _ONSET_BLOCK_S)))
    count = len(frames) // block
    energy = np.zeros(count)
    for first in range(0, count, 4096):
        last = min(first + 4096, count)
        piece = frames[first * block:last * block].astype(np.float64)
        energy[first:last] = (piece ** 2).reshape(last - first, -1).mean(axis=1)
    padded = np.concatenate([np.zeros(_ONSET_HISTORY), energy])
    loudest = np.lib.stride_tricks.sliding_window_view(
        padded, _ONSET_HISTORY)[:count].max(axis=1)
    found: list[int] = []
    for index in np.flatnonzero((energy > _ONSET_RATIO * loudest)
                                & (energy > _ONSET_FLOOR)):
        if not found or index * block - found[-1] >= min_gap:
            found.append(int(index) * block)
    return np.array(found, dtype=np.int64)


def _stretched(signal: np.ndarray, stretch: float, sample_rate: int,
               cancel: threading.Event | None = None) -> Iterator[np.ndarray]:
    """Yield `(frames, channels)` audio made `stretch` times as long, same pitch.

    WSOLA: overlapping frames are copied from near where they belong, each from
    the spot that best continues the one before it. Frames that hold a struck
    note are instead copied from exactly where the strike lands on time, and
    their neighbours are kept from picking the same strike up a second time.
    All channels are copied from the same spot, so the stereo image holds.
    """
    hop = int(round(sample_rate * _FRAME_S / 2))
    size = 2 * hop
    reach = int(round(sample_rate * _SEARCH_S))
    guard = max(1, int(round(sample_rate * _ONSET_BLOCK_S)))
    length = int(round(len(signal) * stretch))
    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(size) / size)
              ).astype(np.float32)[:, None]  # halves overlapping add up to 1
    mono = signal.sum(axis=1)
    gap = max(int(0.05 * sample_rate), int(size / min(1.0, stretch)) + guard)
    onsets = _onsets(signal, sample_rate, gap)
    landing = onsets * stretch  # where each strike belongs in the output
    nfft = 1 << int(np.ceil(np.log2(size + 2 * reach)))
    pending = np.zeros((size, signal.shape[1]), dtype=np.float32)
    ready: list[np.ndarray] = []
    previous: int | None = None
    for place in range(-hop, length, hop):
        _check(cancel)
        nominal = int(round((place + hop) / stretch)) - hop
        first, last = nominal - reach, nominal + reach
        start: int | None = None
        index = int(np.searchsorted(landing, place))
        if index < len(onsets) and landing[index] < place + size:
            start = int(round(place + onsets[index] - landing[index]))
        else:
            if index < len(onsets):  # a strike still to come: stop short of it
                last = min(last, int(onsets[index]) - size)
            if index > 0:  # a strike already played: start after it
                after = int(onsets[index - 1]) + guard
                if previous is not None:
                    after = min(after, previous + hop)
                first = max(first, after)
        if start is None:
            start = min(max(nominal, min(first, last)), max(first, last))
            if previous is not None and last >= first:
                target = _take(mono, previous + hop, size)
                if float(np.dot(target, target)) > 1e-8:
                    region = _take(mono, first, size + last - first
                                   ).astype(np.float64)
                    choices = last - first + 1
                    match = np.fft.irfft(np.fft.rfft(region, nfft)
                                         * np.conj(np.fft.rfft(target, nfft)),
                                         nfft)[:choices]
                    total = np.concatenate([[0.0], np.cumsum(region ** 2)])
                    power = total[size:size + choices] - total[:choices]
                    if power.max() > 1e-8:
                        start = first + int(np.argmax(match
                                                      / np.sqrt(power + 1e-9)))
        pending += _take(signal, start, size) * window
        previous = start
        done = pending[max(0, -place):max(0, min(hop, length - place))]
        if len(done):
            ready.append(done.copy())
        pending[:hop] = pending[hop:]
        pending[hop:] = 0.0
        if len(ready) * hop >= _BLOCK:
            yield np.concatenate(ready)
            ready = []
    if ready:
        yield np.concatenate(ready)


def _vocoder(signal: np.ndarray, stretch: float, rate: int,
             cancel: threading.Event | None = None) -> np.ndarray:
    """Make `(frames, channels)` audio `stretch` times as long at the same pitch.

    A phase vocoder with identity phase locking: each spectral peak carries its
    neighbours along. All channels get the same phase rotation, so the stereo
    image holds. Frames are centred, so nothing moves in (scaled) time.
    """
    n_fft = max(16, 2 * int(round(rate * _VOCODER_S / 2)))
    half = n_fft // 2
    hop = max(1, int(round(n_fft / 8 * min(1.0, stretch))))
    length = int(round(len(signal) * stretch))
    pad = 2 * n_fft
    channels = signal.shape[1]
    source = np.zeros((len(signal) + 2 * pad, channels))
    source[pad:pad + len(signal)] = signal
    out = np.zeros((length + 2 * pad, channels))
    weight = np.zeros(length + 2 * pad)
    window = np.hanning(n_fft + 1)[:-1]
    bins = np.arange(half + 1)
    omega = 2.0 * np.pi * bins / n_fft  # radians per sample at each bin
    rotation = np.zeros(half + 1)
    previous, previous_at = None, 0
    for centre in range(-half, length + half + 1, hop):
        _check(cancel)
        at = int(round(centre / stretch))
        first = at + pad - half
        spectrum = np.fft.rfft(source[first:first + n_fft] * window[:, None],
                               axis=0)
        if previous is not None:
            step = max(1, at - previous_at)
            advance = np.angle((spectrum * previous.conj()).sum(axis=1))
            error = advance - omega * step
            error -= 2.0 * np.pi * np.round(error / (2.0 * np.pi))
            rotation = np.mod(rotation + (omega + error / step) * (hop - step),
                              2.0 * np.pi)
            power = (np.abs(spectrum) ** 2).sum(axis=1)
            peaks = np.flatnonzero((power[1:-1] > power[:-2])
                                   & (power[1:-1] >= power[2:])) + 1
            if len(peaks):
                edges = (peaks[:-1] + peaks[1:]) / 2.0
                rotation = rotation[peaks[np.searchsorted(edges, bins)]]
        previous, previous_at = spectrum, at
        frame = np.fft.irfft(spectrum * np.exp(1j * rotation)[:, None],
                             n_fft, axis=0)
        place = centre + pad - half
        out[place:place + n_fft] += frame * window[:, None]
        weight[place:place + n_fft] += window ** 2
    return (out[pad:pad + length]
            / weight[pad:pad + length, None]).astype(np.float32)


def _resample_into(blocks: Iterable[np.ndarray], channels: int, claimed: int,
                   sample_rate: int, out: np.ndarray,
                   cancel: threading.Event | None = None) -> None:
    """Add stretched audio to `out`, played at `claimed` Hz instead of its own.

    Declaring a rate higher by the pitch ratio and resampling back raises the
    pitch by that ratio and undoes the stretch. ``aresample`` adds no delay.
    """
    pad = int(claimed * _PAD_S)
    _pipe(blocks, channels, claimed, sample_rate, f"aresample={sample_rate}",
          int(round(pad * sample_rate / claimed)), out, cancel)


def _hybrid(frames: np.ndarray, sample_rate: int, semitones: int,
            cancel: threading.Event | None = None) -> np.ndarray:
    ratio = 2.0 ** (semitones / 12.0)
    channels = frames.shape[1]
    out = np.zeros(frames.shape, dtype=np.float32)
    small, high = _split(frames, sample_rate, cancel)
    claimed = int(round(sample_rate * ratio))
    _resample_into(_stretched(high, claimed / sample_rate, sample_rate, cancel),
                   channels, claimed, sample_rate, out, cancel)
    del high
    low_rate = sample_rate // _decimation(sample_rate)
    claimed = int(round(low_rate * ratio))
    _resample_into(_blocks(_vocoder(small, claimed / low_rate, low_rate, cancel)),
                   channels, claimed, sample_rate, out, cancel)
    return out


# -- time calibration ---------------------------------------------------------

def _calibration_train(sample_rate: int) -> tuple[np.ndarray, list[int]]:
    """Mono bursts (noise, high, low, mid) at uneven spacing, and their starts."""
    rng = np.random.default_rng(11)
    burst = int(0.03 * sample_rate)
    t = np.arange(burst) / sample_rate
    starts: list[int] = []
    position = 0.5
    for index in range(32):
        starts.append(int(position * sample_rate))
        position += 0.35 + 0.2 * ((index * 0.6180339887) % 1.0)
    train = np.zeros(int((position + 0.5) * sample_rate), dtype=np.float32)
    for index, start in enumerate(starts):
        freq = (None, 1000.0, 110.0, 3000.0)[index % 4]
        piece = (0.4 * rng.standard_normal(burst) if freq is None
                 else 0.8 * np.sin(2 * np.pi * freq * t))
        train[start:start + burst] = piece
    return train, starts


def _centroid(mono: np.ndarray, start: int, sample_rate: int) -> float:
    """Energy centroid (frame index) of the burst expected at `start`."""
    low = max(0, start - int(0.12 * sample_rate))
    energy = mono[low:start + int(0.18 * sample_rate)].astype(np.float64) ** 2
    total = energy.sum()
    if total <= 0.0:
        return float(start)
    return low + float(np.dot(np.arange(len(energy)), energy) / total)


@functools.lru_cache(maxsize=None)
def _delay_frames(method: str, semitones: int, sample_rate: int) -> int:
    """How late (frames; negative: early) this filter chain puts audio."""
    train, starts = _calibration_train(sample_rate)
    stereo = np.stack([train, train], axis=1)
    wet = _filtered(stereo, sample_rate, method, semitones, 0)[:, 0]
    offsets = [_centroid(wet, s, sample_rate) - _centroid(train, s, sample_rate)
               for s in starts]
    low, high = np.percentile(offsets, (5, 95))
    return int(round((low + high) / 2.0))


# -- stem files ---------------------------------------------------------------

def _shift_dir(stems: Mapping[str, str], semitones: int) -> Path:
    return Path(stems["vocals"]).parent / f"transpose_{semitones:+d}"


def shifted_stem_paths(stems: Mapping[str, str],
                       semitones: int) -> dict[str, str] | None:
    """The four stem files for this shift if they all exist; never renders.

    ``semitones == 0`` means the original stems.
    """
    semitones = check_semitones(semitones)
    if semitones == 0:
        paths = {name: Path(stems[name]) for name in STEMS}
    else:
        folder = _shift_dir(stems, semitones)
        paths = {name: folder / f"{name}.wav" for name in STEMS}
    if not all(path.is_file() for path in paths.values()):
        return None
    return {name: str(path) for name, path in paths.items()}


def shift_stems(stems: Mapping[str, str], semitones: int,
                cancel: threading.Event | None = None
                ) -> tuple[dict[str, str], Method | None]:
    """Render (once) and return the four stems shifted by `semitones`.

    Always reads the original `stems`, so changing the shift never stacks
    processing. Files land in ``transpose_<n>/`` next to the vocals stem as
    16-bit 48 kHz stereo PCM; the folder appears only when all four are done.
    An existing folder is reused without calling ffmpeg. Returns
    ``(paths, method)``; for 0 that is the originals and ``None``.

    Setting `cancel` from another thread stops the render: `ShiftCancelled` is
    raised and the files written so far are removed.
    """
    semitones = check_semitones(semitones)
    if semitones == 0:
        return {name: str(stems[name]) for name in STEMS}, None
    ready = shifted_stem_paths(stems, semitones)
    if ready is not None:
        return ready, DEFAULT_METHOD
    missing = [name for name in STEMS
               if not (stems.get(name) and Path(stems[name]).is_file())]
    if missing:
        raise RuntimeError(f"ไม่พบสเต็มต้นฉบับ ({', '.join(missing)}) "
                           "— ลบเพลงออกจากคิวแล้วแยกเสียงใหม่")
    folder = _shift_dir(stems, semitones)
    remove_stale_work(stems)
    work = Path(tempfile.mkdtemp(prefix=f".{folder.name}.", suffix=".tmp",
                                 dir=folder.parent))
    try:
        for name in STEMS:
            _check(cancel)
            try:
                # Drop each buffer as soon as possible: a song is large.
                data = audio_io.load(stems[name], STEM_RATE)
                shifted = shift(data, STEM_RATE, semitones, cancel=cancel).samples
                del data
                audio_io.save(work / f"{name}.wav", shifted, STEM_RATE, bits=16)
                del shifted
            except (subprocess.CalledProcessError, UnreadableInput) as exc:
                _check(cancel)
                why = (f"ffmpeg exit {exc.returncode}"
                       if isinstance(exc, subprocess.CalledProcessError)
                       else str(exc))
                raise RuntimeError(
                    f"เลื่อนคีย์สเต็ม {name} ({stems[name]}) ไม่สำเร็จ "
                    f"({why})") from exc
        with _publish_lock:
            if shifted_stem_paths(stems, semitones) is None:
                _remove_shift_dir(folder)  # an incomplete leftover, if any
                os.replace(work, folder)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    ready = shifted_stem_paths(stems, semitones)
    if ready is None:
        raise RuntimeError(f"เขียนสเต็มที่เลื่อนคีย์ลง {folder} ไม่สำเร็จ")
    return ready, DEFAULT_METHOD


def prune_shifts(stems: Mapping[str, str], keep: set[int]) -> None:
    """Delete the shifted-stem folders of this song whose shift is not in `keep`.

    Also removes stale half-written folders (`remove_stale_work`). Only the
    files this module writes are removed. Errors are ignored (Windows cannot
    delete a file that is still open); a later call finishes the job.
    """
    for entry in _song_folders(stems):
        match = _SHIFT_DIR_RE.match(entry.name)
        if match and int(match.group(1)) not in keep:
            _remove_shift_dir(entry)
    remove_stale_work(stems)


def remove_stale_work(stems: Mapping[str, str]) -> None:
    """Delete half-written shift folders that a killed process left behind.

    Only folders untouched for an hour go, so a render running right now, also
    in another process, keeps its own.
    """
    for entry in _song_folders(stems):
        if _WORK_DIR_RE.match(entry.name) and _idle_s(entry) > _STALE_WORK_S:
            _remove_shift_dir(entry)


def _song_folders(stems: Mapping[str, str]) -> list[Path]:
    """Real directories next to this song's vocals stem."""
    try:
        return [entry for entry in Path(stems["vocals"]).parent.iterdir()
                if not entry.is_symlink() and entry.is_dir()]
    except (KeyError, TypeError, OSError):
        return []


def _idle_s(folder: Path) -> float:
    """Seconds since `folder` or a stem in it last changed; 0 if unknown."""
    try:
        changed = [folder.stat().st_mtime]
        changed += [path.stat().st_mtime for path in folder.glob("*.wav")]
    except OSError:
        return 0.0
    return time.time() - max(changed)


def _remove_shift_dir(folder: Path) -> None:
    for name in STEMS:
        try:
            (folder / f"{name}.wav").unlink()
        except OSError:
            pass
    try:
        folder.rmdir()
    except OSError:
        pass


__all__ = [
    "CLI_RANGE", "PANEL_RANGE", "METHODS", "DEFAULT_METHOD", "STEM_RATE",
    "Method", "Shifted", "ShiftCancelled",
    "check_semitones", "has_rubberband", "shift",
    "shifted_stem_paths", "shift_stems", "prune_shifts", "remove_stale_work",
]
