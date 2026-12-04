"""Pitch shifting: pitch, length, timing, stereo image, key names.

Run: .venv/bin/python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import re
import subprocess
import unittest
from unittest import mock

import numpy as np

from karaokelive import transpose
from karaokelive.keydetect import transpose_key

SR = 48000
THAI = re.compile(r"[ก-๙]")


def _sine(freq: float, seconds: float = 4.0) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _stereo(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.stack([left, right], axis=1)


def _peak_hz(signal: np.ndarray) -> float:
    """Strongest frequency in the middle two seconds (Hann + parabolic fit)."""
    middle = signal[SR:3 * SR].astype(np.float64)
    size = 1 << 19
    spectrum = np.abs(np.fft.rfft(middle * np.hanning(len(middle)), size))
    k = int(np.argmax(spectrum[1:-1])) + 1
    a, b, c = np.log(spectrum[k - 1:k + 2] + 1e-12)
    return float((k + 0.5 * (a - c) / (a - 2 * b + c)) * SR / size)


def _centroid(signal: np.ndarray, at_s: float) -> float:
    """Energy centroid (seconds) of the burst that starts around `at_s`."""
    low = int((at_s - 0.15) * SR)
    energy = signal[low:int((at_s + 0.25) * SR)].astype(np.float64) ** 2
    return (low + np.dot(np.arange(len(energy)), energy) / energy.sum()) / SR


class _MethodTests:
    """Shared behaviour; subclasses pick the method and its pitch tolerance."""

    method: str
    tolerance: float

    def test_shifts_a440_to_the_expected_pitch(self):
        tone = _sine(440.0)
        for semitones, expected in ((-2, 392.00), (3, 523.25),
                                    (-6, 311.13), (6, 622.25)):
            with self.subTest(semitones=semitones):
                out = transpose.shift(_stereo(tone, tone), SR, semitones,
                                      method=self.method)
                self.assertEqual(out.method, self.method)
                for channel in (0, 1):
                    found = _peak_hz(out.samples[:, channel])
                    self.assertLess(abs(found / expected - 1.0),
                                    self.tolerance, f"{found:.2f} Hz")

    def test_keeps_the_shape(self):
        for frames in (1, 4801, 48000, 100003):
            for semitones in (-12, -3, 5, 12):
                with self.subTest(frames=frames, semitones=semitones):
                    data = np.zeros((frames, 2), dtype=np.float32)
                    out = transpose.shift(data, SR, semitones,
                                          method=self.method)
                    self.assertEqual(out.samples.shape, data.shape)
        mono = _sine(440.0, 1.0)
        out = transpose.shift(mono, SR, 2, method=self.method)
        self.assertEqual(out.samples.shape, mono.shape)

    def test_bursts_stay_on_time(self):
        burst = np.zeros(6 * SR, dtype=np.float32)
        piece = 0.8 * np.sin(2 * np.pi * 1000.0 * np.arange(int(0.03 * SR)) / SR)
        marks = (1.0, 2.0, 3.0, 4.0)
        for mark in marks:
            burst[int(mark * SR):int(mark * SR) + len(piece)] = piece
        for semitones in (-6, -2, 3, 6):
            with self.subTest(semitones=semitones):
                out = transpose.shift(_stereo(burst, burst), SR, semitones,
                                      method=self.method).samples[:, 0]
                errors = [1000 * (_centroid(out, m) - _centroid(burst, m))
                          for m in marks]
                self.assertLessEqual(max(map(abs, errors)), 5.0,
                                     [round(float(e), 1) for e in errors])

    def test_channels_stay_apart(self):
        silent = np.zeros(4 * SR, dtype=np.float32)
        out = transpose.shift(_stereo(_sine(440.0), silent), SR, -2,
                              method=self.method).samples
        rms = np.sqrt(np.mean(out[SR:3 * SR].astype(np.float64) ** 2, axis=0))
        self.assertGreater(rms[0], 0.2)
        self.assertLess(20 * np.log10((rms[1] + 1e-12) / rms[0]), -40.0)

        out = transpose.shift(_stereo(_sine(440.0), _sine(660.0)), SR, 3,
                              method=self.method).samples
        self.assertLess(abs(_peak_hz(out[:, 0]) / 523.25 - 1.0), self.tolerance)
        self.assertLess(abs(_peak_hz(out[:, 1]) / 784.87 - 1.0), self.tolerance)


def _cents(signal: np.ndarray, expected: float) -> float:
    """How far the peak near `expected` Hz is from it, in cents."""
    middle = signal[SR:5 * SR].astype(np.float64)
    size = 1 << 21
    spectrum = np.abs(np.fft.rfft(middle * np.hanning(len(middle)), size))
    low, high = int(expected * 0.9 * size / SR), int(expected * 1.1 * size / SR)
    k = low + int(np.argmax(spectrum[low:high]))
    a, b, c = np.log(spectrum[k - 1:k + 2] + 1e-12)
    found = (k + 0.5 * (a - c) / (a - 2 * b + c)) * SR / size
    return float(abs(1200 * np.log2(found / expected)))


def _kicks() -> tuple[np.ndarray, list[float]]:
    """A 55 Hz decaying kick with a 2 ms noise click, every half second."""
    rng = np.random.default_rng(1)
    signal = np.zeros(6 * SR, dtype=np.float32)
    marks = [1.0 + 0.5 * i for i in range(9)]
    t = np.arange(int(0.25 * SR)) / SR
    for mark in marks:
        at = int(mark * SR)
        signal[at:at + len(t)] += 0.6 * np.sin(2 * np.pi * 55 * t) * np.exp(-t / 0.08)
        signal[at:at + 96] += 0.5 * rng.standard_normal(96)
    return signal, marks


def _pre_echo_db(signal: np.ndarray, marks: list[float]) -> float:
    """Energy just before each hit relative to the hit itself (mean, dB)."""
    values = []
    for mark in marks:
        at = int(mark * SR)
        before = signal[at - int(0.06 * SR):at - int(0.005 * SR)].astype(np.float64)
        after = signal[at:at + int(0.06 * SR)].astype(np.float64)
        values.append(10 * np.log10((np.mean(before ** 2) + 1e-12)
                                    / (np.mean(after ** 2) + 1e-12)))
    return float(np.mean(values))


def _onset(signal: np.ndarray, at_s: float) -> float:
    """When (seconds) the sound near `at_s` first reaches a quarter of its peak."""
    low = int((at_s - 0.05) * SR)
    power = signal[low:int((at_s + 0.06) * SR)].astype(np.float64) ** 2
    envelope = np.sqrt(np.convolve(power, np.ones(48) / 48, mode="same"))
    return (low + int(np.argmax(envelope > 0.25 * envelope.max()))) / SR


class HybridTests(_MethodTests, unittest.TestCase):
    method = "hybrid"
    tolerance = 0.005

    def test_bursts_stay_on_time(self):
        """A hit starts on time. It is copied whole and then resampled, so its
        tail lengthens when the key goes down and its energy centre moves with it.
        """
        marks = [1.0, 2.0, 3.0, 4.0]
        signal = np.zeros(6 * SR, dtype=np.float32)
        t = np.arange(int(0.03 * SR)) / SR
        for mark in marks:
            signal[int(mark * SR):int(mark * SR) + len(t)] = (
                0.8 * np.sin(2 * np.pi * 1000 * t))
        for semitones in (-6, -2, 3, 6):
            with self.subTest(semitones=semitones):
                out = transpose.shift(signal, SR, semitones).samples
                starts = [1000 * abs(_onset(out, m) - _onset(signal, m))
                          for m in marks]
                self.assertLessEqual(max(starts), 5.0)
                centres = [1000 * abs(_centroid(out, m) - _centroid(signal, m))
                           for m in marks]
                self.assertLessEqual(max(centres), 10.0)

    def test_low_and_mid_notes_land_within_five_cents(self):
        for freq in (41.2, 55.0, 82.4, 110.0, 220.0, 440.0, 880.0):
            tone = _sine(freq, 6.0)
            for semitones in (-12, -6, -4, -2, -1, 1, 2, 4, 6, 12):
                with self.subTest(freq=freq, semitones=semitones):
                    out = transpose.shift(tone, SR, semitones).samples
                    off = _cents(out, freq * 2 ** (semitones / 12))
                    self.assertLessEqual(off, 10 if abs(semitones) == 12 else 5)

    def test_every_harmonic_of_a_bass_note_moves(self):
        note = sum(_sine(55.0 * k, 6.0) / k for k in range(1, 6)) * 0.6
        for semitones in (-6, -4, -3, -2, -1, 1, 3, 6):
            out = transpose.shift(note.astype(np.float32), SR, semitones).samples
            for k in range(1, 6):
                with self.subTest(semitones=semitones, harmonic=k):
                    self.assertLessEqual(
                        _cents(out, 55.0 * k * 2 ** (semitones / 12)), 5)

    def test_the_two_bands_add_back_to_the_input(self):
        rng = np.random.default_rng(3)
        kick, _ = _kicks()
        mix = (kick + 0.2 * _sine(302.0, 6.0)
               + 0.05 * rng.standard_normal(6 * SR)).astype(np.float32)
        mix = _stereo(mix, mix[::-1].copy())
        # Both bands go through their whole path with nothing to shift.
        out = transpose._hybrid(mix, SR, 0)
        error = np.linalg.norm((out - mix)[SR:5 * SR])
        self.assertLess(20 * np.log10(error / np.linalg.norm(mix[SR:5 * SR])
                                      + 1e-12), -60.0)

    def test_hits_stay_on_time_when_music_plays_through_them(self):
        """Timing must not depend on whether there is silence between notes."""
        rng = np.random.default_rng(5)
        t = np.arange(20 * SR) / SR
        bed = sum(0.006 * np.sin(2 * np.pi * f * t)
                  for f in (349.2, 440.0, 523.3, 698.5, 880.0))
        bursts = np.zeros(len(t))
        marks = [1.0 + 0.61 * i for i in range(30)]
        ramp = np.minimum(1.0, np.minimum(np.arange(1440), np.arange(1440)[::-1]) / 96)
        for i, mark in enumerate(marks):
            piece = (0.4 * rng.standard_normal(1440) if i % 2 == 0
                     else 0.7 * np.sin(2 * np.pi * 1000 * t[:1440]))
            bursts[int(mark * SR):int(mark * SR) + 1440] = piece * ramp
        for name, signal in (("silent", bursts), ("music", bursts + bed)):
            signal = signal.astype(np.float32)
            for semitones in (-6, -2, 3):
                with self.subTest(background=name, semitones=semitones):
                    out = transpose.shift(signal, SR, semitones).samples
                    errors = [1000 * abs(_centroid(out, m) - _centroid(signal, m))
                              for m in marks]
                    self.assertLessEqual(max(errors), 12.0)

    def test_dense_overtones_stay_in_tune(self):
        """Close-packed partials above the split, as in a bass line's overtones."""
        stack = sum(_sine(55.0 * k, 6.0) for k in range(6, 16)) / 10
        for semitones in (-4, -2, 2):
            out = transpose.shift(stack.astype(np.float32), SR, semitones).samples
            for k in (6, 9, 12, 15):
                with self.subTest(semitones=semitones, harmonic=k):
                    middle = out[SR:5 * SR].astype(np.float64)
                    size = 1 << 21
                    spectrum = np.abs(np.fft.rfft(middle * np.hanning(len(middle)),
                                                  size))
                    want = 55.0 * k * 2 ** (semitones / 12)
                    low = int(want * 0.98 * size / SR)
                    high = int(want * 1.02 * size / SR)
                    found = (low + int(np.argmax(spectrum[low:high]))) * SR / size
                    self.assertLessEqual(abs(1200 * np.log2(found / want)), 5)

    def test_drum_hits_stay_sharp_and_on_time(self):
        kick, marks = _kicks()
        out = transpose.shift(kick, SR, -2).samples
        self.assertLessEqual(_pre_echo_db(out, marks), -15.0)
        errors = [1000 * (_centroid(out, m) - _centroid(kick, m)) for m in marks]
        self.assertLessEqual(max(map(abs, errors)), 5.0,
                             [round(float(e), 1) for e in errors])

    def test_very_short_input(self):
        rng = np.random.default_rng(8)
        for frames in (1, 100, 2000, 9000):
            short = (0.2 * rng.standard_normal((frames, 2))).astype(np.float32)
            for semitones in (-12, 12):
                with self.subTest(frames=frames, semitones=semitones):
                    out = transpose.shift(short, SR, semitones).samples
                    self.assertEqual(out.shape, short.shape)
                    self.assertTrue(np.isfinite(out).all())

    def test_long_input_is_handled_in_pieces(self):
        """Across many internal blocks the tone stays continuous."""
        tone = _sine(110.0, 12.0)
        out = transpose.shift(tone, SR, -2).samples
        frames = out[SR:11 * SR].reshape(-1, 4800).astype(np.float64)
        level = np.sqrt(np.mean(frames ** 2, axis=1))
        self.assertLess(20 * np.log10(level.max() / level.min()), 1.5)


class ResampleTests(_MethodTests, unittest.TestCase):
    method = "resample"
    tolerance = 0.005


@unittest.skipUnless(transpose.has_rubberband(),
                     "this ffmpeg has no rubberband filter")
class RubberbandTests(_MethodTests, unittest.TestCase):
    method = "rubberband"
    tolerance = 0.01


class GuardTests(unittest.TestCase):
    def test_zero_shift_never_calls_ffmpeg(self):
        data = _stereo(_sine(440.0, 0.5), _sine(660.0, 0.5))
        with mock.patch.object(transpose.subprocess, "run",
                               side_effect=AssertionError("ffmpeg called")):
            for method in transpose.METHODS:
                out = transpose.shift(data, SR, 0, method=method)
                self.assertIsNone(out.method)
                np.testing.assert_array_equal(out.samples, data)

    def test_default_method_is_hybrid(self):
        out = transpose.shift(_sine(440.0, 0.5), SR, 1)
        self.assertEqual(out.method, "hybrid")

    def test_bad_shift_is_a_thai_value_error(self):
        data = np.zeros((100, 2), dtype=np.float32)
        for bad in (13, -13, 1.5, "2", True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as ctx:
                    transpose.shift(data, SR, bad)
                self.assertRegex(str(ctx.exception), THAI)

    def test_rubberband_without_the_filter_is_a_thai_value_error(self):
        with mock.patch.object(transpose, "has_rubberband", return_value=False):
            with self.assertRaises(ValueError) as ctx:
                transpose.shift(_sine(440.0, 0.5), SR, 2, method="rubberband")
        self.assertRegex(str(ctx.exception), THAI)
        self.assertIn("rubberband", str(ctx.exception))

    def test_filter_probe_reads_the_filter_list(self):
        for listing, expected in (
                (" .. atempo  A->A  x\n .. rubberband  A->A  y\n", True),
                (" .. atempo  A->A  like rubberband\n", False)):
            transpose.has_rubberband.cache_clear()
            done = subprocess.CompletedProcess([], 0, stdout=listing, stderr="")
            with mock.patch.object(transpose.subprocess, "run",
                                   return_value=done):
                self.assertIs(transpose.has_rubberband(), expected)
        transpose.has_rubberband.cache_clear()


class KeyNameTests(unittest.TestCase):
    def test_transposed_key_and_camelot(self):
        self.assertEqual(transpose_key("A", "minor", -2), ("G", "6A"))
        self.assertEqual(transpose_key("B", "major", 1), ("C", "8B"))
        self.assertEqual(transpose_key("C", "major", -1), ("B", "1B"))
        self.assertEqual(transpose_key("F#", "minor", 12), ("F#", "11A"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
