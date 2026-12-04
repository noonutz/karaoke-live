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

    def test_default_method_is_resample(self):
        out = transpose.shift(_sine(440.0, 0.5), SR, 1)
        self.assertEqual(out.method, "resample")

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
