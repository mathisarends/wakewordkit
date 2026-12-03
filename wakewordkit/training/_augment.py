"""Turn clean clips into realistic 2 s model windows."""

import random
from pathlib import Path

import numpy as np
import soundfile
from numpy.typing import NDArray
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

from ._recipe import SAMPLE_RATE, WINDOW_SAMPLES

type Audio = NDArray[np.float32]
type Window = NDArray[np.int16]

_MAX_END_PADDING_SECONDS = 0.35


class Augmenter:
    """Places a clip in a window and adds reverb, background noise, EQ and gain."""

    def __init__(
        self,
        impulse_responses: list[Audio],
        backgrounds: list[Audio],
        rng: random.Random,
    ) -> None:
        self._impulse_responses = impulse_responses
        self._backgrounds = backgrounds
        self._rng = rng
        self._np_rng = np.random.default_rng(rng.randrange(2**32))

    def positive_window(self, clip: Audio) -> Window:
        """The wake word ends shortly before the window ends, as when it fires."""
        clip = self._maybe_change_speed(clip)
        return self._finish(self._end_aligned(clip), min_snr=3.0)

    def negative_window(self, clip: Audio) -> Window:
        """Half end-aligned like positives, so near misses are seen exactly where
        the wake word would be; half anywhere, including partial overlap."""
        clip = self._maybe_change_speed(clip)
        if self._rng.random() < 0.5:
            return self._finish(self._end_aligned(clip), min_snr=-5.0)
        window = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        start = self._rng.randint(-clip.size // 2, WINDOW_SAMPLES - clip.size // 2)
        clip_start = max(0, -start)
        window_start = max(0, start)
        length = min(clip.size - clip_start, WINDOW_SAMPLES - window_start)
        window[window_start : window_start + length] = clip[
            clip_start : clip_start + length
        ]
        return self._finish(window, min_snr=-5.0)

    def noise_window(self) -> Window:
        window = self._background_segment() * self._rng.uniform(0.01, 1.0)
        return _to_int16(window, peak=self._rng.uniform(0.005, 0.4))

    def clean_window(self, clip: Audio) -> Window:
        """End-aligned without augmentation, for evaluating real recordings."""
        window = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        end = WINDOW_SAMPLES - int(0.1 * SAMPLE_RATE)
        clip = clip[-end:]
        window[end - clip.size : end] = clip
        return np.clip(window * 32767, -32768, 32767).astype(np.int16)

    def _end_aligned(self, clip: Audio) -> Audio:
        end_padding = int(
            self._rng.uniform(0.0, _MAX_END_PADDING_SECONDS) * SAMPLE_RATE
        )
        window = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        end = WINDOW_SAMPLES - end_padding
        clip = clip[-end:]
        window[end - clip.size : end] = clip
        return window

    def _finish(self, window: Audio, min_snr: float) -> Window:
        if self._impulse_responses and self._rng.random() < 0.5:
            impulse_response = self._rng.choice(self._impulse_responses)
            reverberant = fftconvolve(window, impulse_response)[:WINDOW_SAMPLES]
            window = np.asarray(reverberant, dtype=np.float32)
        if self._rng.random() < 0.3:
            window = self._random_eq(window)
        if self._rng.random() < 0.8:
            snr = self._rng.uniform(min_snr, 30.0)
            window = _mix_at_snr(window, self._background_segment(), snr)
        return _to_int16(window, peak=self._rng.uniform(0.03, 0.95))

    def _maybe_change_speed(self, clip: Audio) -> Audio:
        if self._rng.random() >= 0.3:
            return clip
        up, down = self._rng.choice([(9, 10), (19, 20), (21, 20), (11, 10)])
        return np.asarray(resample_poly(clip, up, down), dtype=np.float32)

    def _random_eq(self, window: Audio) -> Audio:
        if self._rng.random() < 0.5:
            cutoff = self._rng.uniform(80, 400)
            sos = butter(2, cutoff, "highpass", fs=SAMPLE_RATE, output="sos")
        else:
            cutoff = self._rng.uniform(2500, 7000)
            sos = butter(4, cutoff, "lowpass", fs=SAMPLE_RATE, output="sos")
        return np.asarray(sosfilt(sos, window), dtype=np.float32)

    def _background_segment(self) -> Audio:
        if self._backgrounds and self._rng.random() < 0.6:
            source = self._rng.choice(self._backgrounds)
            if source.size >= WINDOW_SAMPLES:
                start = self._rng.randint(0, source.size - WINDOW_SAMPLES)
                return source[start : start + WINDOW_SAMPLES]
            return np.resize(source, WINDOW_SAMPLES)
        return _colored_noise(self._np_rng, self._rng.choice((0.0, 1.0, 2.0)))


def load_audio(path: Path) -> Audio:
    """Mono float32 audio at the model sample rate."""
    audio, sample_rate = soundfile.read(path, dtype="float32", always_2d=True)
    mono = np.asarray(audio, dtype=np.float32).mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        divisor = int(np.gcd(sample_rate, SAMPLE_RATE))
        mono = resample_poly(mono, SAMPLE_RATE // divisor, sample_rate // divisor)
    return np.asarray(mono, dtype=np.float32)


def load_impulse_responses(directory: Path) -> list[Audio]:
    responses = []
    for path in sorted(directory.glob("*.wav")):
        response = load_audio(path)
        responses.append(response / max(float(np.max(np.abs(response))), 1e-6))
    return responses


def _to_int16(window: Audio, peak: float) -> Window:
    current = float(np.max(np.abs(window)))
    if current > 1e-6:
        window = window * (peak / current)
    return np.clip(window * 32767, -32768, 32767).astype(np.int16)


def _mix_at_snr(signal: Audio, noise: Audio, snr_db: float) -> Audio:
    signal_power = float(np.mean(signal**2))
    noise_power = float(np.mean(noise**2))
    if signal_power < 1e-10 or noise_power < 1e-10:
        return signal
    scale = float(np.sqrt(signal_power / (noise_power * 10 ** (snr_db / 10))))
    mixed: Audio = (signal + noise * scale).astype(np.float32)
    return mixed


def _colored_noise(rng: np.random.Generator, exponent: float) -> Audio:
    """White (0), pink (1) or brown (2) noise."""
    bins = WINDOW_SAMPLES // 2 + 1
    spectrum = rng.standard_normal(bins) + 1j * rng.standard_normal(bins)
    frequencies = np.fft.rfftfreq(WINDOW_SAMPLES)
    frequencies[0] = frequencies[1]
    spectrum /= frequencies ** (exponent / 2)
    noise = np.fft.irfft(spectrum, WINDOW_SAMPLES)
    normalized: Audio = (noise / np.max(np.abs(noise))).astype(np.float32)
    return normalized
