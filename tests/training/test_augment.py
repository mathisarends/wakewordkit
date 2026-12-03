import random

import numpy as np

from wakewordkit.training.augment import Augmenter

SAMPLE_RATE = 16_000
WINDOW = 2 * SAMPLE_RATE


def _clean_augmenter(seed: int) -> Augmenter:
    return Augmenter(impulse_responses=[], backgrounds=[], rng=random.Random(seed))


def _tone(seconds: float) -> np.ndarray:
    time = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.5 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)


def _rms(window: np.ndarray, start: float, end: float) -> float:
    segment = window[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)]
    return float(np.sqrt(np.mean(segment.astype(np.float64) ** 2)))


def test_positive_window_ends_the_wake_word_shortly_before_the_window_ends():
    # A 0.8 s clip, at most 10 % faster or slower, ending 0-0.35 s before the
    # end, always covers 1.3-1.6 s and never the first 0.7 s, which hold only
    # background noise at a signal-to-noise ratio of at least 3 dB.
    windows = [_clean_augmenter(seed).positive_window(_tone(0.8)) for seed in range(20)]

    ratios = [_rms(w, 1.3, 1.6) / max(_rms(w, 0.0, 0.7), 1.0) for w in windows]
    assert {(w.shape, w.dtype) for w in windows} == {((WINDOW,), np.dtype(np.int16))}
    assert min(ratios) > 1.5


def test_long_clips_keep_their_end_in_the_window():
    window = _clean_augmenter(0).clean_window(_tone(3.0))

    loud = np.flatnonzero(np.abs(window.astype(np.float32)) > 3000)
    assert loud[0] < 100
    assert WINDOW - loud[-1] <= 0.11 * SAMPLE_RATE
