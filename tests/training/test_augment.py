import random

import numpy as np

from wakewordkit.training.augment import Augmenter

SAMPLE_RATE = 16_000
WINDOW = 2 * SAMPLE_RATE
SECONDS_SPOKEN_IN_EVERY_DRAW = (1.3, 1.6)
SECONDS_WITHOUT_SPEECH_IN_ANY_DRAW = (0.0, 0.7)


def _clean_augmenter(seed: int) -> Augmenter:
    return Augmenter(impulse_responses=[], backgrounds=[], rng=random.Random(seed))


def _tone(seconds: float) -> np.ndarray:
    time = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.5 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)


def _rms(window: np.ndarray, start: float, end: float) -> float:
    segment = window[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)]
    return float(np.sqrt(np.mean(segment.astype(np.float64) ** 2)))


def test_positive_window_ends_the_wake_word_shortly_before_the_window_ends():
    windows = [_clean_augmenter(seed).positive_window(_tone(0.8)) for seed in range(20)]

    spoken = [_rms(w, *SECONDS_SPOKEN_IN_EVERY_DRAW) for w in windows]
    unspoken = [_rms(w, *SECONDS_WITHOUT_SPEECH_IN_ANY_DRAW) for w in windows]
    ratios = [s / max(u, 1.0) for s, u in zip(spoken, unspoken, strict=True)]
    assert {(w.shape, w.dtype) for w in windows} == {((WINDOW,), np.dtype(np.int16))}
    assert min(ratios) > 1.5


def test_long_clips_keep_their_end_in_the_unaugmented_window():
    window = _clean_augmenter(0).unaugmented_window(_tone(3.0))

    loud = np.flatnonzero(np.abs(window.astype(np.float32)) > 3000)
    assert loud[0] < 100
    assert WINDOW - loud[-1] <= 0.11 * SAMPLE_RATE
