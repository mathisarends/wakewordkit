import numpy as np

from wakewordkit import WakeWord
from wakewordkit.training.scoring import peak_score, scoring_detector


def test_peak_score_of_a_clip_does_not_depend_on_the_previous_clip():
    detector = scoring_detector(WakeWord.HEY_JARVIS.path)
    rng = np.random.default_rng(0)
    clip = (rng.standard_normal(16_000) * 0.2).astype(np.float32)
    noise = (rng.standard_normal(32_000) * 0.5).astype(np.float32)

    first = peak_score(detector, clip)
    peak_score(detector, noise)
    again = peak_score(detector, clip)

    assert 0.0 <= first <= 1.0
    assert again == first
