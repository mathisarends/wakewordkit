"""Score audio through WakeWordDetector, the same pipeline applications use."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..audio import MODEL_AUDIO_FORMAT
from ..detector import WakeWordDetector
from ..models import CustomWakeWord
from ._recipe import SAMPLE_RATE

# Report nearly every score; WakeWordDetector ignores scores of exactly 0.
_REPORT_ALL = 1e-6


def scoring_detector(model_path: Path) -> WakeWordDetector:
    wake_word = CustomWakeWord(model_path.stem, model_path)
    return WakeWordDetector(
        wake_word, threshold=_REPORT_ALL, cooldown=0.0, format=MODEL_AUDIO_FORMAT
    )


def peak_score(detector: WakeWordDetector, audio: NDArray[np.float32]) -> float:
    """Highest score while streaming one clip padded with a second of silence."""
    padding = np.zeros(SAMPLE_RATE, dtype=np.float32)
    padded = np.concatenate([padding, audio, padding])
    pcm = np.clip(padded * 32767, -32768, 32767).astype(np.int16)
    detector.reset(format=MODEL_AUDIO_FORMAT)
    detections = detector.process_all_sync(pcm)
    return max((detection.score for detection in detections), default=0.0)
