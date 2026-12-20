from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from wakewordkit import MODEL_AUDIO_FORMAT, CustomWakeWord, WakeWordDetector

from .recipe import SAMPLE_RATE

_SMALLEST_REPORTED_SCORE = 1e-6


def scoring_detector(model_path: Path) -> WakeWordDetector:
    wake_word = CustomWakeWord(model_path.stem, model_path)
    return WakeWordDetector(
        wake_word,
        threshold=_SMALLEST_REPORTED_SCORE,
        cooldown=0.0,
        format=MODEL_AUDIO_FORMAT,
    )


def peak_score(detector: WakeWordDetector, audio: NDArray[np.float32]) -> float:
    padding = np.zeros(SAMPLE_RATE, dtype=np.float32)
    padded = np.concatenate([padding, audio, padding])
    pcm = np.clip(padded * 32767, -32768, 32767).astype(np.int16)
    detector.reset(format=MODEL_AUDIO_FORMAT)
    detections = detector.process_all_sync(pcm)
    return max((detection.score for detection in detections), default=0.0)
