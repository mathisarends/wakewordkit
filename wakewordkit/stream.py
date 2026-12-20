from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .audio import MODEL_AUDIO_FORMAT, AudioFormat, AudioFrame, Normalizer
from .backend import WakeWordScorer
from .errors import ConfigurationError, StreamError

_BLOCK_SAMPLES = 1280
_SAMPLE_RATE = MODEL_AUDIO_FORMAT.sample_rate
_NO_SAMPLES: NDArray[np.int16] = np.empty(0, dtype=np.int16)


@dataclass(frozen=True, slots=True)
class Detection:
    name: str
    score: float
    sample_index: int | None = None

    @property
    def timestamp(self) -> float | None:
        return None if self.sample_index is None else self.sample_index / _SAMPLE_RATE


class Stream:
    def __init__(
        self,
        models: Mapping[Path, str],
        format: AudioFormat | None,
        *,
        threshold: float,
        vad_threshold: float,
        cooldown: float,
    ) -> None:
        self._normalizer = None if format is None else Normalizer(_checked(format))
        self._score_labels = WakeWordScorer(models, vad_threshold)
        self._threshold = threshold
        self._cooldown = cooldown
        self._pending = _NO_SAMPLES
        self._scored_samples = 0
        self._last_trigger: int | None = None
        self._closed = False

    def feed(
        self, frame: AudioFrame, format: AudioFormat | None = None
    ) -> tuple[Detection, ...]:
        self._require_open()
        normalizer = self._normalizer_for(format)
        samples = normalizer.feed(frame)
        self._normalizer = normalizer
        return tuple(self._score_complete_blocks(samples))

    def finish(self) -> tuple[Detection, ...]:
        self._require_open()
        delayed = _NO_SAMPLES if self._normalizer is None else self._normalizer.finish()
        detections = self._score_complete_blocks(delayed)
        tail, self._pending = self._pending, _NO_SAMPLES
        if tail.size:
            padded = np.pad(tail, (0, _BLOCK_SAMPLES - tail.size))
            detection = self._score(padded, tail.size)
            if detection is not None:
                detections.append(detection)
        self._closed = True
        return tuple(detections)

    def _require_open(self) -> None:
        if self._closed:
            raise StreamError(
                "Stream is finished or failed; call reset() before processing."
            )

    def _normalizer_for(self, format: AudioFormat | None) -> Normalizer:
        requested = None if format is None else _checked(format)
        if self._normalizer is None:
            return Normalizer(requested or MODEL_AUDIO_FORMAT)
        if requested is not None and requested != self._normalizer.format:
            raise StreamError(
                "AudioFormat cannot change within a stream; call reset(format=...)."
            )
        return self._normalizer

    def _score_complete_blocks(self, samples: NDArray[np.int16]) -> list[Detection]:
        if self._pending.size:
            samples = np.concatenate((self._pending, samples))
        complete = samples.size - samples.size % _BLOCK_SAMPLES
        scored = (
            self._score(samples[start : start + _BLOCK_SAMPLES], _BLOCK_SAMPLES)
            for start in range(0, complete, _BLOCK_SAMPLES)
        )
        detections = [detection for detection in scored if detection is not None]
        self._pending = samples[complete:].copy()
        return detections

    def _score(
        self, block: NDArray[np.int16], unpadded_samples: int
    ) -> Detection | None:
        try:
            scores = self._score_labels(block)
        except Exception:
            self._closed = True
            raise
        self._scored_samples += unpadded_samples
        eligible = {
            name: score
            for name, score in scores.items()
            if 0.0 < score <= 1.0 and score >= self._threshold
        }
        if not eligible or self._is_cooling_down():
            return None
        name = max(eligible, key=eligible.__getitem__)
        self._last_trigger = self._scored_samples
        return Detection(name, eligible[name], self._scored_samples)

    def _is_cooling_down(self) -> bool:
        if self._last_trigger is None:
            return False
        elapsed_seconds = (self._scored_samples - self._last_trigger) / _SAMPLE_RATE
        return elapsed_seconds < self._cooldown


def _checked(format: AudioFormat) -> AudioFormat:
    if not isinstance(format, AudioFormat):
        raise ConfigurationError("format must be an AudioFormat.")
    return format
