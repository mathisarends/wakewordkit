"""One ordered audio stream, synchronous and unaware of threads or event loops.

PCM -> 16 kHz mono PCM16 -> 80 ms model blocks -> scores -> audio-time cooldown
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ._backend import Backend
from ._pcm import Normalizer
from .audio import MODEL_AUDIO_FORMAT, AudioFormat, AudioFrame

BLOCK = 1280
SAMPLE_RATE = MODEL_AUDIO_FORMAT.sample_rate
_NO_SAMPLES: NDArray[np.int16] = np.empty(0, dtype=np.int16)


@dataclass(frozen=True, slots=True)
class Detection:
    """A score and the exclusive end sample of its model window at 16 kHz."""

    name: str
    score: float
    sample_index: int | None = None

    @property
    def timestamp(self) -> float | None:
        return None if self.sample_index is None else self.sample_index / SAMPLE_RATE


class Stream:
    """Everything a reset discards: backend history, resampler, tail, clock, cooldown.

    A stream is never cleared; the detector replaces it. It closes when finished
    or when inference fails, because the backend state is then final or unknown.
    """

    def __init__(
        self,
        models: Mapping[Path, str],
        format: AudioFormat | None,
        *,
        threshold: float,
        vad_threshold: float,
        cooldown: float,
    ) -> None:
        # Bind a known format before the comparatively slow model load.
        self._normalizer = None if format is None else Normalizer(_checked(format))
        self.backend = Backend(models, vad_threshold)
        self._threshold = threshold
        self._cooldown = cooldown
        self._pending = _NO_SAMPLES
        self._clock = 0  # 16 kHz samples scored so far, excluding padding
        self._last_trigger: int | None = None
        self._closed = False

    def feed(
        self, frame: AudioFrame, format: AudioFormat | None = None
    ) -> tuple[Detection, ...]:
        """Score every model block the frame completes, in audio order."""
        self._require_open()
        normalizer = self._normalizer_for(format)
        samples = normalizer.feed(frame)
        # Bound only now: a rejected first frame must not fix the stream's format.
        self._normalizer = normalizer
        return tuple(self._score_complete_blocks(samples))

    def finish(self) -> tuple[Detection, ...]:
        """Flush the resampler, zero-pad the last short block, then close."""
        self._require_open()
        delayed = _NO_SAMPLES if self._normalizer is None else self._normalizer.finish()
        detections = self._score_complete_blocks(delayed)
        tail, self._pending = self._pending, _NO_SAMPLES
        if tail.size:
            detection = self._score(np.pad(tail, (0, BLOCK - tail.size)), tail.size)
            if detection is not None:
                detections.append(detection)
        self._closed = True
        return tuple(detections)

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError(
                "Stream is finished or failed; call reset() before processing."
            )

    def _normalizer_for(self, format: AudioFormat | None) -> Normalizer:
        requested = None if format is None else _checked(format)
        if self._normalizer is None:
            return Normalizer(requested or MODEL_AUDIO_FORMAT)
        if requested is not None and requested != self._normalizer.format:
            raise ValueError(
                "AudioFormat cannot change within a stream; call reset(format=...)."
            )
        return self._normalizer

    def _score_complete_blocks(self, samples: NDArray[np.int16]) -> list[Detection]:
        if self._pending.size:
            samples = np.concatenate((self._pending, samples))
        complete = samples.size - samples.size % BLOCK
        scored = (
            self._score(samples[start : start + BLOCK], BLOCK)
            for start in range(0, complete, BLOCK)
        )
        detections = [detection for detection in scored if detection is not None]
        self._pending = samples[complete:].copy()
        return detections

    def _score(self, block: NDArray[np.int16], valid_samples: int) -> Detection | None:
        """At most one detection per block: the best eligible model, unless cooling."""
        try:
            scores = self.backend.predict(block)
        except Exception:
            self._closed = True
            raise
        self._clock += valid_samples
        # Scores are model outputs; anything outside (0, 1], NaN included, is no hit.
        eligible = {
            name: score
            for name, score in scores.items()
            if 0.0 < score <= 1.0 and score >= self._threshold
        }
        cooling = (
            self._last_trigger is not None
            and (self._clock - self._last_trigger) / SAMPLE_RATE < self._cooldown
        )
        if not eligible or cooling:
            return None
        name = max(eligible, key=eligible.__getitem__)
        self._last_trigger = self._clock
        return Detection(name, eligible[name], self._clock)


def _checked(format: AudioFormat) -> AudioFormat:
    if not isinstance(format, AudioFormat):
        raise TypeError("format must be an AudioFormat.")
    return format
