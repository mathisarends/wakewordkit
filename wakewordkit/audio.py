"""The PCM input contract and its conversion to 16 kHz mono model audio."""

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

__all__ = ["MODEL_AUDIO_FORMAT", "AudioFormat", "AudioFrame", "SampleFormat"]

type SampleFormat = Literal["pcm_s16le", "pcm_f32le"]
type AudioFrame = (
    bytes | bytearray | memoryview | NDArray[np.int16] | NDArray[np.float32]
)


@dataclass(frozen=True, slots=True)
class AudioFormat:
    """PCM bytes are interleaved; arrays use (samples, channels), or mono (samples,)."""

    sample_rate: int
    channels: int
    sample_format: SampleFormat

    def __post_init__(self) -> None:
        for name in ("sample_rate", "channels"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.sample_format not in {"pcm_s16le", "pcm_f32le"}:
            raise ValueError("sample_format must be 'pcm_s16le' or 'pcm_f32le'.")

    @property
    def bytes_per_sample(self) -> int:
        return 2 if self.sample_format == "pcm_s16le" else 4

    @property
    def bytes_per_second(self) -> int:
        return self.sample_rate * self.channels * self.bytes_per_sample


MODEL_AUDIO_FORMAT = AudioFormat(16_000, 1, "pcm_s16le")


def decode(frame: AudioFrame, format: AudioFormat) -> NDArray[Any]:
    """Validate a frame and view it as (samples, channels) without converting it."""
    dtype = np.dtype("<i2" if format.sample_format == "pcm_s16le" else "<f4")
    if isinstance(frame, bytes | bytearray | memoryview):
        view = memoryview(frame)
        alignment = format.channels * dtype.itemsize
        if not view.c_contiguous or view.nbytes % alignment:
            raise ValueError(
                "PCM bytes must contain complete, contiguous channel frames."
            )
        array = np.frombuffer(view, dtype=dtype).reshape(-1, format.channels)
    elif isinstance(frame, np.ndarray):
        if frame.dtype != dtype:
            raise ValueError(f"Array dtype must be {dtype} for {format.sample_format}.")
        if frame.ndim == 1 and format.channels == 1:
            array = frame.reshape(-1, 1)
        elif frame.ndim == 2 and frame.shape[1] == format.channels:
            array = frame
        else:
            raise ValueError(
                "Array shape must be (samples, channels), or (samples,) mono."
            )
    else:
        raise TypeError(
            "frame must be PCM bytes, bytearray, memoryview or a NumPy array."
        )
    if format.sample_format == "pcm_f32le" and (
        not np.isfinite(array).all() or np.any(np.abs(array) > 1.0)
    ):
        raise ValueError("Float PCM samples must be finite and within [-1.0, 1.0].")
    return array


def _to_pcm16(samples: NDArray[Any]) -> NDArray[np.int16]:
    return np.clip(np.rint(samples * 32768.0), -32768, 32767).astype(np.int16)


class Normalizer:
    """Convert one stream of PCM frames to 16 kHz mono PCM16.

    SoXR retains filter history, phase and delayed output across feed calls.
    """

    def __init__(self, format: AudioFormat) -> None:
        self.format = format
        self._resampler: Any = None
        if format.sample_rate != MODEL_AUDIO_FORMAT.sample_rate:
            import soxr

            self._resampler = soxr.ResampleStream(
                format.sample_rate, 16_000, 1, dtype="float64", quality="HQ"
            )

    def feed(self, frame: AudioFrame) -> NDArray[np.int16]:
        array = decode(frame, self.format)
        if array.size == 0:
            return np.empty(0, dtype=np.int16)
        if self.format == MODEL_AUDIO_FORMAT:
            # Preserve PCM16 exactly and avoid float conversion for the common case.
            return array[:, 0]
        mono = array.astype(np.float64).mean(axis=1)
        if self.format.sample_format == "pcm_s16le":
            mono /= 32768.0
        if self._resampler is not None:
            mono = self._resampler.resample_chunk(mono)
        return _to_pcm16(mono)

    def finish(self) -> NDArray[np.int16]:
        if self._resampler is None:
            return np.empty(0, dtype=np.int16)
        return _to_pcm16(
            self._resampler.resample_chunk(np.empty(0, dtype=np.float64), last=True)
        )
