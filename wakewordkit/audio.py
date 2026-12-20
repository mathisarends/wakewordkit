from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from .errors import AudioFrameError, ConfigurationError

_PCM16_FULL_SCALE = 32_768.0

type SampleFormat = Literal["pcm_s16le", "pcm_f32le"]
type AudioFrame = (
    bytes | bytearray | memoryview | NDArray[np.int16] | NDArray[np.float32]
)


def _require_positive_integer(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigurationError(f"{name} must be a positive integer.")


def _require_sample_format(sample_format: str) -> None:
    if sample_format not in {"pcm_s16le", "pcm_f32le"}:
        raise ConfigurationError("sample_format must be 'pcm_s16le' or 'pcm_f32le'.")


@dataclass(frozen=True, slots=True)
class AudioFormat:
    sample_rate: int
    channels: int
    sample_format: SampleFormat

    def __post_init__(self) -> None:
        _require_positive_integer("sample_rate", self.sample_rate)
        _require_positive_integer("channels", self.channels)
        _require_sample_format(self.sample_format)

    @property
    def bytes_per_sample(self) -> int:
        return 2 if self.sample_format == "pcm_s16le" else 4

    @property
    def bytes_per_second(self) -> int:
        return self.sample_rate * self.channels * self.bytes_per_sample


MODEL_AUDIO_FORMAT = AudioFormat(16_000, 1, "pcm_s16le")


class Normalizer:
    def __init__(self, format: AudioFormat) -> None:
        self.format = format
        self._resampler: Any = None
        if format.sample_rate != MODEL_AUDIO_FORMAT.sample_rate:
            import soxr

            self._resampler = soxr.ResampleStream(
                format.sample_rate,
                MODEL_AUDIO_FORMAT.sample_rate,
                MODEL_AUDIO_FORMAT.channels,
                dtype="float64",
                quality="HQ",
            )

    def feed(self, frame: AudioFrame) -> NDArray[np.int16]:
        array = _decode(frame, self.format)
        if array.size == 0:
            return np.empty(0, dtype=np.int16)
        if self.format == MODEL_AUDIO_FORMAT:
            return array[:, 0]
        mono = array.astype(np.float64).mean(axis=1)
        if self.format.sample_format == "pcm_s16le":
            mono /= _PCM16_FULL_SCALE
        if self._resampler is not None:
            mono = self._resampler.resample_chunk(mono)
        return _to_pcm16(mono)

    def finish(self) -> NDArray[np.int16]:
        if self._resampler is None:
            return np.empty(0, dtype=np.int16)
        delayed = self._resampler.resample_chunk(
            np.empty(0, dtype=np.float64), last=True
        )
        return _to_pcm16(delayed)


def _decode(frame: AudioFrame, format: AudioFormat) -> NDArray[Any]:
    match frame:
        case bytes() | bytearray() | memoryview():
            array = _view_bytes(frame, format)
        case np.ndarray():
            array = _view_array(frame, format)
        case _:
            raise AudioFrameError(
                "frame must be PCM bytes, bytearray, memoryview or a NumPy array."
            )
    if format.sample_format == "pcm_f32le" and (
        not np.isfinite(array).all() or np.any(np.abs(array) > 1.0)
    ):
        raise AudioFrameError(
            "Float PCM samples must be finite and within [-1.0, 1.0]."
        )
    return array


def _view_bytes(
    frame: bytes | bytearray | memoryview, format: AudioFormat
) -> NDArray[Any]:
    view = memoryview(frame)
    channel_frame_bytes = format.channels * format.bytes_per_sample
    if not view.c_contiguous or view.nbytes % channel_frame_bytes:
        raise AudioFrameError(
            "PCM bytes must contain complete, contiguous channel frames."
        )
    interleaved = np.frombuffer(view, dtype=_dtype(format))
    return interleaved.reshape(-1, format.channels)


def _view_array(frame: NDArray[Any], format: AudioFormat) -> NDArray[Any]:
    dtype = _dtype(format)
    if frame.dtype != dtype:
        raise AudioFrameError(
            f"Array dtype must be {dtype} for {format.sample_format}."
        )
    if frame.ndim == 1 and format.channels == 1:
        return frame.reshape(-1, 1)
    if frame.ndim == 2 and frame.shape[1] == format.channels:
        return frame
    raise AudioFrameError(
        "Array shape must be (samples, channels), or (samples,) mono."
    )


def _dtype(format: AudioFormat) -> np.dtype[Any]:
    return np.dtype("<i2" if format.sample_format == "pcm_s16le" else "<f4")


def _to_pcm16(samples: NDArray[Any]) -> NDArray[np.int16]:
    scaled = np.rint(samples * _PCM16_FULL_SCALE)
    return np.clip(scaled, -32768, 32767).astype(np.int16)
