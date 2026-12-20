import asyncio
import math
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import numpy as np

from .audio import AudioFormat, AudioFrame
from .errors import AudioFrameError, ConfigurationError, StreamError
from .models import WakeWordSpec, select_models
from .stream import Detection, Stream


class WakeWordDetector:
    def __init__(
        self,
        *wake_words: WakeWordSpec,
        threshold: float = 0.5,
        vad_threshold: float = 0.0,
        cooldown: float = 1.5,
        format: AudioFormat | None = None,
    ) -> None:
        self._threshold = _number("threshold", threshold, maximum=1.0)
        self._vad_threshold = _number("vad_threshold", vad_threshold, maximum=1.0)
        self._cooldown = _number("cooldown", cooldown)
        self._models = select_models(wake_words)
        self._default_format = format
        self._busy = threading.Lock()
        self._stream = self._open_stream(format)

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def cooldown(self) -> float:
        return self._cooldown

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._models.values())

    def process_sync(
        self, frame: AudioFrame, *, format: AudioFormat | None = None
    ) -> Detection | None:
        return _first(self.process_all_sync(frame, format=format))

    def process_all_sync(
        self, frame: AudioFrame, *, format: AudioFormat | None = None
    ) -> tuple[Detection, ...]:
        with self._exclusive():
            return self._stream.feed(frame, format)

    async def process(
        self, frame: AudioFrame, *, format: AudioFormat | None = None
    ) -> Detection | None:
        detections = await self.process_all(frame, format=format)
        return _first(detections)

    async def process_all(
        self, frame: AudioFrame, *, format: AudioFormat | None = None
    ) -> tuple[Detection, ...]:
        with self._exclusive():
            stream, owned = self._stream, _snapshot(frame)
            return await _complete_despite_cancellation(
                lambda: stream.feed(owned, format)
            )

    def finish_sync(self) -> tuple[Detection, ...]:
        with self._exclusive():
            return self._stream.finish()

    async def finish(self) -> tuple[Detection, ...]:
        with self._exclusive():
            return await _complete_despite_cancellation(self._stream.finish)

    def reset(self, *, format: AudioFormat | None = None) -> None:
        with self._exclusive():
            self._stream = self._open_stream(
                self._default_format if format is None else format
            )

    def _open_stream(self, format: AudioFormat | None) -> Stream:
        return Stream(
            self._models,
            format,
            threshold=self._threshold,
            vad_threshold=self._vad_threshold,
            cooldown=self._cooldown,
        )

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        if not self._busy.acquire(blocking=False):
            raise StreamError(
                "Overlapping detector calls are not allowed; use one ordered stream."
            )
        try:
            yield
        finally:
            self._busy.release()


async def _complete_despite_cancellation[T](operation: Callable[[], T]) -> T:
    worker = asyncio.get_running_loop().run_in_executor(None, operation)
    while True:
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            if worker.cancelled():
                raise
            task = asyncio.current_task()
            if task is not None:
                task.uncancel()
            if worker.done():
                return worker.result()


def _first(detections: tuple[Detection, ...]) -> Detection | None:
    return detections[0] if detections else None


def _number(name: str, value: float, *, maximum: float | None = None) -> float:
    try:
        valid = not isinstance(value, bool) and math.isfinite(value) and value >= 0
        valid = valid and (maximum is None or value <= maximum)
    except (TypeError, OverflowError):
        valid = False
    if not valid:
        bound = (
            f" between 0.0 and {maximum}"
            if maximum is not None
            else " and non-negative"
        )
        raise ConfigurationError(f"{name} must be finite{bound}.")
    return float(value)


def _snapshot(frame: AudioFrame) -> AudioFrame:
    match frame:
        case np.ndarray():
            return frame.copy()
        case memoryview() if not frame.c_contiguous:
            raise AudioFrameError("PCM bytes must be contiguous.")
        case bytes() | bytearray() | memoryview():
            return bytes(frame)
        case _:
            raise AudioFrameError(
                "frame must be PCM bytes, bytearray, memoryview or a NumPy array."
            )
