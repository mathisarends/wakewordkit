"""The public detector: configuration, exclusive access and the sync/async surface."""

import asyncio
import math
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import numpy as np

from ._stream import Detection, Stream
from .audio import AudioFormat, AudioFrame
from .models import WakeWordSpec, select_models

__all__ = ["Detection", "WakeWordDetector", "WakeWordSpec"]


class WakeWordDetector:
    """One instance processes one ordered stream; overlapping calls are rejected."""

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
        """Return the first detection; use process_all_sync for bulk input."""
        return _first(self.process_all_sync(frame, format=format))

    def process_all_sync(
        self, frame: AudioFrame, *, format: AudioFormat | None = None
    ) -> tuple[Detection, ...]:
        """Return all detections from complete model blocks in audio order."""
        with self._exclusive():
            return self._stream.feed(frame, format)

    async def process(
        self, frame: AudioFrame, *, format: AudioFormat | None = None
    ) -> Detection | None:
        """Return the first detection, deferring cancellation of accepted work."""
        return _first(await self.process_all(frame, format=format))

    async def process_all(
        self, frame: AudioFrame, *, format: AudioFormat | None = None
    ) -> tuple[Detection, ...]:
        """Return every detection; reject overlaps before submitting worker work."""
        with self._exclusive():
            # The worker must not observe the caller mutating its buffer.
            stream, owned = self._stream, _snapshot(frame)
            return await _complete(lambda: stream.feed(owned, format))

    def finish_sync(self) -> tuple[Detection, ...]:
        """Flush the resampler, zero-pad the last model block, then close."""
        with self._exclusive():
            return self._stream.finish()

    async def finish(self) -> tuple[Detection, ...]:
        """Finish off the event loop, deferring cancellation of accepted work."""
        with self._exclusive():
            return await _complete(self._stream.finish)

    def reset(self, *, format: AudioFormat | None = None) -> None:
        """Start a fresh stream including feature, VAD and cooldown state."""
        with self._exclusive():
            # Model.reset() only clears predictions in openWakeWord 0.4.0, so the
            # stream and its backend are replaced. A failed load keeps the old one.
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
        """Admit one operation at a time; overlaps fail instead of queueing."""
        if not self._busy.acquire(blocking=False):
            raise RuntimeError(
                "Overlapping detector calls are not allowed; use one ordered stream."
            )
        try:
            yield
        finally:
            self._busy.release()


async def _complete[T](operation: Callable[[], T]) -> T:
    """Run blocking work in a worker thread and always wait for its outcome.

    An executor Future is not an independently cancellable asyncio Task. Shield
    it, drain it even on repeated caller cancellation, and deliver its result or
    exception before the caller can start another operation on the stream.
    """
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
        raise ValueError(f"{name} must be finite{bound}.")
    return float(value)


def _snapshot(frame: AudioFrame) -> AudioFrame:
    if isinstance(frame, np.ndarray):
        return frame.copy()
    if isinstance(frame, memoryview) and not frame.c_contiguous:
        raise ValueError("PCM bytes must be contiguous.")
    if isinstance(frame, bytes | bytearray | memoryview):
        return bytes(frame)
    raise TypeError("frame must be PCM bytes, bytearray, memoryview or a NumPy array.")
