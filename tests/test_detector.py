import asyncio
import threading
from contextlib import contextmanager

import numpy as np
import pytest

from wakewordkit import (
    MODEL_AUDIO_FORMAT,
    AudioFormat,
    ConfigurationError,
    Detection,
    ModelError,
    StreamError,
    WakeWordDetector,
)

BLOCK = np.zeros(1280, np.int16)


class InferenceGate:
    def __init__(self, error: Exception | None = None) -> None:
        self.entered, self.opened = threading.Event(), threading.Event()
        self._error = error

    def __call__(self) -> None:
        self.entered.set()
        assert self.opened.wait(5), "the test never opened the gate"
        error, self._error = self._error, None
        if error is not None:
            raise error


@contextmanager
def inference_held_by(gate, detector):
    worker = threading.Thread(target=detector.process_sync, args=(BLOCK,))
    worker.start()
    try:
        assert gate.entered.wait(5)
        yield
    finally:
        gate.opened.set()
        worker.join(5)


def run(coroutine):
    return asyncio.run(asyncio.wait_for(coroutine, 5))


@pytest.mark.parametrize(
    "name,value",
    [
        ("threshold", 1.5),
        ("threshold", float("nan")),
        ("vad_threshold", -1),
        ("vad_threshold", 1.1),
        ("vad_threshold", float("nan")),
        ("cooldown", -1),
        ("cooldown", float("nan")),
        ("cooldown", float("inf")),
    ],
)
def test_invalid_configuration_names_the_option(openwakeword, name, value):
    with pytest.raises(ConfigurationError, match=name):
        WakeWordDetector("alexa", **{name: value})


def test_configuration_is_exposed(openwakeword):
    detector = WakeWordDetector("hey_jarvis", threshold=0.7, cooldown=2)

    assert detector.names == ("hey_jarvis",)
    assert (detector.threshold, detector.cooldown) == (0.7, 2.0)


def test_sync_and_async_calls_continue_one_stream(openwakeword):
    openwakeword.respond(alexa=0.9)
    detector = WakeWordDetector("alexa", cooldown=0)

    assert run(detector.process(BLOCK)) == Detection("alexa", 0.9, 1280)
    assert detector.process_sync(BLOCK) == Detection("alexa", 0.9, 2560)
    assert run(detector.process_all(BLOCK)) == (Detection("alexa", 0.9, 3840),)


def test_process_returns_the_first_of_several_detections(openwakeword):
    openwakeword.respond(alexa=0.9)
    detector = WakeWordDetector("alexa", cooldown=0)

    assert detector.process_sync(np.tile(BLOCK, 3)).sample_index == 1280
    assert len(openwakeword.inputs) == 3


def test_async_finish_flushes_the_tail_and_closes(openwakeword):
    openwakeword.respond(alexa=0.9)
    detector = WakeWordDetector("alexa")
    detector.process_sync(np.zeros(7, np.int16))

    assert run(detector.finish()) == (Detection("alexa", 0.9, 7),)
    with pytest.raises(StreamError, match="reset"):
        run(detector.process(BLOCK))


def test_reset_discards_backend_tail_clock_and_cooldown(openwakeword):
    openwakeword.respond(alexa=0.9)
    detector = WakeWordDetector("alexa")
    detector.process_sync(np.ones(1400, np.int16))

    detector.reset()

    assert len(openwakeword.models) == 2
    assert detector.process_sync(BLOCK) == Detection("alexa", 0.9, 1280)
    np.testing.assert_array_equal(openwakeword.inputs[0], BLOCK)


def test_reset_reopens_a_finished_detector(openwakeword):
    detector = WakeWordDetector("alexa")
    detector.finish_sync()

    with pytest.raises(StreamError, match="reset"):
        detector.process_sync(BLOCK)
    detector.reset()
    assert detector.process_sync(BLOCK) is None


def test_reset_binds_a_new_format(openwakeword):
    detector = WakeWordDetector("alexa")
    detector.process_sync(BLOCK)

    detector.reset(format=AudioFormat(48_000, 1, "pcm_s16le"))

    with pytest.raises(StreamError, match="reset"):
        detector.process_sync(BLOCK, format=MODEL_AUDIO_FORMAT)


def test_reset_format_must_be_an_audio_format(openwakeword):
    with pytest.raises(ConfigurationError, match="AudioFormat"):
        WakeWordDetector("alexa").reset(format=(16_000, 1, "pcm_s16le"))


def test_failed_reset_keeps_the_previous_stream(openwakeword):
    detector = WakeWordDetector("alexa")
    detector.process_sync(np.ones(17, np.int16))
    openwakeword.load_error = OSError("model file vanished")

    with pytest.raises(ModelError, match="Could not load"):
        detector.reset()
    detector.process_sync(np.zeros(1280 - 17, np.int16))
    assert openwakeword.inputs[0][:17].sum() == 17


@pytest.mark.parametrize(
    "overlap",
    [
        lambda detector: detector.process_sync(BLOCK),
        lambda detector: detector.finish_sync(),
        lambda detector: detector.reset(),
        lambda detector: run(detector.process(BLOCK)),
        lambda detector: run(detector.finish()),
    ],
    ids=["process_sync", "finish_sync", "reset", "process", "finish"],
)
def test_overlapping_calls_are_rejected(openwakeword, overlap):
    gate = openwakeword.before_predict = InferenceGate()
    detector = WakeWordDetector("alexa")

    with (
        inference_held_by(gate, detector),
        pytest.raises(StreamError, match="Overlapping"),
    ):
        overlap(detector)


def test_cancelled_admitted_work_still_delivers_its_result(openwakeword):
    openwakeword.respond(alexa=0.9)
    gate = openwakeword.before_predict = InferenceGate()
    detector = WakeWordDetector("alexa", cooldown=0)

    async def scenario():
        task = asyncio.create_task(detector.process(BLOCK))
        assert await asyncio.to_thread(gate.entered.wait, 5)
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0)
        assert not task.done()
        gate.opened.set()
        return await task, task.cancelling()

    assert run(scenario()) == (Detection("alexa", 0.9, 1280), 0)
    assert detector.process_sync(BLOCK).sample_index == 2560


def test_cancelled_failing_work_raises_its_error_and_frees_the_detector(
    openwakeword,
):
    gate = openwakeword.before_predict = InferenceGate(ValueError("inference failed"))
    detector = WakeWordDetector("alexa")

    async def scenario():
        task = asyncio.create_task(detector.process(BLOCK))
        assert await asyncio.to_thread(gate.entered.wait, 5)
        task.cancel()
        gate.opened.set()
        await task

    with pytest.raises(ValueError, match="inference failed"):
        run(scenario())
    detector.reset()
    assert detector.process_sync(BLOCK) is None


def test_cancelling_before_admission_consumes_no_audio(openwakeword):
    openwakeword.respond(alexa=0.9)
    detector = WakeWordDetector("alexa")

    async def scenario():
        task = asyncio.create_task(detector.process(BLOCK))
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError):
        run(scenario())
    assert openwakeword.inputs == []
    assert detector.process_sync(BLOCK) == Detection("alexa", 0.9, 1280)


@pytest.mark.parametrize(
    "frame",
    [np.ones(1280, np.int16), bytearray(np.ones(1280, np.int16).tobytes())],
    ids=["array", "bytearray"],
)
def test_async_processing_owns_a_snapshot_of_the_frame(openwakeword, frame):
    gate = openwakeword.before_predict = InferenceGate()
    detector = WakeWordDetector("alexa")

    async def scenario():
        task = asyncio.create_task(detector.process(frame))
        assert await asyncio.to_thread(gate.entered.wait, 5)
        memoryview(frame).cast("B")[:] = bytes(2560)
        gate.opened.set()
        await task

    run(scenario())
    np.testing.assert_array_equal(openwakeword.inputs[0], np.ones(1280, np.int16))
