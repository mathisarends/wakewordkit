import asyncio
import sys
import threading
from types import SimpleNamespace

import pytest


class FakeRawInputStream:
    """Takes the place of sounddevice.RawInputStream; records every opened stream."""

    opened: list["FakeRawInputStream"] = []
    start_error: Exception | None = None
    stop_error: Exception | None = None

    def __init__(self, **options):
        self.closed = False
        self.opened.append(self)

    def start(self):
        if self.start_error is not None:
            raise self.start_error

    def stop(self):
        if self.stop_error is not None:
            raise self.stop_error

    def close(self):
        self.closed = True


@pytest.fixture
def device(monkeypatch):
    monkeypatch.setattr(FakeRawInputStream, "opened", [])
    sounddevice = SimpleNamespace(RawInputStream=FakeRawInputStream)
    monkeypatch.setitem(sys.modules, "sounddevice", sounddevice)
    return FakeRawInputStream


@pytest.fixture
def microphone(device, load_example):
    return load_example("microphone")


def run(coroutine):
    return asyncio.run(asyncio.wait_for(coroutine, 5))


async def enter_and_leave(source):
    async with source:
        pass


def test_start_failure_closes_the_allocated_stream(device, microphone, monkeypatch):
    monkeypatch.setattr(device, "start_error", RuntimeError("start failed"))
    source = microphone.MicrophoneFrames()

    with pytest.raises(RuntimeError, match="start failed"):
        run(enter_and_leave(source))
    assert device.opened[0].closed
    assert source._stream is None
    assert source._closed


def test_stop_failure_still_closes_the_stream(device, microphone, monkeypatch):
    monkeypatch.setattr(device, "stop_error", RuntimeError("stop failed"))

    with pytest.raises(RuntimeError, match="stop failed"):
        run(enter_and_leave(microphone.MicrophoneFrames()))
    assert device.opened[0].closed


def test_callback_backlog_is_bounded_before_the_event_loop_runs(microphone):
    notifications = []
    overflow = SimpleNamespace(input_overflow=False)

    async def scenario():
        async with microphone.MicrophoneFrames(queue_seconds=0.16) as source:
            loop = source._loop
            source._loop = SimpleNamespace(call_soon_threadsafe=notifications.append)
            for n in range(1000):
                source._on_audio(bytes([n % 256]), 1, None, overflow)
            source._loop = loop
            buffered = len(source._buffer)
            notifications.pop()()
            return buffered, source.dropped_frames, [await source.read() for _ in "ab"]

    buffered, dropped, frames = run(scenario())

    assert (buffered, dropped) == (2, 998)
    assert frames == [bytes([998 % 256]), bytes([999 % 256])]
    assert notifications == []


def test_cancelled_entry_waits_for_the_device_then_closes(
    device, microphone, monkeypatch
):
    entered, release = threading.Event(), threading.Event()

    def slow_start(stream):
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(device, "start", slow_start)
    source = microphone.MicrophoneFrames()

    async def scenario():
        task = asyncio.create_task(source.__aenter__())
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        release.set()
        await task

    with pytest.raises(asyncio.CancelledError):
        run(scenario())
    assert device.opened[0].closed
    assert source._stream is None
