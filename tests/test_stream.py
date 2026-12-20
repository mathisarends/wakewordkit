import numpy as np
import pytest

from wakewordkit import (
    MODEL_AUDIO_FORMAT,
    AudioFormat,
    AudioFrameError,
    ConfigurationError,
    Detection,
    ModelError,
    StreamError,
    WakeWord,
)
from wakewordkit.stream import Stream

BLOCK = np.zeros(1280, np.int16)


def open_stream(format=None, *, cooldown=0.0):
    return Stream(
        {WakeWord.ALEXA.path: "alexa"},
        format,
        threshold=0.5,
        vad_threshold=0.0,
        cooldown=cooldown,
    )


def test_detection_timestamp_is_audio_time():
    assert Detection("alexa", 0.9, 4000).timestamp == 0.25
    assert Detection("alexa", 0.9).timestamp is None


def test_small_frames_are_scored_in_whole_blocks_without_loss(openwakeword):
    openwakeword.respond(alexa=0.9)
    stream = open_stream()
    source = np.arange(2567, dtype=np.int16)

    parts = np.split(source, [1, 321, 401, 800, 2000])
    detections = [d for part in parts for d in stream.feed(part)] + [*stream.finish()]

    padded = np.pad(source, (0, 3 * 1280 - source.size))
    np.testing.assert_array_equal(np.concatenate(openwakeword.inputs), padded)
    assert [d.sample_index for d in detections] == [1280, 2560, 2567]


def test_zero_cooldown_reports_every_positive_block(openwakeword):
    openwakeword.respond(alexa=0.9)

    assert len(open_stream().feed(np.tile(BLOCK, 8))) == 8


def test_cooldown_runs_on_audio_time_including_negative_blocks(openwakeword):
    openwakeword.respond(alexa=0.9)
    stream = open_stream(cooldown=0.16)

    hits = stream.feed(np.tile(BLOCK, 5))
    openwakeword.respond(alexa=0.1)
    miss = stream.feed(BLOCK)
    openwakeword.respond(alexa=0.9)

    assert [d.sample_index for d in hits] == [1280, 3840, 6400]
    assert miss == ()
    assert stream.feed(BLOCK) == (Detection("alexa", 0.9, 8960),)


@pytest.mark.parametrize("score", [0.1, 0.0, -1.0, 1.1, float("nan"), float("inf")])
def test_low_or_invalid_scores_never_trigger(openwakeword, score):
    openwakeword.respond(alexa=score)

    assert open_stream().feed(BLOCK) == ()


def test_format_cannot_change_within_a_stream(openwakeword):
    stream = open_stream()
    stream.feed(BLOCK)

    with pytest.raises(StreamError, match="reset"):
        stream.feed(BLOCK, AudioFormat(48_000, 1, "pcm_s16le"))


def test_constructor_format_binds_the_stream(openwakeword):
    stream = open_stream(AudioFormat(48_000, 1, "pcm_s16le"))

    with pytest.raises(StreamError, match="reset"):
        stream.feed(BLOCK, MODEL_AUDIO_FORMAT)


def test_rejected_first_frame_does_not_bind_its_format(openwakeword):
    openwakeword.respond(alexa=0.9)
    stream = open_stream()

    with pytest.raises(AudioFrameError, match="shape"):
        stream.feed(BLOCK, AudioFormat(16_000, 2, "pcm_s16le"))
    assert stream.feed(BLOCK) == (Detection("alexa", 0.9, 1280),)


def test_format_must_be_an_audio_format(openwakeword):
    with pytest.raises(ConfigurationError, match="AudioFormat"):
        open_stream().feed(BLOCK, (16_000, 1, "pcm_s16le"))


def test_finish_scores_the_padded_tail_and_closes(openwakeword):
    openwakeword.respond(alexa=0.9)
    stream = open_stream()

    assert stream.feed(np.zeros(7, np.int16)) == ()
    assert stream.finish() == (Detection("alexa", 0.9, 7),)
    with pytest.raises(StreamError, match="reset"):
        stream.feed(BLOCK)
    with pytest.raises(StreamError, match="reset"):
        stream.finish()


def test_inference_failure_closes_the_stream(openwakeword):
    openwakeword.scores = {"unexpected": 0.9}
    stream = open_stream()

    with pytest.raises(ModelError, match="labels"):
        stream.feed(BLOCK)
    with pytest.raises(StreamError, match="reset"):
        stream.feed(BLOCK)
