"""Exercise the pinned openWakeWord backend with real inference, never a fake."""

import numpy as np
import pytest
from openwakeword import model as openwakeword_model

from wakewordkit import AudioFormat, CustomWakeWord, WakeWord, WakeWordDetector

pytestmark = pytest.mark.integration

PREPROCESSOR_STATE = ("raw_data_buffer", "melspectrogram_buffer", "feature_buffer")
VAD_STATE = ("_h", "_c", "prediction_buffer")


@pytest.fixture
def loaded(monkeypatch):
    """Every real openWakeWord model the detectors load, in load order."""
    models = []
    load = openwakeword_model.Model

    def record(**options):
        models.append(load(**options))
        return models[-1]

    monkeypatch.setattr(openwakeword_model, "Model", record)
    return models


def noise(seed, size, amplitude):
    return np.random.default_rng(seed).integers(-amplitude, amplitude, size, np.int16)


def test_20ms_frames_reach_the_model_in_whole_blocks(loaded):
    detector = WakeWordDetector("alexa")
    preprocessor = loaded[0].preprocessor

    results = [detector.process_sync(frame) for frame in np.zeros((15, 320), np.int16)]
    fed = len(preprocessor.raw_data_buffer)
    detector.finish_sync()

    assert results == [None] * 15
    assert (fed, len(preprocessor.raw_data_buffer)) == (3 * 1280, 4 * 1280)


@pytest.mark.parametrize("rate", [8000, 16000, 48000])
def test_backend_state_is_independent_of_input_chunking(loaded, rate):
    source = noise(5, rate * 2 + 3, 10000)
    format = AudioFormat(rate, 1, "pcm_s16le")
    whole, split = WakeWordDetector("alexa"), WakeWordDetector("alexa")

    expected = whole.process_all_sync(source, format=format) + whole.finish_sync()
    parts = np.split(source, [1, 321, 400, 900, 4321, rate + 1])
    actual = [d for part in parts for d in split.process_all_sync(part, format=format)]
    actual += split.finish_sync()

    assert tuple(actual) == expected
    assert loaded[1].prediction_buffer == loaded[0].prediction_buffer
    np.testing.assert_array_equal(
        loaded[1].preprocessor.feature_buffer, loaded[0].preprocessor.feature_buffer
    )


def test_reset_matches_a_fresh_detector_including_vad(loaded):
    source = noise(8, 16007, 20000)
    detector = WakeWordDetector("alexa", vad_threshold=0.5)
    detector.process_all_sync(source)

    detector.reset()
    fresh = WakeWordDetector("alexa", vad_threshold=0.5)
    reset, new = loaded[1], loaded[2]

    for name in PREPROCESSOR_STATE:
        np.testing.assert_array_equal(
            getattr(reset.preprocessor, name), getattr(new.preprocessor, name)
        )
    for name in VAD_STATE:
        np.testing.assert_array_equal(getattr(reset.vad, name), getattr(new.vad, name))
    assert detector.process_all_sync(source) == fresh.process_all_sync(source)


def test_custom_binary_model_detects_under_its_public_label():
    detector = WakeWordDetector(CustomWakeWord("my_alexa", WakeWord.ALEXA.path))

    assert detector.names == ("my_alexa",)
    assert detector.process_sync(np.zeros(1280, np.int16)) is None


def test_corrupt_onnx_has_a_clear_load_error(tmp_path):
    path = tmp_path / "invalid.onnx"
    path.write_bytes(b"not an ONNX graph")

    with pytest.raises(ValueError, match="binary openWakeWord"):
        WakeWordDetector(CustomWakeWord("invalid", path))


def test_feature_model_is_rejected():
    path = WakeWord.ALEXA.path.parent / "embedding_model.onnx"

    with pytest.raises(ValueError, match="binary openWakeWord"):
        WakeWordDetector(CustomWakeWord("features", path))


def test_all_bundled_models_run_together():
    detector = WakeWordDetector()

    assert len(detector.names) == 4
    assert detector.process_all_sync(np.zeros(1280 * 8, np.int16)) == ()
    assert detector.finish_sync() == ()
