import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("onnx")

from wakewordkit import CustomWakeWord, WakeWordDetector  # noqa: E402
from wakewordkit.audio import MODEL_AUDIO_FORMAT  # noqa: E402
from wakewordkit.training._download import npy_header  # noqa: E402
from wakewordkit.training._train import WakeWordClassifier, export_onnx  # noqa: E402


@pytest.mark.integration
def test_exported_model_runs_in_wake_word_detector(tmp_path):
    path = tmp_path / "hey_test.onnx"
    export_onnx(WakeWordClassifier(layer_dim=16), path)

    detector = WakeWordDetector(
        CustomWakeWord("hey_test", path),
        threshold=1e-6,
        cooldown=0.0,
        format=MODEL_AUDIO_FORMAT,
    )
    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(3 * 16_000) * 3000).astype(np.int16)
    detections = detector.process_all_sync(audio)

    assert detector.names == ("hey_test",)
    assert detections
    assert all(0.0 < detection.score <= 1.0 for detection in detections)


def test_npy_header_turns_a_byte_prefix_into_a_valid_array(tmp_path):
    rows = np.arange(3 * 16 * 96, dtype="<f2").reshape(3, 16, 96)
    prefix = tmp_path / "prefix.npy"
    prefix.write_bytes(npy_header(rows.shape, "<f2") + rows.tobytes())

    loaded = np.load(prefix)

    assert len(npy_header(rows.shape, "<f2")) == 128
    np.testing.assert_array_equal(loaded, rows)
