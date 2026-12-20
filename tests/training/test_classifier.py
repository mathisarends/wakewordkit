import numpy as np
import pytest

from wakewordkit import MODEL_AUDIO_FORMAT, CustomWakeWord, WakeWordDetector
from wakewordkit.training.classifier import WakeWordClassifier, export_onnx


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
    audio = (np.random.default_rng(0).standard_normal(48_000) * 3000).astype(np.int16)

    detections = detector.process_all_sync(audio)

    assert detector.names == ("hey_test",)
    assert detections
    assert all(0.0 < detection.score <= 1.0 for detection in detections)
