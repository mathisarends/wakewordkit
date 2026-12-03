import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from openwakeword import model as openwakeword_model

from wakewordkit.backend import Backend

MODELS = {Path("models/hey_computer.onnx"): "computer"}


def load_classifier(
    monkeypatch,
    *,
    input_shape=(1, 16, 96),
    output_shape=(1, 1),
    input_type="tensor(float)",
    input_count=1,
):
    """Make openWakeWord load one ONNX classifier with these tensors."""
    inputs = [SimpleNamespace(shape=list(input_shape), type=input_type)] * input_count
    outputs = [SimpleNamespace(shape=list(output_shape), type="tensor(float)")]
    model = SimpleNamespace(
        models={
            "hey_computer": SimpleNamespace(
                get_inputs=lambda: inputs,
                get_outputs=lambda: outputs,
            )
        },
        preprocessor=SimpleNamespace(feature_buffer=np.empty((116, 96))),
        predict=lambda audio: {"hey_computer": 0.25},
    )
    monkeypatch.setattr(openwakeword_model, "Model", lambda **options: model)


@pytest.mark.parametrize("batch", [1, None, "dynamic_batch"])
def test_scores_are_keyed_by_public_label(monkeypatch, batch):
    load_classifier(monkeypatch, input_shape=(batch, 16, 96), output_shape=(batch, 1))

    backend = Backend(MODELS, 0.0)

    assert backend.predict(np.zeros(1280, np.int16)) == {"computer": 0.25}


@pytest.mark.parametrize(
    "tensors",
    [
        {"output_shape": (1, 2)},
        {"input_shape": (1, 16, 95)},
        {"input_shape": (1, 121, 96)},
        {"input_type": "tensor(int16)"},
        {"input_count": 2},
    ],
    ids=["multiclass", "features", "frames", "dtype", "inputs"],
)
def test_only_binary_classifiers_are_accepted(monkeypatch, tensors):
    load_classifier(monkeypatch, **tensors)

    with pytest.raises(ValueError, match="binary openWakeWord"):
        Backend(MODELS, 0.0)


def test_load_failures_name_the_models(monkeypatch):
    def fail(**options):
        raise RuntimeError("onnxruntime refused the graph")

    monkeypatch.setattr(openwakeword_model, "Model", fail)

    with pytest.raises(ValueError, match="hey_computer.onnx"):
        Backend(MODELS, 0.0)


def test_load_warnings_stay_visible(monkeypatch):
    load_classifier(monkeypatch)
    load = openwakeword_model.Model

    def warn_then_load(**options):
        warnings.warn("provider warning", UserWarning, stacklevel=2)
        return load(**options)

    monkeypatch.setattr(openwakeword_model, "Model", warn_then_load)

    with pytest.warns(UserWarning, match="provider warning"):
        Backend(MODELS, 0.0)
