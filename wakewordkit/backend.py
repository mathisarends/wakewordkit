"""The version-pinned openWakeWord boundary: model files in, labelled scores out."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray


class Model(Protocol):
    def predict(self, audio: NDArray[np.int16]) -> Mapping[str, float]: ...


class Backend:
    """openWakeWord keys scores by model file stem; callers only see public labels.

    The backend also holds the stream's feature, prediction and VAD history, so
    a new stream needs a new backend (loaded on construction).
    """

    def __init__(self, models: Mapping[Path, str], vad_threshold: float) -> None:
        paths = [str(path) for path in models]
        self._model = _create_model(paths, vad_threshold)
        self._labels = {path.stem: label for path, label in models.items()}

    def predict(self, block: NDArray[np.int16]) -> dict[str, float]:
        scores = self._model.predict(block)
        unknown = scores.keys() - self._labels.keys()
        if unknown:
            raise ValueError(f"Backend returned unsupported model labels: {unknown}.")
        return {self._labels[stem]: float(score) for stem, score in scores.items()}


def _create_model(wakeword_model_paths: list[str], vad_threshold: float) -> Model:
    from openwakeword.model import Model as OpenWakeWordModel

    try:
        model = OpenWakeWordModel(
            wakeword_model_paths=wakeword_model_paths, vad_threshold=vad_threshold
        )
    except Exception as exc:
        raise ValueError(
            "Could not load binary openWakeWord-compatible ONNX models: "
            + ", ".join(wakeword_model_paths)
        ) from exc
    for name, session in model.models.items():
        _validate_session(
            session, name, min(120, model.preprocessor.feature_buffer.shape[0])
        )
    return cast(Model, model)


def _validate_session(session: Any, name: str, available_frames: int = 116) -> None:
    inputs, outputs = session.get_inputs(), session.get_outputs()
    message = (
        f"Model {name!r} must be a binary openWakeWord ONNX classifier: "
        f"one float32 input [batch, frames, 96] (1 <= frames <= {available_frames}) "
        "and one float32 output [batch, 1], with batch=1 or dynamic. "
        "General and multiclass ONNX models are unsupported."
    )
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError(message)
    shape, output = inputs[0].shape, outputs[0].shape
    if (
        inputs[0].type != "tensor(float)"
        or outputs[0].type != "tensor(float)"
        or len(shape) != 3
        or not _supports_batch_one(shape[0])
        or not isinstance(shape[1], int)
        or not 1 <= shape[1] <= available_frames
        or shape[2] != 96
        or len(output) != 2
        or not _supports_batch_one(output[0])
        or output[1] != 1
    ):
        raise ValueError(message)


def _supports_batch_one(dimension: Any) -> bool:
    return dimension is None or isinstance(dimension, str) or dimension == 1
