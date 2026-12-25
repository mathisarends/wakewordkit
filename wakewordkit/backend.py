from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from .errors import ModelError

_EMBEDDING_SIZE = 96
_FEATURE_BUFFER_MAX_FRAMES = 120


class Model(Protocol):
    def predict(self, audio: NDArray[np.int16]) -> Mapping[str, float]:
        """Score one 80 ms block; the keys are the stems of the model files.

        Feature, prediction and VAD history carry over to the next call.
        """


class WakeWordScorer:
    def __init__(self, models: Mapping[Path, str], vad_threshold: float) -> None:
        paths = [str(path) for path in models]
        self._model = _create_model(paths, vad_threshold)
        self._labels = {path.stem: label for path, label in models.items()}

    def __call__(self, block: NDArray[np.int16]) -> dict[str, float]:
        scores = self._model.predict(block)
        unknown = scores.keys() - self._labels.keys()
        if unknown:
            raise ModelError(f"Backend returned unsupported model labels: {unknown}.")
        return {self._labels[stem]: float(score) for stem, score in scores.items()}


def _create_model(wakeword_model_paths: list[str], vad_threshold: float) -> Model:
    from openwakeword.model import Model as OpenWakeWordModel

    try:
        model = OpenWakeWordModel(
            wakeword_model_paths=wakeword_model_paths, vad_threshold=vad_threshold
        )
    except Exception as exc:
        raise ModelError(
            "Could not load binary openWakeWord-compatible ONNX models: "
            + ", ".join(wakeword_model_paths)
        ) from exc
    feature_buffer = model.preprocessor.feature_buffer
    available_frames = min(_FEATURE_BUFFER_MAX_FRAMES, feature_buffer.shape[0])
    for name, session in model.models.items():
        _validate_session(session, name, available_frames)
    return cast(Model, model)


def _validate_session(session: Any, name: str, available_frames: int) -> None:
    if not (
        _accepts_embeddings(session.get_inputs(), available_frames)
        and _returns_one_score(session.get_outputs())
    ):
        raise ModelError(
            f"Model {name!r} must be a binary openWakeWord ONNX classifier: "
            f"one float32 input [batch, frames, 96] (1 <= frames <= {available_frames})"
            " and one float32 output [batch, 1], with batch=1 or dynamic. "
            "General and multiclass ONNX models are unsupported."
        )


def _accepts_embeddings(inputs: Sequence[Any], available_frames: int) -> bool:
    if not _is_single_float_tensor(inputs, rank=3):
        return False
    batch, frames, embedding_size = inputs[0].shape
    fits_buffer = isinstance(frames, int) and 1 <= frames <= available_frames
    return (
        _supports_batch_one(batch) and fits_buffer and embedding_size == _EMBEDDING_SIZE
    )


def _returns_one_score(outputs: Sequence[Any]) -> bool:
    if not _is_single_float_tensor(outputs, rank=2):
        return False
    batch, score_count = outputs[0].shape
    return _supports_batch_one(batch) and bool(score_count == 1)


def _is_single_float_tensor(tensors: Sequence[Any], rank: int) -> bool:
    return (
        len(tensors) == 1
        and tensors[0].type == "tensor(float)"
        and len(tensors[0].shape) == rank
    )


def _supports_batch_one(dimension: object) -> bool:
    return dimension is None or isinstance(dimension, str) or dimension == 1
