from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import NDArray
from openwakeword import model as openwakeword_model

from wakewordkit import WakeWord

_BINARY_CLASSIFIER = SimpleNamespace(
    get_inputs=lambda: [SimpleNamespace(shape=[1, 16, 96], type="tensor(float)")],
    get_outputs=lambda: [SimpleNamespace(shape=[1, 1], type="tensor(float)")],
)


class FakeModel:
    """Takes the place of openwakeword.model.Model; its loader decides the scores."""

    def __init__(self, loader: "FakeOpenWakeWord", paths: list[str]) -> None:
        self.models = {Path(path).stem: _BINARY_CLASSIFIER for path in paths}
        self.preprocessor = SimpleNamespace(feature_buffer=np.empty((116, 96)))
        self.inputs: list[NDArray[np.int16]] = []
        self._loader = loader

    def predict(self, audio: NDArray[np.int16]) -> dict[str, float]:
        assert audio.dtype == np.int16 and audio.shape == (1280,)
        self._loader.before_predict()
        self.inputs.append(audio.copy())
        return self._loader.scores


class FakeOpenWakeWord:
    """Loads a FakeModel per stream and records every model it loaded."""

    def __init__(self) -> None:
        self.scores: dict[str, float] = {}
        self.models: list[FakeModel] = []
        self.load_error: Exception | None = None
        self.before_predict: Callable[[], None] = lambda: None

    def __call__(
        self, *, wakeword_model_paths: list[str], vad_threshold: float
    ) -> FakeModel:
        if self.load_error is not None:
            raise self.load_error
        self.models.append(FakeModel(self, wakeword_model_paths))
        return self.models[-1]

    @property
    def inputs(self) -> list[NDArray[np.int16]]:
        """The blocks the current stream's model has scored."""
        return self.models[-1].inputs

    def respond(self, **scores: float) -> None:
        """Score every following block with these built-in wake word scores."""
        self.scores = {
            WakeWord[name.upper()].path.stem: s for name, s in scores.items()
        }


@pytest.fixture
def openwakeword(monkeypatch: pytest.MonkeyPatch) -> FakeOpenWakeWord:
    fake = FakeOpenWakeWord()
    monkeypatch.setattr(openwakeword_model, "Model", fake)
    return fake
