from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from .recipe import FEATURE_DIM, FEATURE_FRAMES

type Features = NDArray[np.floating]


class WakeWordClassifier(nn.Module):
    def __init__(self, layer_dim: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(FEATURE_FRAMES * FEATURE_DIM, layer_dim),
            nn.LayerNorm(layer_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(layer_dim, layer_dim),
            nn.LayerNorm(layer_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(layer_dim, layer_dim),
            nn.LayerNorm(layer_dim),
            nn.ReLU(),
            nn.Linear(layer_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        scores: torch.Tensor = self.layers(features)
        return scores


def predict_scores(
    model: WakeWordClassifier, features: Features, batch_size: int = 8192
) -> NDArray[np.float32]:
    scores = []
    for start in range(0, len(features), batch_size):
        batch = features[start : start + batch_size]
        chunk = np.ascontiguousarray(batch, dtype=np.float32)
        scores.append(model(torch.from_numpy(chunk)).squeeze(1).numpy())
    if not scores:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(scores)


def export_onnx(model: WakeWordClassifier, path: Path) -> None:
    model.eval()
    example = torch.zeros(1, FEATURE_FRAMES, FEATURE_DIM)
    torch.onnx.export(
        model,
        (example,),
        str(path),
        input_names=["input"],
        output_names=["score"],
        dynamic_axes={"input": {0: "batch"}, "score": {0: "batch"}},
        opset_version=13,
        dynamo=False,
    )
