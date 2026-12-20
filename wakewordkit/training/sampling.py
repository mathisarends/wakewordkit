from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
import torch

from .classifier import Features


class Batch(NamedTuple):
    features: torch.Tensor
    labels: torch.Tensor


@dataclass(frozen=True, slots=True)
class BatchSource:
    features: Features
    share: float
    label: int


class BatchSampler:
    def __init__(
        self, sources: dict[str, BatchSource], rng: np.random.Generator
    ) -> None:
        self._sources = sources
        self._rng = rng

    def replace_features(self, name: str, features: Features) -> None:
        self._sources[name] = replace(self._sources[name], features=features)

    def draw(self, batch_size: int) -> Batch:
        sources = [source for source in self._sources.values() if len(source.features)]
        total_share = sum(source.share for source in sources)
        features, labels = [], []
        for source in sources:
            count = max(1, int(batch_size * source.share / total_share))
            indexes = np.sort(self._rng.integers(0, len(source.features), count))
            features.append(np.asarray(source.features[indexes], dtype=np.float32))
            labels.append(np.full(count, source.label, dtype=np.float32))
        feature_tensor = torch.from_numpy(np.concatenate(features))
        label_tensor = torch.from_numpy(np.concatenate(labels))
        return Batch(feature_tensor, label_tensor)
