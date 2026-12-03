"""Train the wake-word classifier on embedding windows and export it as ONNX."""

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from .recipe import FEATURE_DIM, FEATURE_FRAMES, Recipe, Workspace

logger = logging.getLogger(__name__)

type _Features = NDArray[np.floating]

_EVAL_EVERY = 1000
_MINE_EVERY = 2000
_MINE_SAMPLE = 300_000
_MINE_SCORE = 0.05
_MAX_MINED = 50_000
# openWakeWord scores every 80 ms; a cooldown keeps one utterance from
# counting as several false activations.
_FRAME_SECONDS = 0.08
_COOLDOWN_FRAMES = 19
_THRESHOLD = 0.5


class WakeWordClassifier(nn.Module):
    """openWakeWord-style head: 16x96 speech embeddings -> one score."""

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


@dataclass(frozen=True, slots=True)
class Evaluation:
    step: int
    synthetic_recall: float
    recorded_recall: float | None
    recorded_clean_recall: float | None
    adversarial_false_accept_rate: float
    sentence_false_accept_rate: float
    recorded_negative_false_accept_rate: float | None
    false_positives_per_hour: float


class _Batch(NamedTuple):
    features: torch.Tensor
    labels: torch.Tensor


class _Rank(NamedTuple):
    """Checkpoints within the false-activation budget first, then by score."""

    within_budget: float
    score: float


class _Sampler:
    """Draws batches with a fixed share per source from memory-mapped sets."""

    def __init__(
        self,
        sources: dict[str, tuple[_Features, float, int]],
        rng: np.random.Generator,
    ) -> None:
        self._sources = sources
        self._rng = rng

    def replace(self, name: str, features: _Features) -> None:
        _, share, label = self._sources[name]
        self._sources[name] = (features, share, label)

    def batch(self, batch_size: int) -> _Batch:
        sources = [source for source in self._sources.values() if len(source[0])]
        total_share = sum(share for _, share, _ in sources)
        features, labels = [], []
        for source, share, label in sources:
            count = max(1, int(batch_size * share / total_share))
            indexes = np.sort(self._rng.integers(0, len(source), count))
            features.append(np.asarray(source[indexes], dtype=np.float32))
            labels.append(np.full(count, label, dtype=np.float32))
        feature_tensor = torch.from_numpy(np.concatenate(features))
        label_tensor = torch.from_numpy(np.concatenate(labels))
        return _Batch(feature_tensor, label_tensor)


def train(recipe: Recipe, workspace: Workspace, seed: int = 0) -> Path:
    """Train, keep the best checkpoint within the false-activation budget, export."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    settings = recipe.training
    sets = _load_feature_sets(workspace.features)
    acav: _Features = np.load(workspace.acav_features, mmap_mode="r")
    validation = np.load(workspace.validation_features).astype(np.float32)
    empty: _Features = np.empty((0, FEATURE_FRAMES, FEATURE_DIM), np.float16)

    positives = _concat(sets, "positive_train", "recorded_positive_train")
    near_misses = _concat(sets, "adversarial_train", "recorded_negative_train")
    # Mostly negatives, as in openWakeWord: false activations come from the long
    # tail of ordinary audio, so the model has to see a lot of it.
    sampler = _Sampler(
        {
            "positive": (positives, 0.15, 1),
            "near_miss": (near_misses, 0.22, 0),
            "sentences": (sets.get("sentences_train", empty), 0.05, 0),
            "noise": (sets.get("noise_train", empty), 0.03, 0),
            "acav": (acav, 0.40, 0),
            "mined": (empty, 0.15, 0),
        },
        rng,
    )
    logger.info(
        "Training on %d positive and %d near-miss windows plus %d ACAV windows",
        len(positives),
        len(near_misses),
        len(acav),
    )

    model = WakeWordClassifier(settings.layer_dim)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=1e-3
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=settings.learning_rate,
        total_steps=settings.steps,
        pct_start=0.1,
    )
    history: list[Evaluation] = []
    best_key: _Rank | None = None
    best_state: dict[str, torch.Tensor] = {}
    mined = empty

    for step in range(1, settings.steps + 1):
        model.train()
        features, labels = sampler.batch(settings.batch_size)
        scores = model(features).squeeze(1)
        # Negatives weigh more as training goes on, pushing false activations
        # down once the positives are learned.
        ramp = min(1.0, step / (0.5 * settings.steps))
        negative_weight = 1.0 + (settings.max_negative_weight - 1.0) * ramp
        weights = torch.where(labels > 0.5, 1.0, negative_weight)
        loss = nn.functional.binary_cross_entropy(scores, labels, weight=weights)
        optimizer.zero_grad()
        torch.autograd.backward(loss)
        optimizer.step()
        scheduler.step()

        if step % _MINE_EVERY == 0:
            mined = _mine_hard_negatives(model, acav, mined, rng)
            sampler.replace("mined", mined)

        if step % _EVAL_EVERY == 0 or step == settings.steps:
            evaluation = _evaluate(model, sets, validation, step)
            history.append(evaluation)
            _log(evaluation, float(loss.item()))
            if step >= settings.steps // 3:
                key = _selection_key(
                    evaluation, settings.target_false_positives_per_hour
                )
                if best_key is None or key > best_key:
                    best_key = key
                    best_state = {
                        name: value.clone()
                        for name, value in model.state_dict().items()
                    }

    if best_state:
        model.load_state_dict(best_state)
    selected = _evaluate(model, sets, validation, step=-1)
    workspace.runs.mkdir(parents=True, exist_ok=True)
    export_onnx(model, workspace.model)
    report = {
        "model": str(workspace.model),
        "selected": asdict(selected),
        "history": [asdict(evaluation) for evaluation in history],
    }
    report_path = workspace.runs / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Selected checkpoint: %s", asdict(selected))
    logger.info("Exported %s", workspace.model)
    return workspace.model


def export_onnx(  # smelt: ignore[VIS009] -- train() needs gigabytes of features
    model: WakeWordClassifier, path: Path
) -> None:
    """Export with input (batch, 16, 96), the shape openWakeWord feeds."""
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


@torch.no_grad()
def _mine_hard_negatives(
    model: WakeWordClassifier,
    acav: _Features,
    mined: _Features,
    rng: np.random.Generator,
) -> _Features:
    """Collect ACAV windows the model currently scores too high."""
    model.eval()
    size = min(_MINE_SAMPLE, len(acav))
    indexes = np.sort(rng.choice(len(acav), size=size, replace=False))
    sample = acav[indexes]
    hard = sample[_predict(model, sample) >= _MINE_SCORE]
    pool = np.concatenate([mined, hard.astype(np.float16)])
    if len(pool) > _MAX_MINED:
        pool = pool[rng.choice(len(pool), _MAX_MINED, replace=False)]
    logger.info("Mined %d hard negatives (pool %d)", len(hard), len(pool))
    return pool


def _selection_key(evaluation: Evaluation, target_fp_per_hour: float) -> _Rank:
    """Prefer checkpoints within the false-activation budget, then recall."""
    recall = (
        evaluation.recorded_recall
        if evaluation.recorded_recall is not None
        else evaluation.synthetic_recall
    )
    if evaluation.false_positives_per_hour <= target_fp_per_hour:
        return _Rank(1.0, recall - evaluation.adversarial_false_accept_rate)
    return _Rank(0.0, -evaluation.false_positives_per_hour)


@torch.no_grad()
def _evaluate(
    model: WakeWordClassifier,
    sets: dict[str, _Features],
    validation: _Features,
    step: int,
) -> Evaluation:
    model.eval()

    def rate(name: str) -> float | None:
        features = sets.get(name)
        if features is None or len(features) == 0:
            return None
        return float(np.mean(_predict(model, features) >= _THRESHOLD))

    return Evaluation(
        step=step,
        synthetic_recall=rate("positive_test") or 0.0,
        recorded_recall=rate("recorded_positive_test"),
        recorded_clean_recall=rate("recorded_positive_test_clean"),
        adversarial_false_accept_rate=rate("adversarial_test") or 0.0,
        sentence_false_accept_rate=rate("sentences_test") or 0.0,
        recorded_negative_false_accept_rate=rate("recorded_negative_test"),
        false_positives_per_hour=_false_positives_per_hour(model, validation),
    )


def _false_positives_per_hour(model: WakeWordClassifier, stream: _Features) -> float:
    """Slide over ~11 h of continuous embeddings and count distinct activations."""
    windows = np.lib.stride_tricks.sliding_window_view(stream, FEATURE_FRAMES, axis=0)
    scores = _predict(model, windows.transpose(0, 2, 1))
    activations = 0
    cooldown_until = -1
    for index in np.flatnonzero(scores >= _THRESHOLD):
        if index > cooldown_until:
            activations += 1
            cooldown_until = int(index) + _COOLDOWN_FRAMES
    hours = len(stream) * _FRAME_SECONDS / 3600
    return activations / hours


def _predict(
    model: WakeWordClassifier, features: _Features, batch: int = 8192
) -> NDArray[np.float32]:
    scores = []
    for start in range(0, len(features), batch):
        chunk = np.ascontiguousarray(features[start : start + batch], dtype=np.float32)
        scores.append(model(torch.from_numpy(chunk)).squeeze(1).numpy())
    if not scores:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(scores)


def _log(evaluation: Evaluation, loss: float) -> None:
    logger.info(
        "step %d loss %.4f | recall synth %.3f rec %s | false accepts "
        "near-miss %.3f sentences %.3f rec %s | fp/h %.2f",
        evaluation.step,
        loss,
        evaluation.synthetic_recall,
        _format(evaluation.recorded_recall),
        evaluation.adversarial_false_accept_rate,
        evaluation.sentence_false_accept_rate,
        _format(evaluation.recorded_negative_false_accept_rate),
        evaluation.false_positives_per_hour,
    )


def _load_feature_sets(directory: Path) -> dict[str, _Features]:
    return {path.stem: np.load(path) for path in sorted(directory.glob("*.npy"))}


def _concat(sets: dict[str, _Features], *names: str) -> _Features:
    parts = [sets[name] for name in names if name in sets and len(sets[name])]
    if not parts:
        return np.empty((0, FEATURE_FRAMES, FEATURE_DIM), np.float16)
    return np.concatenate(parts)


def _format(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"
