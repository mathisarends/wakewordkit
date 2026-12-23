import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .classifier import Features, WakeWordClassifier, export_onnx, predict_scores
from .evaluation import CheckpointRank, Evaluation, evaluate, rank_checkpoint
from .recipe import (
    FEATURE_DIM,
    FEATURE_FRAMES,
    Recipe,
    TrainingSettings,
    Workspace,
)
from .sampling import BatchSampler, BatchSource

logger = logging.getLogger(__name__)

_EVAL_EVERY = 1000
_MINE_EVERY = 2000
_MINE_SAMPLE = 300_000
_MINE_SCORE = 0.05
_MAX_MINED = 50_000


def train(recipe: Recipe, workspace: Workspace, seed: int = 0) -> Path:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    settings = recipe.training
    sets = _load_feature_sets(workspace.features)
    acav: Features = np.load(workspace.acav_features, mmap_mode="r")
    validation = np.load(workspace.validation_features).astype(np.float32)
    empty: Features = np.empty((0, FEATURE_FRAMES, FEATURE_DIM), np.float16)

    positives = _concat(sets, "positive_train", "recorded_positive_train")
    near_misses = _concat(sets, "adversarial_train", "recorded_negative_train")
    sentences = sets.get("sentences_train", empty)
    noise = sets.get("noise_train", empty)
    sampler = BatchSampler(
        {
            "positive": BatchSource(positives, share=0.15, label=1),
            "near_miss": BatchSource(near_misses, share=0.22, label=0),
            "sentences": BatchSource(sentences, share=0.05, label=0),
            "noise": BatchSource(noise, share=0.03, label=0),
            "acav": BatchSource(acav, share=0.40, label=0),
            "mined": BatchSource(empty, share=0.15, label=0),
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
    best_rank: CheckpointRank | None = None
    best_state: dict[str, torch.Tensor] = {}
    mined = empty

    for step in range(1, settings.steps + 1):
        model.train()
        features, labels = sampler.draw(settings.batch_size)
        scores = model(features).squeeze(1)
        weights = torch.where(labels > 0.5, 1.0, _negative_weight(step, settings))
        loss = nn.functional.binary_cross_entropy(scores, labels, weight=weights)
        optimizer.zero_grad()
        torch.autograd.backward(loss)
        optimizer.step()
        scheduler.step()

        if step % _MINE_EVERY == 0:
            mined = _mine_hard_negatives(model, acav, mined, rng=rng)
            sampler.replace_features("mined", mined)

        if step % _EVAL_EVERY == 0 or step == settings.steps:
            evaluation = evaluate(model, sets, validation, step=step)
            history.append(evaluation)
            _log(evaluation, float(loss.item()))
            if step >= settings.steps // 3:
                rank = rank_checkpoint(
                    evaluation, settings.target_false_positives_per_hour
                )
                if best_rank is None or rank > best_rank:
                    best_rank = rank
                    best_state = {
                        name: value.clone()
                        for name, value in model.state_dict().items()
                    }

    if best_state:
        model.load_state_dict(best_state)
    selected = evaluate(model, sets, validation, step=-1)
    workspace.runs.mkdir(parents=True, exist_ok=True)
    export_onnx(model, workspace.model)
    _write_report(workspace, selected, history)
    logger.info("Selected checkpoint: %s", asdict(selected))
    logger.info("Exported %s", workspace.model)
    return workspace.model


def _write_report(
    workspace: Workspace, selected: Evaluation, history: list[Evaluation]
) -> None:
    report = {
        "model": str(workspace.model),
        "selected": asdict(selected),
        "history": [asdict(evaluation) for evaluation in history],
    }
    report_path = workspace.runs / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _negative_weight(step: int, settings: TrainingSettings) -> float:
    ramp = min(1.0, step / (0.5 * settings.steps))
    return 1.0 + (settings.max_negative_weight - 1.0) * ramp


@torch.no_grad()
def _mine_hard_negatives(
    model: WakeWordClassifier,
    acav: Features,
    mined: Features,
    *,
    rng: np.random.Generator,
) -> Features:
    model.eval()
    size = min(_MINE_SAMPLE, len(acav))
    indexes = np.sort(rng.choice(len(acav), size=size, replace=False))
    sample = acav[indexes]
    hard = sample[predict_scores(model, sample) >= _MINE_SCORE]
    pool = np.concatenate([mined, hard.astype(np.float16)])
    if len(pool) > _MAX_MINED:
        pool = pool[rng.choice(len(pool), _MAX_MINED, replace=False)]
    logger.info("Mined %d hard negatives (pool %d)", len(hard), len(pool))
    return pool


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


def _load_feature_sets(directory: Path) -> dict[str, Features]:
    return {path.stem: np.load(path) for path in sorted(directory.glob("*.npy"))}


def _concat(sets: dict[str, Features], *names: str) -> Features:
    parts = [sets[name] for name in names if name in sets and len(sets[name])]
    if not parts:
        return np.empty((0, FEATURE_FRAMES, FEATURE_DIM), np.float16)
    return np.concatenate(parts)


def _format(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"
