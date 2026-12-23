from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

from .classifier import Features, WakeWordClassifier, predict_scores
from .recipe import FEATURE_FRAMES

_MODEL_STEP_SECONDS = 0.08
_ACTIVATION_COOLDOWN_FRAMES = 19
_THRESHOLD = 0.5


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


class CheckpointRank(NamedTuple):
    within_false_activation_budget: bool
    score: float


def rank_checkpoint(
    evaluation: Evaluation, target_false_positives_per_hour: float
) -> CheckpointRank:
    recall = (
        evaluation.recorded_recall
        if evaluation.recorded_recall is not None
        else evaluation.synthetic_recall
    )
    if evaluation.false_positives_per_hour <= target_false_positives_per_hour:
        return CheckpointRank(
            within_false_activation_budget=True,
            score=recall - evaluation.adversarial_false_accept_rate,
        )
    return CheckpointRank(
        within_false_activation_budget=False, score=-evaluation.false_positives_per_hour
    )


@torch.no_grad()
def evaluate(
    model: WakeWordClassifier,
    sets: dict[str, Features],
    validation: Features,
    *,
    step: int,
) -> Evaluation:
    model.eval()

    def rate(name: str) -> float | None:
        features = sets.get(name)
        if features is None or len(features) == 0:
            return None
        return float(np.mean(predict_scores(model, features) >= _THRESHOLD))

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


def _false_positives_per_hour(model: WakeWordClassifier, stream: Features) -> float:
    windows = np.lib.stride_tricks.sliding_window_view(stream, FEATURE_FRAMES, axis=0)
    scores = predict_scores(model, windows.transpose(0, 2, 1))
    activations = 0
    cooldown_until = -1
    for index in np.flatnonzero(scores >= _THRESHOLD):
        if index > cooldown_until:
            activations += 1
            cooldown_until = int(index) + _ACTIVATION_COOLDOWN_FRAMES
    hours = len(stream) * _MODEL_STEP_SECONDS / 3600
    return activations / hours
