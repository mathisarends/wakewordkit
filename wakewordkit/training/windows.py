from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import NamedTuple

import soundfile

from .recipe import SAMPLE_RATE, WINDOW_SAMPLES, ClipKind, Recipe, Workspace

_TAKES_PER_HELD_OUT_TAKE = 3
_RECORDED_TEST_ROUNDS = 10


class WindowMode(Enum):
    POSITIVE = auto()
    NEGATIVE = auto()
    NOISE = auto()
    UNAUGMENTED = auto()


@dataclass(frozen=True, slots=True)
class Window:
    mode: WindowMode
    path: Path | None = None
    offset: int = 0
    length: int | None = None


@dataclass(frozen=True, slots=True)
class FeatureSet:
    name: str
    windows: tuple[Window, ...]


class _Split(NamedTuple):
    train: list[Path]
    test: list[Path]


def plan_feature_sets(recipe: Recipe, workspace: Workspace) -> list[FeatureSet]:
    settings = recipe.features
    feature_sets = []
    for kind in ClipKind:
        is_positive = kind is ClipKind.POSITIVE
        mode = WindowMode.POSITIVE if is_positive else WindowMode.NEGATIVE
        train_rounds = (
            settings.positive_rounds if is_positive else settings.negative_rounds
        )
        for split in ("train", "test"):
            paths = sorted((workspace.clips / kind / split).glob("*.wav"))
            rounds = train_rounds if split == "train" else 1
            windows = _windows(mode, paths) * rounds
            feature_sets.append(FeatureSet(f"{kind}_{split}", windows))
    noise = (Window(WindowMode.NOISE),) * settings.noise_windows
    feature_sets.append(FeatureSet("noise_train", noise))
    feature_sets.extend(_recording_sets(workspace, settings.recording_rounds))
    return feature_sets


def _recording_sets(workspace: Workspace, rounds: int) -> list[FeatureSet]:
    positive = _split(sorted((workspace.recordings / "positive").glob("*.wav")))
    negative = _split(sorted((workspace.recordings / "negative").glob("*.wav")))
    negative_train = _slices(negative.train)
    positive_train_windows = _windows(WindowMode.POSITIVE, positive.train) * rounds
    positive_test_windows = (
        _windows(WindowMode.POSITIVE, positive.test) * _RECORDED_TEST_ROUNDS
    )
    positive_clean_windows = _windows(WindowMode.UNAUGMENTED, positive.test)
    negative_train_windows = negative_train * max(1, rounds // 10)
    return [
        FeatureSet("recorded_positive_train", positive_train_windows),
        FeatureSet("recorded_positive_test", positive_test_windows),
        FeatureSet("recorded_positive_test_clean", positive_clean_windows),
        FeatureSet("recorded_negative_train", negative_train_windows),
        FeatureSet("recorded_negative_test", _slices(negative.test)),
    ]


def _windows(mode: WindowMode, paths: list[Path]) -> tuple[Window, ...]:
    return tuple(Window(mode, path) for path in paths)


def _split(paths: list[Path]) -> _Split:
    test = paths[::_TAKES_PER_HELD_OUT_TAKE]
    train = [path for path in paths if path not in test]
    return _Split(train, test)


def _slices(paths: list[Path]) -> tuple[Window, ...]:
    windows: list[Window] = []
    hop = WINDOW_SAMPLES // 2
    for path in paths:
        info = soundfile.info(path)
        frames = int(info.frames * SAMPLE_RATE / info.samplerate)
        windows.extend(
            Window(WindowMode.NEGATIVE, path, offset, WINDOW_SAMPLES)
            for offset in range(0, max(1, frames - hop), hop)
        )
    return tuple(windows)
