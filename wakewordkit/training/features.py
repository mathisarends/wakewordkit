"""Augment clips into 2 s windows and embed them with openWakeWord's frontend."""

import logging
import os
import random
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import NamedTuple

import numpy as np
import soundfile
from numpy.typing import NDArray
from openwakeword.utils import AudioFeatures
from tqdm import tqdm

from .augment import Audio, Augmenter, load_audio, load_impulse_responses
from .recipe import SAMPLE_RATE, WINDOW_SAMPLES, Recipe, Workspace

logger = logging.getLogger(__name__)

_CHUNK = 256
_BABBLE_TRACKS = 300
# Every third own recording is held out for testing.
_RECORDING_TEST_EVERY = 3
_RECORDED_TEST_ROUNDS = 10


@dataclass(frozen=True, slots=True)
class _Window:
    """One window to render: mode is positive, negative, noise or clean."""

    mode: str
    path: Path | None = None
    offset: int = 0
    length: int | None = None


@dataclass(frozen=True, slots=True)
class _FeatureSet:
    name: str
    windows: tuple[_Window, ...]


class _Split(NamedTuple):
    train: list[Path]
    test: list[Path]


def build_features(
    recipe: Recipe, workspace: Workspace, workers: int, seed: int = 0
) -> None:
    workspace.features.mkdir(parents=True, exist_ok=True)
    feature_sets = [
        feature_set
        for feature_set in _feature_sets(recipe, workspace)
        if feature_set.windows
        and not (workspace.features / f"{feature_set.name}.npy").exists()
    ]
    if not feature_sets:
        logger.info("All feature sets already exist")
        return
    featurizer = AudioFeatures(ncpu=workers)
    with Pool(workers, initializer=_init_worker, initargs=(workspace, seed)) as pool:
        for feature_set in feature_sets:
            chunks = [
                feature_set.windows[start : start + _CHUNK]
                for start in range(0, len(feature_set.windows), _CHUNK)
            ]
            embeddings = []
            with tqdm(total=len(feature_set.windows), desc=feature_set.name) as bar:
                for windows in pool.imap(_render_chunk, chunks):
                    # openWakeWord splits a batch into len // ncpu chunks and
                    # fails when that is zero.
                    ncpu = max(1, min(workers, len(windows)))
                    embedded = featurizer.embed_clips(
                        windows, batch_size=_CHUNK, ncpu=ncpu
                    )
                    embeddings.append(np.asarray(embedded, dtype=np.float16))
                    bar.update(len(windows))
            output = workspace.features / f"{feature_set.name}.npy"
            np.save(output, np.concatenate(embeddings))


def _feature_sets(recipe: Recipe, workspace: Workspace) -> list[_FeatureSet]:
    settings = recipe.features
    feature_sets = []
    for kind in ("positive", "adversarial", "sentences"):
        mode = "positive" if kind == "positive" else "negative"
        train_rounds = (
            settings.positive_rounds if kind == "positive" else settings.negative_rounds
        )
        for split in ("train", "test"):
            paths = sorted((workspace.clips / kind / split).glob("*.wav"))
            rounds = train_rounds if split == "train" else 1
            windows = tuple(
                _Window(mode, path) for _ in range(rounds) for path in paths
            )
            feature_sets.append(_FeatureSet(f"{kind}_{split}", windows))
    noise = (_Window("noise"),) * settings.noise_windows
    feature_sets.append(_FeatureSet("noise_train", noise))
    feature_sets.extend(_recording_sets(workspace, settings.recording_rounds))
    return feature_sets


def _recording_sets(workspace: Workspace, rounds: int) -> list[_FeatureSet]:
    """Own recordings: positives are single takes; negatives may be long."""
    positive = _split(sorted((workspace.recordings / "positive").glob("*.wav")))
    negative = _split(sorted((workspace.recordings / "negative").glob("*.wav")))
    negative_train = _slices(negative.train)
    positive_train_windows = tuple(
        _Window("positive", path) for _ in range(rounds) for path in positive.train
    )
    positive_test_windows = tuple(
        _Window("positive", path)
        for _ in range(_RECORDED_TEST_ROUNDS)
        for path in positive.test
    )
    positive_clean_windows = tuple(_Window("clean", path) for path in positive.test)
    negative_train_windows = tuple(
        window for _ in range(max(1, rounds // 10)) for window in negative_train
    )
    return [
        _FeatureSet("recorded_positive_train", positive_train_windows),
        _FeatureSet("recorded_positive_test", positive_test_windows),
        _FeatureSet("recorded_positive_test_clean", positive_clean_windows),
        _FeatureSet("recorded_negative_train", negative_train_windows),
        _FeatureSet("recorded_negative_test", _slices(negative.test)),
    ]


def _split(paths: list[Path]) -> _Split:
    test = paths[::_RECORDING_TEST_EVERY]
    train = [path for path in paths if path not in test]
    return _Split(train, test)


def _slices(paths: list[Path]) -> tuple[_Window, ...]:
    """Cut long recordings into overlapping 2 s pieces."""
    windows: list[_Window] = []
    hop = WINDOW_SAMPLES // 2
    for path in paths:
        info = soundfile.info(path)
        frames = int(info.frames * SAMPLE_RATE / info.samplerate)
        for offset in range(0, max(1, frames - hop), hop):
            windows.append(_Window("negative", path, offset, WINDOW_SAMPLES))
    return tuple(windows)


_worker_augmenter: Augmenter | None = None
_worker_audio: dict[Path, Audio] = {}


def _init_worker(workspace: Workspace, seed: int) -> None:
    global _worker_augmenter
    rng = random.Random(seed * 1000 + os.getpid())
    backgrounds = [
        load_audio(path) for path in sorted(workspace.background.glob("*.wav"))
    ]
    backgrounds.extend(_babble_tracks(workspace, rng))
    impulse_responses = load_impulse_responses(workspace.impulse_responses)
    _worker_augmenter = Augmenter(impulse_responses, backgrounds, rng)


def _babble_tracks(workspace: Workspace, rng: random.Random) -> list[Audio]:
    """Overlapping everyday sentences, like a TV or people talking nearby."""
    sentence_paths = sorted((workspace.clips / "sentences" / "train").glob("*.wav"))
    if not sentence_paths:
        return []
    tracks = []
    for _ in range(_BABBLE_TRACKS):
        track = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        count = min(len(sentence_paths), rng.randint(1, 4))
        for path in rng.sample(sentence_paths, count):
            voice = load_audio(path)[:WINDOW_SAMPLES]
            start = rng.randint(0, WINDOW_SAMPLES - voice.size)
            track[start : start + voice.size] += voice * rng.uniform(0.3, 1.0)
        tracks.append(track)
    return tracks


def _render_chunk(windows: tuple[_Window, ...]) -> NDArray[np.int16]:
    rendered = np.empty((len(windows), WINDOW_SAMPLES), dtype=np.int16)
    for index, window in enumerate(windows):
        rendered[index] = _render(window)
    return rendered


def _render(window: _Window) -> NDArray[np.int16]:
    augmenter = _worker_augmenter
    if augmenter is None:
        raise RuntimeError("Feature worker was not initialized.")
    if window.mode == "noise" or window.path is None:
        return augmenter.noise_window()
    audio = _worker_audio.get(window.path)
    if audio is None:
        audio = load_audio(window.path)
        if len(_worker_audio) > 2000:
            _worker_audio.clear()
        _worker_audio[window.path] = audio
    if window.length is not None:
        audio = audio[window.offset : window.offset + window.length]
    match window.mode:
        case "positive":
            return augmenter.positive_window(audio)
        case "negative":
            return augmenter.negative_window(audio)
        case "clean":
            return augmenter.clean_window(audio)
    raise ValueError(f"Unknown window mode: {window.mode}")
