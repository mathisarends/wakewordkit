import logging
import os
import random
from itertools import batched
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from openwakeword.utils import AudioFeatures
from tqdm import tqdm

from wakewordkit import WakeWordKitError

from .augment import Audio, Augmenter, load_audio, load_impulse_responses
from .recipe import WINDOW_SAMPLES, Recipe, Workspace
from .windows import Window, WindowMode, plan_feature_sets

logger = logging.getLogger(__name__)

_CHUNK = 256
_BABBLE_TRACKS = 300


def build_features(
    recipe: Recipe, workspace: Workspace, *, workers: int, seed: int = 0
) -> None:
    workspace.features.mkdir(parents=True, exist_ok=True)
    feature_sets = [
        feature_set
        for feature_set in plan_feature_sets(recipe, workspace)
        if feature_set.windows
        and not (workspace.features / f"{feature_set.name}.npy").exists()
    ]
    if not feature_sets:
        logger.info("All feature sets already exist")
        return
    featurizer = AudioFeatures(ncpu=workers)
    with Pool(workers, initializer=_init_worker, initargs=(workspace, seed)) as pool:
        for feature_set in feature_sets:
            chunks = batched(feature_set.windows, _CHUNK)
            embeddings = []
            with tqdm(total=len(feature_set.windows), desc=feature_set.name) as bar:
                for windows in pool.imap(_render_chunk, chunks):
                    embedded = featurizer.embed_clips(
                        windows,
                        batch_size=_CHUNK,
                        ncpu=_workers_with_a_clip_each(workers, len(windows)),
                    )
                    embeddings.append(np.asarray(embedded, dtype=np.float16))
                    bar.update(len(windows))
            output = workspace.features / f"{feature_set.name}.npy"
            np.save(output, np.concatenate(embeddings))


def _workers_with_a_clip_each(workers: int, clip_count: int) -> int:
    return max(1, min(workers, clip_count))


_worker_augmenter: Augmenter | None = None
_worker_audio: dict[Path, Audio] = {}


def _init_worker(workspace: Workspace, seed: int) -> None:
    global _worker_augmenter
    rng = random.Random(seed * 1000 + os.getpid())
    backgrounds = [
        load_audio(path) for path in sorted(workspace.background.glob("*.wav"))
    ]
    backgrounds.extend(_overlapping_speech_tracks(workspace, rng))
    impulse_responses = load_impulse_responses(workspace.impulse_responses)
    _worker_augmenter = Augmenter(impulse_responses, backgrounds, rng)


def _overlapping_speech_tracks(workspace: Workspace, rng: random.Random) -> list[Audio]:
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


def _render_chunk(windows: tuple[Window, ...]) -> NDArray[np.int16]:
    rendered = np.empty((len(windows), WINDOW_SAMPLES), dtype=np.int16)
    for index, window in enumerate(windows):
        rendered[index] = _render(window)
    return rendered


def _render(window: Window) -> NDArray[np.int16]:
    augmenter = _worker_augmenter
    if augmenter is None:
        raise WakeWordKitError("Feature worker was not initialized.")
    if window.mode is WindowMode.NOISE or window.path is None:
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
        case WindowMode.POSITIVE:
            return augmenter.positive_window(audio)
        case WindowMode.NEGATIVE:
            return augmenter.negative_window(audio)
        case WindowMode.UNAUGMENTED:
            return augmenter.unaugmented_window(audio)
