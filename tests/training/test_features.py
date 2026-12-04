import numpy as np
import soundfile

from wakewordkit.training import Workspace, load_recipe
from wakewordkit.training.features import build_features

RECIPE = """
name: hey_test
positive: {de: [Hey Test]}
voices: [{name: v, family: de}]
clips: {positive: 4, adversarial: 0, sentences: 0}
features: {positive_rounds: 2, noise_windows: 3}
"""


def _write_clip(path, seconds=0.7):
    path.parent.mkdir(parents=True, exist_ok=True)
    tone = np.sin(np.arange(int(seconds * 16_000)) / 10).astype(np.float32) * 0.3
    soundfile.write(path, tone, 16_000, subtype="PCM_16")


def test_builds_one_embedding_window_per_augmented_clip(recipe_file, tmp_path):
    recipe = load_recipe(recipe_file(RECIPE))
    workspace = Workspace(tmp_path / "work", recipe.name)
    for split, count in (("train", 3), ("test", 1)):
        for index in range(count):
            _write_clip(workspace.clips / "positive" / split / f"{index:06d}.wav")

    build_features(recipe, workspace, workers=1)

    train = np.load(workspace.features / "positive_train.npy")
    test = np.load(workspace.features / "positive_test.npy")
    noise = np.load(workspace.features / "noise_train.npy")
    assert train.shape == (6, 16, 96)
    assert test.shape == (1, 16, 96)
    assert noise.shape == (3, 16, 96)
    assert sorted(path.name for path in workspace.features.iterdir()) == [
        "noise_train.npy",
        "positive_test.npy",
        "positive_train.npy",
    ]
