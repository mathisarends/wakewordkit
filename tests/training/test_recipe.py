from pathlib import Path

import pytest

pytest.importorskip("yaml")

from wakewordkit.training import load_recipe  # noqa: E402
from wakewordkit.training._recipe import parse_recipe  # noqa: E402

EXAMPLE = Path(__file__).parents[2] / "examples" / "training" / "hey_cara.yaml"


def _raw(**overrides):
    raw = {
        "name": "hey_test",
        "positive": {"de": ["Hey Test"]},
        "adversarial": {"de": ["Hey Text"]},
        "sentences": {"de": ["Ein ganz normaler Satz."]},
        "voices": [{"name": "de_DE-thorsten-medium", "family": "de"}],
        "clips": {"positive": 10, "adversarial": 10, "sentences": 10},
    }
    raw.update(overrides)
    return raw


def test_example_recipe_loads():
    recipe = load_recipe(EXAMPLE)

    assert recipe.name == "hey_cara"
    babbling = [voice for voice in recipe.voices if "mls" in voice.name]
    assert babbling and all(voice.kinds == ("sentences",) for voice in babbling)


def test_voice_kinds_default_to_every_clip_kind():
    recipe = parse_recipe(_raw())

    assert recipe.voices[0].kinds == ("positive", "adversarial", "sentences")


def test_rejects_recipe_without_a_wake_word_speaker():
    voices = [
        {"name": "de_DE-mls-medium", "family": "de", "kinds": ["sentences"]},
    ]

    with pytest.raises(ValueError, match="positive"):
        parse_recipe(_raw(voices=voices))


def test_rejects_unknown_clip_kind():
    voices = [{"name": "v", "family": "de", "kinds": ["positives"]}]

    with pytest.raises(ValueError, match="Unknown clip kinds"):
        parse_recipe(_raw(voices=voices))


def test_name_must_work_as_file_name_and_label():
    with pytest.raises(ValueError, match="identifier"):
        parse_recipe(_raw(name="hey cara"))
