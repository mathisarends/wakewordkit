from pathlib import Path

import pytest

from wakewordkit import ConfigurationError
from wakewordkit.training import load_recipe

EXAMPLE = Path(__file__).parents[2] / "examples" / "training" / "hey_cara.yaml"

RECIPE = """
name: {name}
positive: {{de: [Hey Test]}}
adversarial: {{de: [Hey Text]}}
sentences: {{de: [Ein ganz normaler Satz.]}}
voices: {voices}
clips: {{positive: 10, adversarial: 10, sentences: 10}}
"""
VOICE = "[{name: de_DE-thorsten-medium, family: de}]"


def test_example_recipe_keeps_babbling_voices_on_sentences():
    recipe = load_recipe(EXAMPLE)

    babbling = [voice for voice in recipe.voices if "mls" in voice.name]
    assert recipe.name == "hey_cara"
    assert babbling
    assert all(voice.kinds == ("sentences",) for voice in babbling)


def test_voice_kinds_default_to_every_clip_kind(recipe_file):
    recipe = load_recipe(recipe_file(RECIPE.format(name="hey_test", voices=VOICE)))

    assert recipe.voices[0].kinds == ("positive", "adversarial", "sentences")


def test_phrases_are_read_only(recipe_file):
    recipe = load_recipe(recipe_file(RECIPE.format(name="hey_test", voices=VOICE)))

    with pytest.raises(TypeError):
        recipe.positive["en"] = ("Hey Test",)


def test_rejects_recipe_without_a_wake_word_speaker(recipe_file):
    voices = "[{name: de_DE-mls-medium, family: de, kinds: [sentences]}]"
    path = recipe_file(RECIPE.format(name="hey_test", voices=voices))

    with pytest.raises(ConfigurationError, match="positive"):
        load_recipe(path)


def test_rejects_unknown_clip_kind(recipe_file):
    voices = "[{name: v, family: de, kinds: [positives]}]"
    path = recipe_file(RECIPE.format(name="hey_test", voices=voices))

    with pytest.raises(ConfigurationError, match="Unknown clip kinds"):
        load_recipe(path)


def test_name_must_work_as_file_name_and_label(recipe_file):
    path = recipe_file(RECIPE.format(name="'hey cara'", voices=VOICE))

    with pytest.raises(ConfigurationError, match="identifier"):
        load_recipe(path)
