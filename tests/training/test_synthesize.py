import pytest

from wakewordkit.training import Workspace, load_recipe
from wakewordkit.training.synthesize import plan_jobs

RECIPE = """
name: hey_test
positive: {de: [Hey Test]}
adversarial: {de: [Hey Text]}
sentences: {de: [Ein Satz.], nl: [Een zin.]}
voices:
  - {name: clean, family: de}
  - {name: babbler, family: de, kinds: [sentences]}
  - {name: dutch, family: nl, kinds: [sentences]}
clips: {positive: 40, adversarial: 40, sentences: 40}
"""
SPEAKERS = {"clean": 1, "babbler": 10, "dutch": 1}


@pytest.fixture
def recipe(recipe_file):
    return load_recipe(recipe_file(RECIPE))


def _kind(job):
    return job.destination.parent.parent.name


def test_voices_only_speak_their_clip_kinds(recipe, tmp_path):
    jobs = plan_jobs(recipe, Workspace(tmp_path, recipe.name), SPEAKERS)

    wake_word_voices = {job.voice for job in jobs if _kind(job) != "sentences"}
    assert wake_word_voices == {"clean"}
    assert {job.voice for job in jobs} == {"clean", "babbler", "dutch"}


def test_only_positive_clips_have_a_length_limit(recipe, tmp_path):
    jobs = plan_jobs(recipe, Workspace(tmp_path, recipe.name), SPEAKERS)

    limited = {_kind(job) for job in jobs if job.max_seconds is not None}
    unlimited = {_kind(job) for job in jobs if job.max_seconds is None}
    assert limited == {"positive"}
    assert unlimited == {"adversarial", "sentences"}


def test_existing_clips_keep_the_plan_of_the_others_stable(recipe, tmp_path):
    workspace = Workspace(tmp_path, recipe.name)
    full = plan_jobs(recipe, workspace, SPEAKERS)
    done = full[5].destination
    done.parent.mkdir(parents=True)
    done.touch()

    resumed = plan_jobs(recipe, workspace, SPEAKERS)

    assert resumed == [job for job in full if job.destination != done]
