import pytest

pytest.importorskip("piper_tts")

from wakewordkit.training import Workspace  # noqa: E402
from wakewordkit.training._recipe import parse_recipe  # noqa: E402
from wakewordkit.training._synthesize import plan_jobs  # noqa: E402


@pytest.fixture
def recipe():
    return parse_recipe(
        {
            "name": "hey_test",
            "positive": {"de": ["Hey Test"]},
            "adversarial": {"de": ["Hey Text"]},
            "sentences": {"de": ["Ein Satz."], "nl": ["Een zin."]},
            "voices": [
                {"name": "clean", "family": "de"},
                {"name": "babbler", "family": "de", "kinds": ["sentences"]},
                {"name": "dutch", "family": "nl", "kinds": ["sentences"]},
            ],
            "clips": {"positive": 40, "adversarial": 40, "sentences": 40},
        }
    )


def test_voices_only_speak_their_clip_kinds(recipe, tmp_path):
    workspace = Workspace(tmp_path, recipe.name)
    speakers = {"clean": 1, "babbler": 10, "dutch": 1}

    jobs = plan_jobs(recipe, workspace, speakers)

    for job in jobs:
        kind = job.destination.parent.parent.name
        if kind != "sentences":
            assert job.voice == "clean"
    assert {job.voice for job in jobs} == {"clean", "babbler", "dutch"}


def test_only_positive_clips_have_a_length_limit(recipe, tmp_path):
    jobs = plan_jobs(
        recipe, Workspace(tmp_path, recipe.name), {"clean": 1, "babbler": 1, "dutch": 1}
    )

    for job in jobs:
        is_positive = job.destination.parent.parent.name == "positive"
        assert (job.max_seconds is not None) == is_positive


def test_existing_clips_keep_the_plan_of_the_others_stable(recipe, tmp_path):
    workspace = Workspace(tmp_path, recipe.name)
    speakers = {"clean": 1, "babbler": 10, "dutch": 1}
    full = plan_jobs(recipe, workspace, speakers)
    done = full[5].destination
    done.parent.mkdir(parents=True)
    done.touch()

    resumed = plan_jobs(recipe, workspace, speakers)

    assert len(resumed) == len(full) - 1
    assert resumed == [job for job in full if job.destination != done]
