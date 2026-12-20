import random
from dataclasses import dataclass
from pathlib import Path

from .recipe import ClipKind, Recipe, Workspace


@dataclass(frozen=True, slots=True)
class SynthesisJob:
    voice: str
    speaker_id: int | None
    text: str
    length_scale: float
    noise_scale: float
    noise_w_scale: float
    destination: Path
    max_seconds: float | None


def plan_jobs(
    recipe: Recipe, workspace: Workspace, speakers: dict[str, int], *, seed: int = 0
) -> list[SynthesisJob]:
    rng = random.Random(seed)
    jobs: list[SynthesisJob] = []
    for kind in ClipKind:
        phrases = recipe.phrases(kind)
        voices = [
            voice
            for voice in recipe.voices
            if kind in voice.kinds and phrases.get(voice.family)
        ]
        total = recipe.clip_count(kind)
        if not total:
            continue
        weights = [voice.weight for voice in voices]
        test_count = int(total * recipe.clips.test_fraction)
        max_seconds = (
            recipe.clips.max_positive_seconds if kind is ClipKind.POSITIVE else None
        )
        for index in range(total):
            split = "test" if index < test_count else "train"
            destination = workspace.clips / kind / split / f"{index:06d}.wav"
            voice = rng.choices(voices, weights)[0]
            speaker_total = speakers[voice.name]
            job = SynthesisJob(
                voice=voice.name,
                speaker_id=rng.randrange(speaker_total) if speaker_total > 1 else None,
                text=rng.choice(phrases[voice.family]),
                length_scale=rng.uniform(0.75, 1.35),
                noise_scale=rng.uniform(0.4, 0.9),
                noise_w_scale=rng.uniform(0.5, 1.1),
                destination=destination,
                max_seconds=max_seconds,
            )
            if not destination.exists():
                jobs.append(job)
    return jobs
