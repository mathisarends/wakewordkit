# smelt: ignore[TST012] -- needs downloaded Piper voices
"""Per-phrase check: how often does each phrase fire when spoken cleanly?"""

import json
import random
from pathlib import Path

from piper_tts import PiperVoice, SynthesisConfig

from .recipe import Recipe, Workspace
from .scoring import peak_score, scoring_detector
from .synthesize import load_voice, speaker_count, synthesize_clip


def check_phrases(
    recipe: Recipe,
    workspace: Workspace,
    model_path: Path,
    *,
    threshold: float,
    takes: int,
    seed: int = 0,
) -> None:
    """Speak every wake-word and near-miss phrase `takes` times and stream it
    through the model. Writes phrases.json next to the model."""
    rng = random.Random(seed)
    detector = scoring_detector(model_path)
    voices: dict[str, PiperVoice] = {}
    results = []
    for kind in ("positive", "adversarial"):
        for family, phrases in recipe.phrases(kind).items():
            speakers = [
                v for v in recipe.voices if v.family == family and kind in v.kinds
            ]
            if not speakers:
                continue
            for phrase in phrases:
                hits = 0
                for take in range(takes):
                    spec = speakers[take % len(speakers)]
                    voice = voices.get(spec.name)
                    if voice is None:
                        voice = load_voice(workspace.voices / f"{spec.name}.onnx")
                        voices[spec.name] = voice
                    count = speaker_count(workspace.voices, spec.name)
                    speaker_id = rng.randrange(count) if count > 1 else None
                    config = SynthesisConfig(speaker_id=speaker_id)
                    audio = synthesize_clip(voice, phrase, config)
                    if audio is not None and peak_score(detector, audio) >= threshold:
                        hits += 1
                results.append(
                    {
                        "kind": kind,
                        "family": family,
                        "phrase": phrase,
                        "fires": hits / takes,
                    }
                )
    for kind in ("positive", "adversarial"):
        print(f"\n{kind}: share of {takes} clean takes that fire at {threshold}")
        rows = [row for row in results if row["kind"] == kind]
        for row in sorted(rows, key=lambda row: -float(row["fires"])):
            print(f"  {row['fires']:4.0%}  {row['family']}  {row['phrase']}")
    report = model_path.with_name(f"{model_path.stem}.phrases.json")
    report.write_text(json.dumps(results, indent=2, ensure_ascii=False), "utf-8")
