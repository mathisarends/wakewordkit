import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from piper_tts import PiperVoice, SynthesisConfig

from .recipe import ClipKind, Recipe, Workspace
from .scoring import peak_score, scoring_detector
from .synthesize import load_single_threaded_voice, speaker_count, synthesize_clip


@dataclass(frozen=True, slots=True)
class _PhraseResult:
    kind: ClipKind
    family: str
    phrase: str
    fires: float


def check_phrases(
    recipe: Recipe,
    workspace: Workspace,
    model_path: Path,
    *,
    threshold: float,
    takes: int,
    seed: int = 0,
) -> None:
    rng = random.Random(seed)
    detector = scoring_detector(model_path)
    voices: dict[str, PiperVoice] = {}
    results: list[_PhraseResult] = []
    kinds = (ClipKind.POSITIVE, ClipKind.ADVERSARIAL)
    for kind in kinds:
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
                        voice = load_single_threaded_voice(
                            workspace.voices / f"{spec.name}.onnx"
                        )
                        voices[spec.name] = voice
                    count = speaker_count(workspace.voices, spec.name)
                    speaker_id = rng.randrange(count) if count > 1 else None
                    config = SynthesisConfig(speaker_id=speaker_id)
                    audio = synthesize_clip(voice, phrase, config)
                    if audio is not None and peak_score(detector, audio) >= threshold:
                        hits += 1
                results.append(_PhraseResult(kind, family, phrase, hits / takes))
    for kind in kinds:
        print(f"\n{kind}: share of {takes} clean takes that fire at {threshold}")
        rows = [row for row in results if row.kind is kind]
        for row in sorted(rows, key=lambda row: -row.fires):
            print(f"  {row.fires:4.0%}  {row.family}  {row.phrase}")
    report = model_path.with_name(f"{model_path.stem}.phrases.json")
    rows_by_phrase = [asdict(result) for result in results]
    report.write_text(
        json.dumps(rows_by_phrase, indent=2, ensure_ascii=False), encoding="utf-8"
    )
