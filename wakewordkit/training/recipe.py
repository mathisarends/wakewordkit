"""Training recipes and the on-disk layout shared by all pipeline steps."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 2 * SAMPLE_RATE  # 2 s of audio -> exactly 16 embedding frames
FEATURE_FRAMES = 16
FEATURE_DIM = 96
CLIP_KINDS = ("positive", "adversarial", "sentences")


@dataclass(frozen=True, slots=True)
class VoiceSpec:
    """A Piper voice, the phrase family it speaks and its share of clips."""

    name: str
    family: str
    weight: float
    kinds: tuple[str, ...] = CLIP_KINDS


@dataclass(frozen=True, slots=True)
class ClipCounts:
    positive: int
    adversarial: int
    sentences: int
    test_fraction: float = 0.1
    max_positive_seconds: float = 1.6


@dataclass(frozen=True, slots=True)
class FeatureSettings:
    positive_rounds: int = 2
    negative_rounds: int = 1
    recording_rounds: int = 60
    noise_windows: int = 4000
    acav_rows: int = 1_000_000


@dataclass(frozen=True, slots=True)
class TrainingSettings:
    steps: int = 20_000
    batch_size: int = 1024
    learning_rate: float = 0.001
    layer_dim: int = 128
    max_negative_weight: float = 50.0
    target_false_positives_per_hour: float = 0.3


@dataclass(frozen=True, slots=True)
class Recipe:
    """Everything that defines one wake-word model, loaded from a YAML file."""

    name: str
    positive: Mapping[str, tuple[str, ...]]
    adversarial: Mapping[str, tuple[str, ...]]
    sentences: Mapping[str, tuple[str, ...]]
    voices: tuple[VoiceSpec, ...]
    clips: ClipCounts
    features: FeatureSettings = field(default_factory=FeatureSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)

    def phrases(self, kind: str) -> Mapping[str, tuple[str, ...]]:
        match kind:
            case "positive":
                return self.positive
            case "adversarial":
                return self.adversarial
            case "sentences":
                return self.sentences
        raise ValueError(f"Unknown clip kind: {kind!r}")

    def clip_count(self, kind: str) -> int:
        match kind:
            case "positive":
                return self.clips.positive
            case "adversarial":
                return self.clips.adversarial
            case "sentences":
                return self.clips.sentences
        raise ValueError(f"Unknown clip kind: {kind!r}")


class Workspace:
    """Directory layout: shared downloads plus one folder per recipe name."""

    def __init__(self, root: Path, name: str) -> None:
        self.root = root
        self.name = name

    @property
    def downloads(self) -> Path:
        return self.root / "downloads"

    @property
    def voices(self) -> Path:
        return self.downloads / "piper_voices"

    @property
    def impulse_responses(self) -> Path:
        return self.downloads / "impulse_responses"

    @property
    def acav_features(self) -> Path:
        return self.downloads / "acav100m_features.npy"

    @property
    def validation_features(self) -> Path:
        return self.downloads / "validation_set_features.npy"

    @property
    def background(self) -> Path:
        """Ambient recordings (wav, any rate), shared by all recipes."""
        return self.root / "background"

    @property
    def recordings(self) -> Path:
        return self.root / self.name / "recordings"

    @property
    def clips(self) -> Path:
        return self.root / self.name / "clips"

    @property
    def features(self) -> Path:
        return self.root / self.name / "features"

    @property
    def runs(self) -> Path:
        return self.root / self.name / "runs"

    @property
    def model(self) -> Path:
        return self.runs / f"{self.name}.onnx"


def default_workdir() -> Path:
    configured = os.environ.get("WAKEWORDKIT_TRAINING_DIR")
    if configured:
        return Path(configured)
    return Path.home() / ".cache" / "wakewordkit" / "training"


def load_recipe(path: str | Path) -> Recipe:
    """Read a training recipe; see examples/training/hey_cara.yaml."""
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Recipe {path} must be a mapping.")
    return _parse_recipe(raw)


def _parse_recipe(raw: dict[str, Any]) -> Recipe:
    name = raw["name"]
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError("Recipe name must be a valid identifier, e.g. 'hey_cara'.")
    voices = tuple(_voice(voice) for voice in raw["voices"])
    recipe = Recipe(
        name=name,
        positive=_phrases(raw["positive"]),
        adversarial=_phrases(raw.get("adversarial", {})),
        sentences=_phrases(raw.get("sentences", {})),
        voices=voices,
        clips=ClipCounts(**raw["clips"]),
        features=FeatureSettings(**raw.get("features", {})),
        training=TrainingSettings(**raw.get("training", {})),
    )
    for kind in CLIP_KINDS:
        if recipe.clip_count(kind) and not _speakers(recipe, kind):
            raise ValueError(f"No voice speaks any {kind} phrase of the recipe.")
    return recipe


def _speakers(recipe: Recipe, kind: str) -> list[VoiceSpec]:
    phrases = recipe.phrases(kind)
    return [v for v in recipe.voices if kind in v.kinds and phrases.get(v.family)]


def _phrases(raw: dict[str, list[str]]) -> Mapping[str, tuple[str, ...]]:
    phrases = {family: tuple(texts) for family, texts in raw.items()}
    return MappingProxyType(phrases)


def _voice(raw: dict[str, Any]) -> VoiceSpec:
    kinds = tuple(raw.get("kinds", CLIP_KINDS))
    unknown = set(kinds) - set(CLIP_KINDS)
    if unknown:
        raise ValueError(f"Unknown clip kinds for voice {raw['name']}: {unknown}")
    return VoiceSpec(
        name=raw["name"],
        family=raw["family"],
        weight=float(raw.get("weight", 1.0)),
        kinds=kinds,
    )
