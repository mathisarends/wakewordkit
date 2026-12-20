import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, NotRequired, TypedDict

from wakewordkit import ConfigurationError

SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 2 * SAMPLE_RATE
FEATURE_FRAMES = 16
FEATURE_DIM = 96


class ClipKind(StrEnum):
    POSITIVE = "positive"
    ADVERSARIAL = "adversarial"
    SENTENCES = "sentences"


@dataclass(frozen=True, slots=True)
class VoiceSpec:
    name: str
    family: str
    weight: float
    kinds: tuple[ClipKind, ...] = tuple(ClipKind)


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
    name: str
    positive: Mapping[str, tuple[str, ...]]
    adversarial: Mapping[str, tuple[str, ...]]
    sentences: Mapping[str, tuple[str, ...]]
    voices: tuple[VoiceSpec, ...]
    clips: ClipCounts
    features: FeatureSettings = field(default_factory=FeatureSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)

    def phrases(self, kind: ClipKind) -> Mapping[str, tuple[str, ...]]:
        match kind:
            case ClipKind.POSITIVE:
                return self.positive
            case ClipKind.ADVERSARIAL:
                return self.adversarial
            case ClipKind.SENTENCES:
                return self.sentences

    def clip_count(self, kind: ClipKind) -> int:
        match kind:
            case ClipKind.POSITIVE:
                return self.clips.positive
            case ClipKind.ADVERSARIAL:
                return self.clips.adversarial
            case ClipKind.SENTENCES:
                return self.clips.sentences


class Workspace:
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


class _ClipFields(TypedDict):
    positive: int
    adversarial: int
    sentences: int
    test_fraction: NotRequired[float]
    max_positive_seconds: NotRequired[float]


class _FeatureFields(TypedDict, total=False):
    positive_rounds: int
    negative_rounds: int
    recording_rounds: int
    noise_windows: int
    acav_rows: int


class _TrainingFields(TypedDict, total=False):
    steps: int
    batch_size: int
    learning_rate: float
    layer_dim: int
    max_negative_weight: float
    target_false_positives_per_hour: float


def default_workdir() -> Path:
    configured = os.environ.get("WAKEWORDKIT_TRAINING_DIR")
    if configured:
        return Path(configured)
    return Path.home() / ".cache" / "wakewordkit" / "training"


def load_recipe(path: str | Path) -> Recipe:
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigurationError(f"Recipe {path} must be a mapping.")
    return _parse_recipe(raw)


def _parse_recipe(raw: dict[str, Any]) -> Recipe:
    name = raw["name"]
    if not isinstance(name, str) or not name.isidentifier():
        raise ConfigurationError(
            "Recipe name must be a valid identifier, e.g. 'hey_cara'."
        )
    voices = tuple(_voice(voice) for voice in raw["voices"])
    clips: _ClipFields = raw["clips"]
    features: _FeatureFields = raw.get("features", {})
    training: _TrainingFields = raw.get("training", {})
    recipe = Recipe(
        name=name,
        positive=_phrases(raw["positive"]),
        adversarial=_phrases(raw.get("adversarial", {})),
        sentences=_phrases(raw.get("sentences", {})),
        voices=voices,
        clips=ClipCounts(**clips),
        features=FeatureSettings(**features),
        training=TrainingSettings(**training),
    )
    for kind in ClipKind:
        if recipe.clip_count(kind) and not _speakers(recipe, kind):
            raise ConfigurationError(
                f"No voice speaks any {kind} phrase of the recipe."
            )
    return recipe


def _speakers(recipe: Recipe, kind: ClipKind) -> list[VoiceSpec]:
    phrases = recipe.phrases(kind)
    return [v for v in recipe.voices if kind in v.kinds and phrases.get(v.family)]


def _phrases(raw: dict[str, list[str]]) -> Mapping[str, tuple[str, ...]]:
    phrases = {family: tuple(texts) for family, texts in raw.items()}
    return MappingProxyType(phrases)


def _voice(raw: dict[str, Any]) -> VoiceSpec:
    kinds = raw.get("kinds", tuple(ClipKind))
    unknown = set(kinds) - set(ClipKind)
    if unknown:
        raise ConfigurationError(
            f"Unknown clip kinds for voice {raw['name']}: {unknown}"
        )
    return VoiceSpec(
        name=raw["name"],
        family=raw["family"],
        weight=float(raw.get("weight", 1.0)),
        kinds=tuple(ClipKind(kind) for kind in kinds),
    )
