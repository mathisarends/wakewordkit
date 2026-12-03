"""Built-in and custom wake word models, and how a selection is resolved."""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from importlib.util import find_spec
from pathlib import Path

__all__ = ["CustomWakeWord", "WakeWord", "WakeWordSpec"]


class WakeWord(Enum):
    ALEXA = "alexa_v0.1"
    HEY_JARVIS = "hey_jarvis_v0.1"
    HEY_MYCROFT = "hey_mycroft_v0.1"
    HEY_MARVIN = "hey_marvin_v0.1"

    @property
    def label(self) -> str:
        return self.name.lower()

    @property
    def path(self) -> Path:
        # Locate package resources without importing the inference stack.
        spec = find_spec("openwakeword")
        if spec is None or spec.origin is None:
            raise ImportError("Install wakewordkit with its openwakeword dependency.")
        return Path(spec.origin).parent / "resources" / "models" / f"{self.value}.onnx"


@dataclass(frozen=True, slots=True)
class CustomWakeWord:
    """A binary openWakeWord-compatible ONNX classifier, not a general ONNX model."""

    name: str
    model: str | Path

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Custom model name must be a non-empty string.")
        if self.name != self.name.strip():
            raise ValueError("Custom model name must not have surrounding whitespace.")
        if not isinstance(self.model, str | Path) or not str(self.model).strip():
            raise ValueError("Custom model must be a non-empty ONNX path.")
        if self.path.suffix.lower() != ".onnx":
            raise ValueError(
                "Custom model must be an openWakeWord-compatible .onnx file."
            )

    @property
    def label(self) -> str:
        return self.name

    @property
    def path(self) -> Path:
        return Path(self.model)


type WakeWordSpec = WakeWord | CustomWakeWord | str


def select_models(wake_words: Iterable[WakeWordSpec]) -> dict[Path, str]:
    """Map each selected model file to its public label; nothing selects all built-ins.

    The backend identifies models by file stem and detections by label, so paths,
    stems and labels must each be unique (compared case-insensitively).
    """
    models: dict[Path, str] = {}
    taken: set[tuple[str, str]] = set()
    for spec in [_resolve(item) for item in wake_words] or list(WakeWord):
        path = spec.path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Wake word model not found: {path}")
        identity = {
            ("path", str(path).casefold()),
            ("stem", path.stem.casefold()),
            ("label", spec.label.casefold()),
        }
        if taken & identity:
            raise ValueError(
                "Model paths, file stems and public labels must be unique."
            )
        taken |= identity
        models[path] = spec.label
    return models


def _resolve(spec: WakeWordSpec) -> WakeWord | CustomWakeWord:
    if isinstance(spec, WakeWord | CustomWakeWord):
        return spec
    if not isinstance(spec, str):
        raise TypeError(
            "Pass wake words as positional arguments; use *words for a non-empty list."
        )
    for builtin in WakeWord:
        if spec in (builtin.label, builtin.value):
            return builtin
    raise ValueError(f"Unknown built-in wake word: {spec!r}")
