from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from importlib.util import find_spec
from pathlib import Path

from .errors import ConfigurationError, ModelError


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
        spec = find_spec("openwakeword")
        if spec is None or spec.origin is None:
            raise ModelError("Install wakewordkit with its openwakeword dependency.")
        return Path(spec.origin).parent / "resources" / "models" / f"{self.value}.onnx"


@dataclass(frozen=True, slots=True)
class CustomWakeWord:
    name: str
    model: str | Path

    def __post_init__(self) -> None:
        _require_name(self.name)
        _require_onnx_path(self.model)

    @property
    def label(self) -> str:
        return self.name

    @property
    def path(self) -> Path:
        return Path(self.model)


type WakeWordSpec = WakeWord | CustomWakeWord | str


def select_models(wake_words: Iterable[WakeWordSpec]) -> dict[Path, str]:
    specs = [_resolve(item) for item in wake_words] or list(WakeWord)
    paths = [spec.path.resolve() for spec in specs]
    for path in paths:
        if not path.is_file():
            raise ModelError(f"Wake word model not found: {path}")
    for keys in (
        [str(path).casefold() for path in paths],
        [path.stem.casefold() for path in paths],
        [spec.label.casefold() for spec in specs],
    ):
        if len(set(keys)) != len(keys):
            raise ConfigurationError(
                "Model paths, file stems and public labels must be unique."
            )
    return {path: spec.label for path, spec in zip(paths, specs, strict=True)}


def _require_name(name: object) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ConfigurationError("Custom model name must be a non-empty string.")
    if name != name.strip():
        raise ConfigurationError(
            "Custom model name must not have surrounding whitespace."
        )


def _require_onnx_path(model: object) -> None:
    if not isinstance(model, str | Path) or not str(model).strip():
        raise ConfigurationError("Custom model must be a non-empty ONNX path.")
    if Path(model).suffix.lower() != ".onnx":
        raise ConfigurationError(
            "Custom model must be an openWakeWord-compatible .onnx file."
        )


def _resolve(spec: WakeWordSpec) -> WakeWord | CustomWakeWord:
    if isinstance(spec, WakeWord | CustomWakeWord):
        return spec
    if not isinstance(spec, str):
        raise ConfigurationError(
            "Pass wake words as positional arguments; use *words for a non-empty list."
        )
    for builtin in WakeWord:
        if spec in (builtin.label, builtin.value):
            return builtin
    raise ConfigurationError(f"Unknown built-in wake word: {spec!r}")
