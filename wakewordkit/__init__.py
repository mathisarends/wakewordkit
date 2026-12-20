from .audio import MODEL_AUDIO_FORMAT, AudioFormat, AudioFrame, SampleFormat
from .detector import WakeWordDetector
from .errors import (
    AudioFrameError,
    ConfigurationError,
    ModelError,
    StreamError,
    WakeWordKitError,
)
from .models import CustomWakeWord, WakeWord, WakeWordSpec
from .stream import Detection

__version__ = "0.6.0"

__all__ = [
    "AudioFormat",
    "AudioFrame",
    "AudioFrameError",
    "ConfigurationError",
    "CustomWakeWord",
    "Detection",
    "MODEL_AUDIO_FORMAT",
    "ModelError",
    "SampleFormat",
    "StreamError",
    "WakeWord",
    "WakeWordDetector",
    "WakeWordKitError",
    "WakeWordSpec",
]
