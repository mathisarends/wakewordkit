# smelt: ignore[TST012] -- drives a real microphone; checked by hand
"""Record your own wake-word takes, near-miss speech and room background."""

import time
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice
import soundfile
from numpy.typing import NDArray

from .recipe import SAMPLE_RATE, Workspace


def record_positive(workspace: Workspace, takes: int, device: str | None) -> None:
    target = workspace.recordings / "positive"
    target.mkdir(parents=True, exist_ok=True)
    print(f"Recording {takes} takes of the wake word into {target}")
    print("Say the wake word once after each 'Now!'. Vary distance, volume, speed.")
    input("Press Enter to start...")
    for take in range(1, takes + 1):
        tip = _TIPS[(take - 1) % len(_TIPS)]
        print(f"\n[{take}/{takes}] ({tip})  get ready...", end="", flush=True)
        time.sleep(_COUNTDOWN_SECONDS)
        print("  Now!", flush=True)
        audio = _record(_TAKE_SECONDS, device)
        if float(np.max(np.abs(audio))) < 0.01:
            print("  (very quiet, is the right microphone selected?)")
        _save(target, _trim(audio))
    print("\nDone.")


def record_long(
    workspace: Workspace, kind: str, minutes: float, device: str | None
) -> None:
    """Negative speech ('negative') or room background ('background')."""
    if kind == "background":
        target = workspace.background
        prompt = "Leave the room as it usually sounds (TV, music, kitchen, talking)."
    else:
        target = workspace.recordings / "negative"
        prompt = (
            "Talk normally without the wake word: read something aloud, use "
            "similar names on their own or after 'hey', make a phone call."
        )
    target.mkdir(parents=True, exist_ok=True)
    print(f"Recording {minutes:g} minutes into {target}\n{prompt}")
    input("Press Enter to start...")
    _save(target, _record(minutes * 60, device, show_progress=True))
    print("Done.")


_TAKE_SECONDS = 2.5
_COUNTDOWN_SECONDS = 0.8
_PROGRESS_INTERVAL_SECONDS = 1.0
_TIPS = (
    "normal, close to the microphone",
    "quietly",
    "loudly, from across the room",
    "fast",
    "slowly",
    "as a question",
    "a bit bored or mumbled",
    "from 2-3 meters away",
    "while facing away from the microphone",
    "cheerfully",
)


def _record(
    seconds: float, device: str | None, show_progress: bool = False
) -> NDArray[np.float32]:
    frames = int(seconds * SAMPLE_RATE)
    device_id = int(device) if device and device.isdigit() else device
    audio = sounddevice.rec(
        frames, samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=device_id
    )
    if show_progress:
        start = time.monotonic()
        while (elapsed := time.monotonic() - start) < seconds:
            print(f"\r  {seconds - elapsed:5.0f}s left ", end="", flush=True)
            time.sleep(_PROGRESS_INTERVAL_SECONDS)
        print()
    sounddevice.wait()
    return np.asarray(audio[:, 0], dtype=np.float32)


def _trim(audio: NDArray[np.float32]) -> NDArray[np.float32]:
    peak = max(float(np.max(np.abs(audio))), 1e-6)
    loud = np.flatnonzero(np.abs(audio) > 0.1 * peak)
    if loud.size == 0:
        return audio
    return audio[max(0, int(loud[0]) - 2400) : int(loud[-1]) + 2400]


def _save(directory: Path, audio: NDArray[np.float32]) -> None:
    name = datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".wav"
    soundfile.write(directory / name, audio, SAMPLE_RATE, subtype="PCM_16")
