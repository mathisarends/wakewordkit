# smelt: ignore[TST012] -- drives a real microphone; checked by hand
"""Try a trained model on the live microphone or on recorded files."""

from pathlib import Path

import sounddevice

from wakewordkit import AudioFormat

from .augment import load_audio
from .scoring import peak_score, scoring_detector


def listen(model_path: Path, threshold: float, device: str | None) -> None:
    """Stream the microphone at its native rate and print scores live."""
    device_id = _device(device)
    info = sounddevice.query_devices(device_id, "input")
    sample_rate = int(info["default_samplerate"])
    detector = scoring_detector(model_path)
    detector.reset(format=AudioFormat(sample_rate, 1, "pcm_s16le"))
    block = int(sample_rate * _BLOCK_SECONDS)
    print(f"Listening with {model_path.name} on {info['name']} ({sample_rate} Hz).")
    print(f"Threshold {threshold}. Ctrl+C to stop.")
    last_detection = -_COOLDOWN_SECONDS
    with sounddevice.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="int16",
        blocksize=block,
        device=device_id,
    ) as stream:
        try:
            while True:
                chunk, _ = stream.read(block)
                for detection in detector.process_all_sync(chunk[:, 0]):
                    seconds = detection.timestamp or 0.0
                    if detection.score >= threshold:
                        if seconds - last_detection > _COOLDOWN_SECONDS:
                            last_detection = seconds
                            print(f"\n*** DETECTED  score={detection.score:.2f} ***\n")
                    elif detection.score >= _SHOW_FROM:
                        print(
                            f"  {detection.score:.2f} {'#' * int(detection.score * 40)}"
                        )
        except KeyboardInterrupt:
            print()


_BLOCK_SECONDS = 0.08
_SHOW_FROM = 0.1
_COOLDOWN_SECONDS = 1.5


def score_files(model_path: Path, paths: list[Path], threshold: float) -> None:
    """Peak score per wav file, for checking recordings or generated clips."""
    detector = scoring_detector(model_path)
    files = [
        file
        for path in paths
        for file in (sorted(path.rglob("*.wav")) if path.is_dir() else [path])
    ]
    hits = 0
    for file in files:
        peak = peak_score(detector, load_audio(file))
        hit = peak >= threshold
        hits += hit
        print(f"{peak:.3f} {'HIT ' if hit else '    '} {file}")
    if files:
        print(f"\n{hits}/{len(files)} files at or above {threshold}")


def list_devices() -> None:
    print(sounddevice.query_devices())


def _device(device: str | None) -> int | str | None:
    if device is None:
        return None
    return int(device) if device.isdigit() else device
