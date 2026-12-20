from pathlib import Path

import httpx
from tqdm import tqdm

from wakewordkit import ConfigurationError

from .npy import NPY_HEADER_BYTES, npy_header
from .recipe import FEATURE_DIM, FEATURE_FRAMES, Recipe, Workspace

_PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
_FEATURES_BASE = (
    "https://huggingface.co/datasets/davidscripka/openwakeword_features/resolve/main"
)
_ACAV_FILE = "openwakeword_features_ACAV100M_2000_hrs_16bit.npy"
_ACAV_TOTAL_ROWS = 5_625_000
_RIR_REPO = "davidscripka/MIT_environmental_impulse_responses"


def download_all(recipe: Recipe, workspace: Workspace) -> None:
    with httpx.Client(follow_redirects=True, timeout=120) as http:
        _download_voices(http, recipe, workspace.voices)
        _download_impulse_responses(http, workspace.impulse_responses)
        _download_file(
            http,
            f"{_FEATURES_BASE}/validation_set_features.npy",
            workspace.validation_features,
        )
        _download_acav_prefix(http, workspace.acav_features, recipe.features.acav_rows)


def _download_voices(http: httpx.Client, recipe: Recipe, target: Path) -> None:
    catalog_response = http.get(f"{_PIPER_BASE}/voices.json")
    catalog_response.raise_for_status()
    catalog = catalog_response.json()
    for voice in recipe.voices:
        if voice.name not in catalog:
            raise ConfigurationError(f"Unknown Piper voice: {voice.name}")
        for file_path in catalog[voice.name]["files"]:
            if file_path.endswith((".onnx", ".onnx.json")):
                destination = target / Path(file_path).name
                _download_file(http, f"{_PIPER_BASE}/{file_path}", destination)


def _download_impulse_responses(http: httpx.Client, target: Path) -> None:
    listing_response = http.get(
        f"https://huggingface.co/api/datasets/{_RIR_REPO}/tree/main/16khz"
    )
    listing_response.raise_for_status()
    for entry in listing_response.json():
        base = f"https://huggingface.co/datasets/{_RIR_REPO}/resolve/main"
        destination = target / Path(entry["path"]).name
        _download_file(http, f"{base}/{entry['path']}", destination, quiet=True)


def _download_acav_prefix(http: httpx.Client, target: Path, rows: int) -> None:
    rows = min(rows, _ACAV_TOTAL_ROWS)
    row_bytes = FEATURE_FRAMES * FEATURE_DIM * 2
    total = NPY_HEADER_BYTES + rows * row_bytes
    if target.exists() and target.stat().st_size == total:
        return
    partial = target.with_suffix(".part")
    partial.parent.mkdir(parents=True, exist_ok=True)
    if partial.exists() and partial.stat().st_size > total:
        partial.unlink()
    offset = partial.stat().st_size if partial.exists() else 0
    url = f"{_FEATURES_BASE}/{_ACAV_FILE}"
    headers = {"Range": f"bytes={offset}-{total - 1}"}
    with (
        http.stream("GET", url, headers=headers) as response,
        partial.open("ab") as output,
        tqdm(
            total=total, initial=offset, unit="B", unit_scale=True, desc="ACAV100M"
        ) as bar,
    ):
        response.raise_for_status()
        for chunk in response.iter_bytes(1 << 20):
            output.write(chunk)
            bar.update(len(chunk))
    with partial.open("r+b") as output:
        output.write(npy_header((rows, FEATURE_FRAMES, FEATURE_DIM), "<f2"))
    partial.replace(target)


def _download_file(
    http: httpx.Client, url: str, destination: Path, *, quiet: bool = False
) -> None:
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    with http.stream("GET", url) as response, partial.open("wb") as output:
        response.raise_for_status()
        size = int(response.headers.get("content-length", 0)) or None
        with tqdm(
            total=size,
            unit="B",
            unit_scale=True,
            desc=destination.name,
            disable=quiet,
        ) as bar:
            for chunk in response.iter_bytes(1 << 20):
                output.write(chunk)
                bar.update(len(chunk))
    partial.replace(destination)
