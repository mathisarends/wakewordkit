"""Command line: wakewordkit-train <command> <recipe.yaml> [options]."""

import argparse
import logging
import os
import shutil
from pathlib import Path

from .recipe import Recipe, Workspace, default_workdir, load_recipe

_PIPELINE = ("download", "synthesize", "features", "train")


def main(
    argv: list[str] | None = None,
) -> None:  # smelt: ignore[VIS001] -- console-script entry point wakewordkit-train
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if args.command == "devices":
        from .listen import list_devices

        list_devices()
        return

    recipe = load_recipe(args.recipe)
    workspace = Workspace(args.workdir or default_workdir(), recipe.name)
    model = args.model or workspace.model
    match args.command:
        case "run":
            for step in _PIPELINE:
                _run_step(step, recipe, workspace, args.workers)
            _copy_model(workspace, args.output)
        case "download" | "synthesize" | "features":
            _run_step(args.command, recipe, workspace, args.workers)
        case "train":
            _run_step("train", recipe, workspace, args.workers)
            _copy_model(workspace, args.output)
        case "record":
            from . import record as recording

            if args.kind == "positive":
                recording.record_positive(workspace, args.takes, args.device)
            else:
                recording.record_long(workspace, args.kind, args.minutes, args.device)
        case "listen":
            from .listen import listen

            listen(model, args.threshold, args.device)
        case "score":
            from .listen import score_files

            score_files(model, args.paths, args.threshold)
        case "phrases":
            from .phrases import check_phrases

            check_phrases(
                recipe, workspace, model, threshold=args.threshold, takes=args.takes
            )


def _run_step(step: str, recipe: Recipe, workspace: Workspace, workers: int) -> None:
    match step:
        case "download":
            from .download import download_all

            download_all(recipe, workspace)
        case "synthesize":
            from .synthesize import synthesize_all

            synthesize_all(recipe, workspace, workers)
        case "features":
            from .features import build_features

            build_features(recipe, workspace, workers)
        case "train":
            from .train import train

            train(recipe, workspace)


def _copy_model(workspace: Workspace, output: Path | None) -> None:
    if output is None:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(workspace.model, output)
    logging.getLogger(__name__).info("Copied model to %s", output)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wakewordkit-train",
        description="Train a custom wake word from synthetic speech.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    workers = max(1, (os.cpu_count() or 2) - 2)

    def command(name: str, help_text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("recipe", type=Path, help="Recipe YAML file")
        sub.set_defaults(model=None)
        sub.add_argument(
            "--workdir",
            type=Path,
            help="Data directory (default: $WAKEWORDKIT_TRAINING_DIR or "
            "~/.cache/wakewordkit/training)",
        )
        return sub

    for name, help_text in (
        ("run", "Download, synthesize, build features and train"),
        ("download", "Fetch voices, impulse responses and negative features"),
        ("synthesize", "Generate TTS clips"),
        ("features", "Augment clips and compute embeddings"),
        ("train", "Train the classifier and export ONNX"),
    ):
        sub = command(name, help_text)
        sub.add_argument("--workers", type=int, default=workers)
        if name in ("run", "train"):
            sub.add_argument("--output", type=Path, help="Also copy the model here")

    record = command("record", "Record your own audio")
    record.add_argument("kind", choices=("positive", "negative", "background"))
    record.add_argument("--takes", type=int, default=50, help="Wake-word takes")
    record.add_argument("--minutes", type=float, default=5, help="Length")
    record.add_argument("--device", help="Input device index or name")

    commands.add_parser("devices", help="List audio devices")

    listen = command("listen", "Live microphone test")
    listen.add_argument("--model", type=Path)
    listen.add_argument("--threshold", type=float, default=0.5)
    listen.add_argument("--device")

    score = command("score", "Peak score per wav file or folder")
    score.add_argument("paths", type=Path, nargs="+")
    score.add_argument("--model", type=Path)
    score.add_argument("--threshold", type=float, default=0.5)

    phrases = command("phrases", "Fire rate per wake-word and near-miss phrase")
    phrases.add_argument("--model", type=Path)
    phrases.add_argument("--threshold", type=float, default=0.5)
    phrases.add_argument("--takes", type=int, default=8)
    return parser


if __name__ == "__main__":
    main()
