# Contributing

WakewordKit uses [uv](https://docs.astral.sh/uv/) and supports CPython 3.12
through 3.15.

## Setup

```bash
uv sync --locked --dev
uv sync --locked --dev --extra examples  # optional hardware/provider examples
uv sync --locked --dev --extra train     # optional trainer (CPU torch, Piper)
```

## Checks

CI runs these on Linux with Python 3.12 through 3.15 and on Windows with 3.12 and 3.15:

```bash
uv run ruff check .
uv run ruff format --check .
uv run smelt check --fail-on warning
uv run mypy
uv run pytest
uv run python tools/wheel_smoke.py
```

For Python 3.15, start with a clean checkout and a [Micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html)
environment that supplies ONNX Runtime. Use Bash for these commands.

```bash
micromamba create -y -n wakewordkit315 -c conda-forge --override-channels python=3.15 "onnxruntime=1.31.1=*_cpu"
python_exe=$(micromamba run -n wakewordkit315 python -c "import sys; sys.stdout.write(sys.executable)")
micromamba run -n wakewordkit315 uv venv --system-site-packages --python "$python_exe"
micromamba run -n wakewordkit315 uv sync --locked --dev --no-install-package onnxruntime
micromamba run -n wakewordkit315 uv run --no-sync pytest
micromamba run -n wakewordkit315 python tools/wheel_smoke.py --use-current-env
```

Add `--extra train` or `--extra examples` to the sync command for the optional
dependencies. Run other checks with `micromamba run -n wakewordkit315 uv run
--no-sync` to use the Conda environment's native libraries on Windows.
If you install the pre-commit hooks, run `UV_NO_SYNC=1 micromamba run -n
wakewordkit315 git commit` so the Smelt hook uses the existing environment.

The trainer (`wakewordkit.training`) needs the `train` extra, so CI checks it in a
separate job on Python 3.14 and also in the Linux Python 3.15 job:

```bash
uv run mypy --config-file mypy-training.ini
uv run pytest tests/training
```

Without the extra, `tests/training` is skipped and the core `mypy` run
excludes the trainer.

Use `uv run ruff format .` to apply formatting. Ruff is pinned to the same version
in the dev group and pre-commit hooks. Optionally run `uvx pre-commit install`.
The package version has one source: `wakewordkit.__version__`, read by Hatch.

## Architecture

The public API is what `wakewordkit/__init__.py` exports; import from the package,
not from its modules. Modules depend on each other in one direction only,
`detector -> stream -> (audio, backend)`:

| Module | Responsibility |
| --- | --- |
| `detector.py` | `WakeWordDetector`: validated configuration, one-operation-at-a-time admission, and the sync/async surface. Holds no audio state. |
| `stream.py` | `Stream`: one ordered stream, synchronous and unaware of threads. Normalized PCM -> 80 ms blocks -> scores -> threshold and audio-time cooldown. Also defines `Detection`. |
| `backend.py` | `Backend`: the pinned openWakeWord boundary. Model files in, scores keyed by public label out. |
| `models.py` | `WakeWord`, `CustomWakeWord` and resolving a selection to unique model files. |
| `audio.py` | `AudioFormat` and the PCM input types, plus `Normalizer`: validated decoding, downmixing and stateful resampling to 16 kHz mono PCM16. |
| `training/` | Optional trainer (`train` extra, `wakewordkit-train`). Uses the public API only; nothing in the core imports it. See [docs/TRAINING.md](docs/TRAINING.md). |

A `Stream` owns everything a reset must discard, including the backend. It is
never cleared: `reset()` builds a new one and swaps it in, so a failed model load
leaves the previous stream intact. Add per-stream state to `Stream`, and state
that survives a reset to the detector.

`smelt.yml` turns this into checks: the layers above, plain module names (no
`_module.py`, `__all__` only in `__init__.py`) and the test layout below. Run
`uv run smelt explain <rule>` for any finding.

## Tests and contracts

Tests mirror the package: `tests/test_<module>.py` tests `wakewordkit/<module>.py`,
and `tests/test_wakewordkit.py` the package facade. Behaviour across the whole
pipeline lives in `tests/integration/`, tests of the scripts in `tests/examples/`
and `tests/tools/`. Tests use public names only; they observe the backend through
the `openwakeword` fixture, which replaces `openwakeword.model.Model` and records
every model it loads.

Unit tests use that fake backend, which requires real 1,280-sample model blocks.
`uv run pytest -m integration` runs real inference and checks frame partitioning,
backend/VAD reset against fresh instances and model compatibility.
`uv run pytest -m "not integration"` skips those integration tests.
Resampling tests exercise the actual filter, passband and alias rejection.
Concurrency/device tests use controlled worker barriers and mocked hardware.

`tools/wheel_smoke.py` builds and installs a wheel and runs inference outside
the source tree. It creates a temporary environment by default.
`--use-current-env` installs the wheel in the disposable Python 3.15 Conda
environment that supplies ONNX Runtime. The check needs uv and package-index
access on first use.

Strict mypy covers the package and a public API consumer. Update the consumer
when changing public types. Preserve the single ordered stream contract and
add a focused regression test for behavior changes.

See [docs/EVALUATION.md](docs/EVALUATION.md) before making recognition-quality or
hardware-performance claims. Real positive and negative recordings are required;
passing synthetic/silence engineering tests alone cannot establish those claims.

See [docs/RELEASING.md](docs/RELEASING.md) for isolated release preparation and publication.
