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

CI runs the first four once, through Smelt's shared `style.yml` workflow. It runs
the others on Linux with Python 3.12 through 3.15 and on Windows with 3.12 and 3.15:

```bash
uv run ruff check .
uv run ruff format --check .
uv run smelt check --fail-on warning
uv run house-policy sync --check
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
`detector -> stream -> (audio, backend)`. All of them may use `errors`:

| Module | Responsibility |
| --- | --- |
| `detector.py` | `WakeWordDetector`: validated configuration, one-operation-at-a-time admission, and the sync/async surface. Holds no audio state. |
| `stream.py` | `Stream`: one ordered stream, synchronous and unaware of threads. Normalized PCM -> 80 ms blocks -> scores -> threshold and audio-time cooldown. Also defines `Detection`. |
| `backend.py` | `WakeWordScorer`: the pinned openWakeWord boundary. Model files in, scores keyed by public label out. |
| `models.py` | `WakeWord`, `CustomWakeWord` and resolving a selection to unique model files. |
| `audio.py` | `AudioFormat` and the PCM input types, plus `Normalizer`: validated decoding, downmixing and stateful resampling to 16 kHz mono PCM16. |
| `errors.py` | `WakeWordKitError` and its subclasses. Raise these, not builtin exceptions. |
| `training/` | Optional trainer (`train` extra, `wakewordkit-train`). Uses the public API only; nothing in the core imports it. See [docs/TRAINING.md](docs/TRAINING.md). |

A `Stream` owns everything a reset must discard, including the backend. It is
never cleared: `reset()` builds a new one and swaps it in, so a failed model load
leaves the previous stream intact. Add per-stream state to `Stream`, and state
that survives a reset to the detector.

`smelt.yml` turns this into checks: the layers above, named importers for each
third-party integration, no eager import of inference or the `train` extra, plain
module names (no `_module.py`, `__all__` only in `__init__.py`), the test layout
below and word budgets for this file, the README and `docs/`.

`smelt.base.yml` and `ruff.base.toml` are copies of the shared house policy. Never
edit them; put deviations into `smelt.yml` and `pyproject.toml`. After raising the
`smelt-cli`, `house-policy` and workflow versions together, run
`uv run house-policy sync`. Run `uv run smelt explain <rule>` for any finding.

Code carries no comments, and only Protocols and abstract classes have docstrings.
Put a reason into a name or a test name, or into this file.

### Facts behind the code

Core:

- `openwakeword.model.Model.reset()` only clears predictions in openWakeWord 0.4.0.
  Features and VAD history survive it, so a reset loads a new backend.
- openWakeWord keys scores by model file stem, so stems must be unique. Only
  `backend.py` knows the stems; everything else uses public labels.
- openWakeWord keeps at most 120 feature frames. A classifier that wants more than
  the buffer holds is rejected at load time.
- The detector waits for an admitted worker call even when the caller is cancelled
  repeatedly. An executor future cannot be cancelled on its own, and a worker that
  kept running would share the stream with the next call.
- `Stream` checks a given format before it loads models, because loading is slow.
- Scores outside (0, 1], including NaN, never trigger.

Trainer:

- 2 s of audio gives exactly 16 embedding frames of 96 values.
- The ACAV100M feature file is a 17 GB `.npy`: a C-ordered float16 array behind a
  128-byte header. A byte range plus a rewritten header of the same size is a valid
  smaller array, so only the requested windows are downloaded.
- openWakeWord splits a batch into `len(batch) // ncpu` chunks and fails when that
  is zero, so `features.py` never uses more workers than clips.
- Piper sessions use one thread each, so parallel workers do not compete, and each
  worker keeps one voice loaded to bound its memory.
- `plan_jobs` draws voice and text for every clip, also for existing ones, so a
  resumed run keeps the assignment of the missing clips.
- `scoring.py` scores with a threshold of 1e-6 to report nearly every score.
- `listen`, `record` and `phrases` need a microphone or downloaded voices. They have
  no automated tests; check changes by hand.

## Tests and contracts

Tests mirror the package: `tests/test_<module>.py` tests `wakewordkit/<module>.py`,
and `tests/test_wakewordkit.py` the package facade. Behaviour across the whole
pipeline lives in `tests/integration/`, tests of the scripts in `tests/examples/`
and `tests/tools/`. Tests use public names only; they observe the backend through
the `openwakeword` fixture, which replaces `openwakeword.model.Model` and records
every model it loads.

Unit tests use that fake backend, which requires real 1,280-sample model blocks.
Resampling tests exercise the actual filter, passband and alias rejection.
Concurrency/device tests use controlled worker barriers and mocked hardware.

`uv run pytest -m integration` runs real inference and checks frame partitioning,
backend/VAD reset against fresh instances and model compatibility.
`uv run pytest -m "not integration"` skips those integration tests.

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
