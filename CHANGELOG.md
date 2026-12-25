# Changelog

## 0.6.0 (unreleased)

WakewordKit 0.6.0 makes PCM processing and detector state independent of caller
frame boundaries. It adds a public synchronous API and explicit stream lifecycle.
The release includes intentional contract changes from 0.5.0.

### Audio and state correctness

- Accept short input frames, including 20 ms PCM. Accumulate exact 1,280-sample
  model blocks internally and retain incomplete blocks across calls.
- Use a stateful SoXR HQ resampler for anti-aliased downsampling and consistent
  upsampling. Flush delayed samples at stream end.
- Reset the entire backend, including raw audio, features, prediction history,
  VAD, resampler, pending samples, sample clock and cooldown.
- Measure the global cooldown in audio time. Successful detections no longer
  reset the backend or introduce a second suppression period.
- Restore the required openWakeWord 0.4.0 dependency and its bundled ONNX assets;
  add SoXR as a runtime dependency.

### Public API

- Add `process_sync()` and `process_all_sync()` for synchronous callers.
- Add `process_all()` for all detections in a frame. The single-result APIs
  return the first detection and discard additional detections from that call.
- Add `finish()` / `finish_sync()` to flush delayed output and zero-pad a final
  short model block. Processing after finish requires reset.
- Add optional `Detection.sample_index` and derived `timestamp`, identifying
  the model-window end on the 16 kHz stream clock, rather than an exact speech end.
- Add constructor-level `format` configuration and `reset(format=...)`.
- Export typed `AudioFrame` and `SampleFormat` aliases and defer backend imports
  until detector construction.

### Breaking

WakewordKit raises its own exceptions instead of builtin ones. All derive from
`WakeWordKitError`, which derives from `Exception`, and all are exported from
`wakewordkit`. They are not subclasses of `ValueError`, `TypeError` or
`RuntimeError`, so existing `except` clauses must change:

| Situation | Before | After |
| --- | --- | --- |
| Invalid `threshold`, `vad_threshold` or `cooldown` | `ValueError` | `ConfigurationError` |
| Invalid `AudioFormat` field | `ValueError` | `ConfigurationError` |
| `format` is not an `AudioFormat` | `TypeError` | `ConfigurationError` |
| Invalid `CustomWakeWord` name or path, unknown or duplicate wake word | `ValueError` | `ConfigurationError` |
| Wake words passed as a list | `TypeError` | `ConfigurationError` |
| Invalid training recipe or unknown Piper voice | `ValueError` | `ConfigurationError` |
| Frame with wrong bytes, shape, dtype or values | `ValueError` | `AudioFrameError` |
| Frame of an unsupported type | `TypeError` | `AudioFrameError` |
| Model file not found | `FileNotFoundError` | `ModelError` |
| Model does not load or is not a binary classifier | `ValueError` | `ModelError` |
| openWakeWord is not installed | `ImportError` | `ModelError` |
| Overlapping calls, or processing a finished or failed stream | `RuntimeError` | `StreamError` |
| Format changed without `reset(format=...)` | `ValueError` | `StreamError` |

```python
# before
try:
    detection = detector.process_sync(frame)
except (RuntimeError, ValueError):
    detector.reset()

# after
from wakewordkit import WakeWordKitError

try:
    detection = detector.process_sync(frame)
except WakeWordKitError:
    detector.reset()
```

`wakewordkit.training`:

- Clip kinds are the new `ClipKind` string enum. `VoiceSpec.kinds` holds its members
  and `Recipe.phrases()` and `Recipe.clip_count()` take one. Recipes, folder names
  and reports keep the same strings.

  ```python
  recipe.phrases("positive")  # before
  recipe.phrases(ClipKind.POSITIVE)  # after
  ```

- Internal trainer modules moved without aliases: `WakeWordClassifier` and
  `export_onnx` from `training.train` to `training.classifier`, `Evaluation` to
  `training.evaluation`, `plan_jobs` and `SynthesisJob` from `training.synthesize` to
  `training.plan`, `npy_header` from `training.download` to `training.npy`.
  `recipe.CLIP_KINDS` is replaced by `ClipKind`, `synthesize.load_voice()` by
  `load_single_threaded_voice()`, and `Augmenter.clean_window()` by
  `unaugmented_window()`.
- `build_features()` and `synthesize_all()` take `workers` and `seed` by keyword,
  `plan_jobs()` takes `seed`, and `record_long()` takes `minutes` and `device`.
- Internal core class `wakewordkit.backend.Backend` is now the callable
  `WakeWordScorer`: `Backend(models, vad).predict(block)` becomes
  `WakeWordScorer(models, vad)(block)`.

### Contract changes and migration from 0.5.0

1. Pass models as individual positional arguments. Replace
   `WakeWordDetector(words)` with `WakeWordDetector(*words)` for a non-empty list.
   Explicit list arguments, including `[]`, raise an error. No arguments still
   selects all four built-in models.
2. Match arrays to `AudioFormat.sample_format`: `int16` for `pcm_s16le`, or finite
   normalized `float32` in [-1, 1] for `pcm_f32le`. Use `(samples, channels)` arrays
   or `(samples,)` for mono. Other dtypes, flattenable/transposed layouts and
   incomplete interleaved byte/channel frames now raise errors.
3. Keep one ordered stream per detector and await each async call. Overlapping
   process, finish and reset operations raise `StreamError`. Async calls copy
   mutable input before dispatch.
4. Cancellation before async admission consumes nothing. After admission,
   cancellation is deferred and suppressed so the result or inference exception
   is delivered before the stream is released. Async timeouts are not hard
   inference deadlines.
5. Changing audio format requires `reset(format=new_format)`. Reset discards
   pending audio, starts a new sample clock, reloads models synchronously and
   repeats backend warmup. It is intended for a new stream or a discontinuity.
6. Use `process_all[_sync]()` for exhaustive batch/offline processing and call
   `finish[_sync]()` at end of input to process delayed and trailing samples.
7. Thresholds, VAD threshold, cooldown and audio samples now require valid finite
   values. Model paths, file stems and public labels must be unique. Custom
   classifiers must satisfy the documented binary openWakeWord ONNX contract;
   general and multiclass models are rejected.

### Examples, validation and licensing

- Process the final short WAV frame and use audio-time cooldown offline.
- Close microphone streams on failed or cancelled startup; bound captured audio
  and event-loop notification backlog at the callback boundary.
- Add real-backend inference/state/reset tests, resampling-quality tests, strict
  public API typing, and isolated wheel installation checks. CI covers Python
  3.12-3.15 on Linux and Windows. Python 3.15 uses the conda-forge CPU build of
  ONNX Runtime.
- Add reproducible latency/CPU/memory benchmarking and an annotated corpus
  evaluator. Recognition-quality claims still require representative recordings;
  the included engineering smoke benchmark does not establish those rates.
- Keep backend initialization warnings visible. Separate the MIT code license
  from upstream pretrained model licensing, including CC BY-NC-SA 4.0 restrictions.

### Internal structure

- Split the detector into a public facade and a private per-stream pipeline; a
  reset replaces the stream object instead of clearing its fields. Isolate the
  openWakeWord file-stem labels behind the backend boundary and move model
  selection next to the model types. No public behavior changes.
- Check the style guide with Smelt 0.36.0 and the shared Smelt Policy. `smelt.yml`
  keeps only project settings; the managed copies in `.smelt/` supply the rest.
  `smelt verify` runs Ruff, formatting and Smelt in one step. README,
  CONTRIBUTING and `docs/` now have word budgets and a 60-word paragraph limit.
  Module names may not share a prefix across imported siblings or have more
  than two underscore-separated parts. Duplicate `StrEnum` classes, mutually
  exclusive boolean parameters and repeated `Annotated` parameter types are
  errors. So are imports between test modules and methods that name their own
  class as the return type instead of `Self`.

See [README.md](README.md) for the full contract and
[docs/RELEASING.md](docs/RELEASING.md) for the release procedure.
