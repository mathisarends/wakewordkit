# wakewordkit

Wake-word detection for PCM audio your application already captures, powered by
[openWakeWord 0.4.0](https://github.com/dscripka/openWakeWord/tree/v0.4.0).
Supports CPython 3.12 through 3.15.

<details open>
<summary>Audio pipeline</summary>

```mermaid
---
config:
  flowchart:
    padding: 8
    rankSpacing: 20
    wrappingWidth: 180
---
flowchart TD
    pcm["PCM audio"]
    prepare["Decode and downmix<br/>Streaming resampler"]
    infer["80 ms blocks<br/>openWakeWord"]
    detections["Cooldown filter<br/>Wake-word detections"]

    pcm --> prepare --> infer --> detections
```

</details>

Your application keeps capture, pre-roll, recording and STT routing. WakewordKit
only answers one question: did someone just say the wake word?

## Install

Install from PyPI on Python 3.12 through 3.14.

```bash
pip install wakewordkit
```

For Python 3.15, install the CPU build of ONNX Runtime from
[conda-forge](https://anaconda.org/conda-forge/onnxruntime), which has Python
3.15 builds for Linux, Windows x64, and Apple Silicon. Install WakewordKit from
a checkout of this repository.

```bash
conda create -n wakewordkit315 -c conda-forge --override-channels python=3.15 "onnxruntime=*=*_cpu" pip
conda run -n wakewordkit315 python -m pip install .
```

The bundled models ship with the pinned openWakeWord wheel. Nothing is
downloaded at runtime.

## Quickstart

```python
from wakewordkit import AudioFormat, WakeWordDetector

detector = WakeWordDetector("hey_jarvis", format=AudioFormat(48_000, 2, "pcm_s16le"))

while chunk := await microphone.read():
    if detection := await detector.process(chunk):
        print(detection.name, detection.score, detection.timestamp)

for detection in await detector.finish():
    print(detection)
```

| Method | Returns | Use it for |
| --- | --- | --- |
| `process()` / `process_sync()` | first `Detection` or `None` | live audio |
| `process_all()` / `process_all_sync()` | every detection, in audio order | large frames, offline evaluation |
| `finish()` / `finish_sync()` | remaining detections | end of stream: flushes and pads the tail |
| `reset(format=...)` | `None` | start a new stream |

The async methods run inference in a worker thread. Construction and `reset()`
load models synchronously, so keep them out of latency-sensitive loops.

## Models

```python
from wakewordkit import CustomWakeWord, WakeWord, WakeWordDetector

WakeWordDetector()  # all bundled models
WakeWordDetector("hey_jarvis")
WakeWordDetector(WakeWord.ALEXA, WakeWord.HEY_MYCROFT)
WakeWordDetector(CustomWakeWord("hey_computer", "models/hey_computer.onnx"))
```

- **Bundled** (English): `alexa`, `hey_jarvis`, `hey_mycroft`, `hey_marvin`.
- **Custom**: an openWakeWord 0.4.0 binary classifier with input
  `float32 [batch, frames, 96]` (1 to 116 frames) and output `float32 [batch, 1]`.
  Build your own with [`wakewordkit-train`](#training-custom-wake-words).
- Pass models as separate arguments, not as a list. Names, paths and file stems
  must be unique, ignoring case.

## Audio input

| `sample_format` | Bytes | NumPy | Range |
| --- | --- | --- | --- |
| `pcm_s16le` | little-endian int16 | `int16` | -32768 to 32767 |
| `pcm_f32le` | little-endian float32 | `float32` | finite, [-1, 1] |

- Any sample rate and channel count; stereo is averaged to mono.
- Frames of any length are fine, including 20 ms and empty ones.
- Bytes are interleaved and must hold whole channel frames. Arrays are
  `(samples, channels)` or `(samples,)`, with a dtype matching `sample_format`.
  No guessing or conversion.
- 16 kHz mono int16 is used as is. Other rates go through the
  [SoXR](https://python-soxr.readthedocs.io/en/latest/soxr.html) HQ streaming
  resampler, which adds a small, rate-dependent delay.

## Stream rules

- **One detector, one stream.** Await each call before the next; overlapping
  calls raise `StreamError`.
- **Fixed format.** Set it at construction or on the first call. Changing it
  needs `reset(format=...)`.
- **Reset** rebuilds the backend and clears all buffers, the clock and the
  cooldown. Reset after an inference error.
- **Cancellation** is deferred once a call is running: the worker finishes
  first, so `asyncio.timeout()` is not a hard inference deadline.
- **Cooldown** (default 1.5 s) counts processed audio seconds across all wake
  words. `cooldown=0` disables it.

## Detections

`Detection` has `name`, `score`, `sample_index` and `timestamp` (seconds at
16 kHz). The index marks the end of the 80 ms model block that fired, not the
exact end of the spoken word. Each block yields at most one detection: the
best-scoring model that reaches `threshold`. Scores are model outputs, not calibrated
probabilities; `threshold` and `vad_threshold` must lie in [0, 1].

## Errors

Every error WakewordKit raises on its own derives from `WakeWordKitError`.

| Error | Raised when |
| --- | --- |
| `ConfigurationError` | an option, `AudioFormat`, wake-word selection or training recipe is invalid |
| `AudioFrameError` | a frame has the wrong type, layout, dtype or value range |
| `ModelError` | a model file is missing, does not load or is not a binary openWakeWord classifier |
| `StreamError` | calls overlap, the format changes within a stream, or the stream needs `reset()` |

## Training custom wake words

```bash
pip install "wakewordkit[train]"
wakewordkit-train run examples/training/hey_cara.yaml --output hey_cara.onnx
wakewordkit-train listen examples/training/hey_cara.yaml   # live microphone test
```

Trains a model from synthetic speech on a CPU in about an hour. See
[docs/TRAINING.md](docs/TRAINING.md).

## Examples

| Example | Shows |
| --- | --- |
| [`detect_from_wav.py`](examples/detect_from_wav.py) | offline processing of a WAV file |
| [`external_microphone.py`](examples/external_microphone.py) | live microphone with a bounded buffer |
| [`stt_tts_assistant.py`](examples/stt_tts_assistant.py) | half-duplex voice assistant (needs `OPENAI_API_KEY`) |

```bash
uv sync --locked --dev --extra examples
uv run python examples/detect_from_wav.py recording.wav
```

## Development

[CONTRIBUTING.md](CONTRIBUTING.md) covers checks and architecture,
[docs/EVALUATION.md](docs/EVALUATION.md) benchmarks and recognition evaluation.

## Licenses

| Component | License |
| --- | --- |
| WakewordKit code | MIT ([LICENSE](LICENSE)) |
| openWakeWord code | Apache-2.0 |
| Bundled openWakeWord models | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), **non-commercial** ([upstream](https://github.com/dscripka/openWakeWord/blob/v0.4.0/README.md#license)) |
| SoXR / python-soxr | [LGPL-2.1-or-later](https://github.com/dofuuz/python-soxr#credit-and-license) |
| Custom models | set by their authors and training data |

Custom models still run on openWakeWord's shared feature models. Training data
(voices, impulse responses, negative features) carries its own licenses, which
also bind the models trained from it.
