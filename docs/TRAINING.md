# Training a custom wake word

`wakewordkit-train` builds an openWakeWord-compatible `.onnx` model for any
phrase. Load the result with `CustomWakeWord`. Training runs on a CPU; a GPU is
not needed.

```bash
pip install "wakewordkit[train]"
wakewordkit-train run examples/training/hey_cara.yaml --output hey_cara.onnx
```

```python
from wakewordkit import CustomWakeWord, WakeWordDetector

detector = WakeWordDetector(CustomWakeWord("hey_cara", "hey_cara.onnx"))
```

A full run downloads about 4.5 GB and takes roughly an hour on a 16-thread
desktop CPU: about 40 minutes of speech synthesis, 15 minutes of feature
extraction and 10 minutes of training.

## How it works

openWakeWord turns audio into 96-dimensional speech embeddings every 80 ms with
a frozen, pretrained frontend. A wake-word model is a small classifier that
looks at the last 16 embeddings (about 2 s of audio) and outputs a score.
Training it needs labelled 2 s windows, not hours of GPU time:

1. **download**: fetches the Piper voices named in the recipe, 270 room
   impulse responses, 11 h of validation embeddings and the first 1M windows
   (about 3 GB) of openWakeWord's precomputed ACAV100M negative features. The
   17 GB source file is read with a byte-range request, so only that prefix is
   downloaded.
2. **synthesize**: Piper speaks the wake word, near misses ("Hey Clara") and
   everyday sentences with random speakers and speaking rates. Text in `[[ ]]`
   is raw IPA, for example to make English voices pronounce a German name.
   Every clip gets a `.json` manifest with its voice, speaker and text.
3. **features**: each clip is placed in a 2 s window and augmented with
   reverb, background noise, babble, EQ, speed and gain, then embedded with
   openWakeWord's frontend. Wake-word clips end shortly before the window ends,
   where a live detection happens. Half of the near misses are placed there
   too, so the model learns to tell them apart at that position.
4. **train**: a 3-layer MLP learns from batches that are mostly negatives.
   The negative loss weight ramps up during training, and every 2,000 steps
   the ACAV windows the model currently scores too high are mined and shown
   more often. Every 1,000 steps it measures recall and false activations per
   hour on the 11 h validation stream. It keeps the best checkpoint within
   `target_false_positives_per_hour` and exports ONNX.

Each step skips work that already exists, so an interrupted run resumes. To
redo a step, delete its folder in the work directory.

## Commands

```bash
wakewordkit-train run        recipe.yaml [--output model.onnx]  # all four steps
wakewordkit-train download   recipe.yaml
wakewordkit-train synthesize recipe.yaml
wakewordkit-train features   recipe.yaml
wakewordkit-train train      recipe.yaml [--output model.onnx]
wakewordkit-train phrases    recipe.yaml   # fire rate per phrase
wakewordkit-train listen     recipe.yaml [--device N]  # live microphone test
wakewordkit-train score      recipe.yaml clips/ more.wav
wakewordkit-train record     recipe.yaml positive|negative|background
wakewordkit-train devices
```

Data lives in `~/.cache/wakewordkit/training` unless `--workdir` or
`WAKEWORDKIT_TRAINING_DIR` points elsewhere. Downloads and background
recordings are shared by all recipes; everything else lives in a folder named
after the recipe:

```text
downloads/            voices, impulse responses, negative features
background/           your ambient recordings, used as noise
<name>/clips/         synthesized clips with .json manifests
<name>/recordings/    your own positive and negative takes
<name>/features/      embedding windows per data set
<name>/runs/          <name>.onnx, report.json, <name>.phrases.json
```

`listen`, `score` and `phrases` run audio through `WakeWordDetector`, the same
pipeline applications use. `listen` captures at the microphone's native rate
and lets the detector resample it.

## Recipes

[examples/training/hey_cara.yaml](../examples/training/hey_cara.yaml) is a
complete recipe for a German wake word. The fields:

| Field | Meaning |
| --- | --- |
| `name` | Model file name and detection label; must be an identifier. |
| `positive` | Wake-word phrases per voice family (`de`, `en`, ...). |
| `adversarial` | Near misses that must not fire. |
| `sentences` | Everyday speech, used as negatives and as background babble. |
| `voices` | Piper voices: `name`, `family`, `weight` (share of clips), optional `kinds`. |
| `clips` | Clip counts per kind, `test_fraction`, `max_positive_seconds`. |
| `features` | Augmentation rounds, noise windows and how many ACAV rows to download. |
| `training` | Steps, batch size, learning rate, layer size, `max_negative_weight`, `target_false_positives_per_hour`. |

Every phrase family needs at least one voice of that family. Browse voices at
[rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices).
Multi-speaker voices (`libritts_r`, `vctk`, `l2arctic`) add the most speaker
variety.

## Your own recordings

Synthetic speech gets a model working; recordings of the people, microphone
and room that will use it make it reliable. They are optional and mixed in
when present:

```bash
wakewordkit-train devices
wakewordkit-train record recipe.yaml positive --takes 60 --device 1
wakewordkit-train record recipe.yaml negative --minutes 5 --device 1
wakewordkit-train record recipe.yaml background --minutes 10 --device 1
```

- **positive**: one wake word per prompt; the prompt suggests variations.
  Every third take is held out for testing, and each training take is
  augmented 60 times.
- **negative**: normal talk without the wake word, ideally with the near
  misses that worry you.
- **background**: the room as it usually sounds, mixed in as noise.

Afterwards delete `<name>/features/` and run `features` and `train` again. The
report then also shows `recorded_recall` and selects checkpoints by it.

## Reading the results

`runs/report.json` lists every evaluation:

- `synthetic_recall` / `recorded_recall`: share of held-out wake-word windows
  scoring at least 0.5. Windows are heavily augmented, so whole utterances,
  which the detector scores over several windows, are detected more often.
- `false_positives_per_hour`: distinct activations on 11 h of mixed audio.
  Below 0.5 is usable; below 0.2 is good.
- `adversarial_false_accept_rate`: share of near-miss windows that fire.

`phrases` is often the most useful check. It speaks every phrase of the recipe
with clean voices, streams it through the model and shows which near misses
still fire. Add takes or new near misses to the recipe for those.

A higher detector `threshold` trades recall for fewer false activations. See
[EVALUATION.md](EVALUATION.md) before claiming real-world quality; synthetic
metrics do not replace real recordings.

## Lessons from the first model

- Piper's MLS voices (`de_DE-mls`, `nl_NL-mls`) babble for 2-5 s on short
  phrases. As wake-word or near-miss speakers they poisoned a third of the
  data. Restrict such voices with `kinds: [sentences]`. Synthesis also
  regenerates wake-word clips longer than `max_positive_seconds`.
- Near misses must also sit where the wake word sits in the window; otherwise
  "Hey Clara" fires as often as "Hey Cara".
- Without a strong negative weight and hard-negative mining the model fires on
  random audio about 100 times per hour, even with a low training loss.
