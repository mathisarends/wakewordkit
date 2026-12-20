# Training a custom wake word

`wakewordkit-train` turns a YAML recipe into an openWakeWord-compatible `.onnx`
model. It runs on a CPU; no GPU needed.

```bash
pip install "wakewordkit[train]"
wakewordkit-train run examples/training/hey_cara.yaml --output hey_cara.onnx
```

For Python 3.15, use the [Micromamba setup](../CONTRIBUTING.md#checks) and sync
with `--extra train`. Run the CLI with
`micromamba run -n wakewordkit315 uv run --no-sync wakewordkit-train`.

```python
from wakewordkit import CustomWakeWord, WakeWordDetector

detector = WakeWordDetector(CustomWakeWord("hey_cara", "hey_cara.onnx"))
```

| | Full run (16-thread desktop CPU) |
| --- | --- |
| Download | about 4.5 GB, once |
| Time | about 1 h: 40 min synthesis, 15 min features, 10 min training |

## Pipeline

`run` executes four steps. Each skips work that already exists, so an
interrupted run resumes; delete a step's folder to redo it.

| Step | What it does |
| --- | --- |
| `download` | Piper voices from the recipe, 270 room impulse responses, 11 h of validation features and the first 1M windows (about 3 GB) of openWakeWord's ACAV100M negatives |
| `synthesize` | Piper speaks the wake word, near misses and everyday sentences with random speakers and rates |
| `features` | Places each clip in a 2 s window, augments it (reverb, noise, babble, EQ, speed, gain) and embeds it with openWakeWord's frontend |
| `train` | Trains a small MLP on 16 embeddings (2 s), keeps the best checkpoint and exports ONNX |

Training details:

- Wake words end just before the window ends, where a live detection happens.
  Half of the near misses sit there too, so "Hey Clara" is not learned as
  "Hey Cara". The other half sits anywhere, including partly outside the window.
- Batches are mostly negatives, as in openWakeWord: false activations come from
  the long tail of ordinary audio. The negative loss weight ramps up to
  `max_negative_weight` over the first half, once the positives are learned.
- Every 2,000 steps, ACAV windows the model scores too high are mined and shown
  more often.
- Every 1,000 steps, recall and false activations per hour are measured on the
  11 h validation stream. The model scores every 80 ms; scores within 19 steps
  (about 1.5 s) of an activation count as the same one. The best checkpoint within
  `target_false_positives_per_hour` wins.

## Commands

All commands take the recipe as their first argument (except `devices`).

| Command | Purpose |
| --- | --- |
| `run [--output model.onnx]` | all four pipeline steps |
| `download`, `synthesize`, `features`, `train` | a single step |
| `listen [--device N]` | live microphone test |
| `phrases` | fire rate for every wake-word and near-miss phrase |
| `score clips/ more.wav` | peak score per file |
| `record positive\|negative\|background` | record your own audio |
| `devices` | list audio devices |

`listen`, `score` and `phrases` use `WakeWordDetector`, the same pipeline your
application uses.

## Work directory

Defaults to `~/.cache/wakewordkit/training`; override with `--workdir` or
`WAKEWORDKIT_TRAINING_DIR`.

```text
downloads/            voices, impulse responses, negative features (shared)
background/           your ambient recordings (shared)
<name>/clips/         synthesized clips with .json manifests
<name>/recordings/    your own positive and negative takes
<name>/features/      embedding windows
<name>/runs/          <name>.onnx, report.json, <name>.phrases.json
```

## Recipes

[examples/training/hey_cara.yaml](../examples/training/hey_cara.yaml) is a
complete, commented recipe for a German wake word.

| Field | Meaning |
| --- | --- |
| `name` | model file name and detection label (an identifier) |
| `positive` | wake-word phrases per voice family (`de`, `en`, ...) |
| `adversarial` | near misses that must not fire |
| `sentences` | everyday speech, used as negatives and background babble |
| `voices` | Piper voices: `name`, `family`, `weight`, optional `kinds` |
| `clips` | clip counts per kind, `test_fraction`, `max_positive_seconds` |
| `features` | augmentation rounds, noise windows, ACAV rows to download |
| `training` | steps, batch size, learning rate, layer size, `max_negative_weight`, `target_false_positives_per_hour` |

- Every phrase family needs at least one voice of that family.
- Text in `[[ ]]` is raw IPA, e.g. to make English voices say a German name.
- Multi-speaker voices (`libritts_r`, `vctk`, `l2arctic`) add the most variety.
  Browse them at [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices).

## Your own recordings

Synthetic speech gets a model working. Recordings of the real people, microphone
and room make it reliable. They are optional and mixed in when present.

```bash
wakewordkit-train devices
wakewordkit-train record recipe.yaml positive --takes 60 --device 1
wakewordkit-train record recipe.yaml negative --minutes 5 --device 1
wakewordkit-train record recipe.yaml background --minutes 10 --device 1
```

| Kind | What to record |
| --- | --- |
| `positive` | one wake word per prompt; every third take is held out for testing |
| `negative` | normal talk without the wake word, ideally with tricky near misses |
| `background` | the room as it usually sounds |

Then delete `<name>/features/` and rerun `features` and `train`. Checkpoints are
now selected by `recorded_recall`.

## Reading the results

`runs/report.json` lists every evaluation:

| Metric | Meaning | Target |
| --- | --- | --- |
| `synthetic_recall` / `recorded_recall` | held-out wake-word windows scoring at least 0.5 | higher is better |
| `false_positives_per_hour` | activations on 11 h of mixed audio | < 0.5 usable, < 0.2 good |
| `adversarial_false_accept_rate` | near-miss windows that fire | lower is better |

Recall is measured on heavily augmented single windows, so real utterances
are usually detected more often. The most useful check is `phrases`: it shows
which near misses still fire. Add recordings or near misses for those.

Synthetic metrics do not replace real recordings; see
[EVALUATION.md](EVALUATION.md) before claiming real-world quality.

## Tips

- **Restrict babbling voices.** Piper's MLS voices (`de_DE-mls`, `nl_NL-mls`)
  can ramble for seconds on short phrases. Use them with `kinds: [sentences]`.
  Wake-word clips longer than `max_positive_seconds` are such babble, not slow
  speech, and are regenerated with calmer voice settings.
- **Keep negative weight and mining on.** Without them a model can fire around
  100 times per hour on random audio despite a low training loss.
- **Raise the detector `threshold`** to trade recall for fewer false activations.

## Licenses

The downloaded voices, impulse responses and negative features have their own
licenses, which also bind the models trained from them. Check each dataset and
voice model card.
