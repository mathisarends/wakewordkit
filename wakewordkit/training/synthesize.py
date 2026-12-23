import json
import logging
import random
from collections import defaultdict
from itertools import batched, chain
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import onnxruntime
import soundfile
from numpy.typing import NDArray
from piper_tts import PiperConfig, PiperVoice, SynthesisConfig
from piper_tts.phonemize_espeak import ESPEAK_DATA_DIR
from scipy.signal import resample_poly
from tqdm import tqdm

from .plan import SynthesisJob, plan_jobs
from .recipe import SAMPLE_RATE, Recipe, Workspace

logger = logging.getLogger(__name__)

_JOBS_PER_TASK = 200
_MAX_ATTEMPTS = 5


def synthesize_all(
    recipe: Recipe, workspace: Workspace, *, workers: int, seed: int = 0
) -> None:
    speakers = {
        voice.name: speaker_count(workspace.voices, voice.name)
        for voice in recipe.voices
    }
    jobs = plan_jobs(recipe, workspace, speakers, seed=seed)
    if not jobs:
        logger.info("All clips already exist")
        return
    logger.info("Synthesizing %d clips with %d workers", len(jobs), workers)
    tasks = _group_by_voice(jobs, random.Random(seed))
    with (
        Pool(workers, initializer=_init_worker, initargs=(workspace.voices,)) as pool,
        tqdm(total=len(jobs), desc="synthesize") as bar,
    ):
        for done in pool.imap_unordered(_run_task, tasks):
            bar.update(done)


def speaker_count(voice_dir: Path, name: str) -> int:
    config_path = voice_dir / f"{name}.onnx.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return int(config.get("num_speakers", 1))


def load_single_threaded_voice(model_path: Path) -> PiperVoice:
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    config_path = model_path.with_suffix(".onnx.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    session = onnxruntime.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    return PiperVoice(
        config=PiperConfig.from_dict(config),
        session=session,
        espeak_data_dir=ESPEAK_DATA_DIR,
        download_dir=model_path.parent,
    )


def synthesize_clip(
    voice: PiperVoice, text: str, config: SynthesisConfig
) -> NDArray[np.float32] | None:
    chunks = [chunk.audio_float_array for chunk in voice.synthesize(text, config)]
    if not chunks:
        return None
    audio = _to_model_rate(np.concatenate(chunks), voice.config.sample_rate)
    return _trim_silence(audio)


def _to_model_rate(
    audio: NDArray[np.floating], sample_rate: int
) -> NDArray[np.float32]:
    if sample_rate == SAMPLE_RATE:
        return audio.astype(np.float32)
    divisor = int(np.gcd(sample_rate, SAMPLE_RATE))
    resampled = resample_poly(audio, SAMPLE_RATE // divisor, sample_rate // divisor)
    return np.asarray(resampled, dtype=np.float32)


def _group_by_voice(
    jobs: list[SynthesisJob], rng: random.Random
) -> list[tuple[SynthesisJob, ...]]:
    by_voice: dict[str, list[SynthesisJob]] = defaultdict(list)
    for job in jobs:
        by_voice[job.voice].append(job)
    tasks = list(
        chain.from_iterable(
            batched(voice_jobs, _JOBS_PER_TASK) for voice_jobs in by_voice.values()
        )
    )
    rng.shuffle(tasks)
    return tasks


_worker_voice_dir = Path()
_worker_voices: dict[str, PiperVoice] = {}


def _init_worker(voice_dir: Path) -> None:
    global _worker_voice_dir
    _worker_voice_dir = voice_dir


def _run_task(jobs: tuple[SynthesisJob, ...]) -> int:
    for job in jobs:
        voice = _keep_one_voice_loaded(job.voice)
        audio = _synthesize_without_babble(voice, job)
        if audio is None:
            continue
        job.destination.parent.mkdir(parents=True, exist_ok=True)
        partial = job.destination.with_suffix(".part")
        soundfile.write(partial, audio, SAMPLE_RATE, subtype="PCM_16", format="WAV")
        partial.replace(job.destination)
        manifest = {
            "voice": job.voice,
            "speaker_id": job.speaker_id,
            "text": job.text,
            "seconds": round(audio.size / SAMPLE_RATE, 3),
        }
        job.destination.with_suffix(".json").write_text(
            json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
        )
    return len(jobs)


def _keep_one_voice_loaded(name: str) -> PiperVoice:
    voice = _worker_voices.get(name)
    if voice is None:
        _worker_voices.clear()
        voice = load_single_threaded_voice(_worker_voice_dir / f"{name}.onnx")
        _worker_voices[name] = voice
    return voice


def _synthesize_without_babble(
    voice: PiperVoice, job: SynthesisJob
) -> NDArray[np.float32] | None:
    rng = random.Random(str(job.destination))
    config = SynthesisConfig(
        speaker_id=job.speaker_id,
        length_scale=job.length_scale,
        noise_scale=job.noise_scale,
        noise_w_scale=job.noise_w_scale,
    )
    for _ in range(_MAX_ATTEMPTS):
        audio = synthesize_clip(voice, job.text, config)
        if audio is not None and (
            job.max_seconds is None or audio.size <= job.max_seconds * SAMPLE_RATE
        ):
            return audio
        config = SynthesisConfig(
            speaker_id=job.speaker_id,
            length_scale=rng.uniform(0.8, 1.1),
            noise_scale=rng.uniform(0.3, 0.6),
            noise_w_scale=rng.uniform(0.4, 0.8),
        )
    return None


def _trim_silence(
    audio: NDArray[np.float32], threshold: float = 0.02, margin: int = 1600
) -> NDArray[np.float32]:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    loud = np.flatnonzero(np.abs(audio) > threshold * peak)
    if loud.size == 0:
        return audio
    start = max(0, int(loud[0]) - margin)
    end = min(audio.size, int(loud[-1]) + margin)
    return audio[start:end]
