"""Cloud-only ACOUSTIC feature preparation from local JSONL or HF-style Parquet shards.

Stores the waveform, log-mel, pitch/voicing and energy of each recording. It
does not tokenize text: phoneme tokens and durations are a separate, versioned
annotation layer (``tiny_voca.annotate``), so a front-end or aligner change
never forces this expensive step to run again.

No network access: use the HF CLI separately to obtain a pinned dataset snapshot.
"""

import argparse
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from .config import Config
from .journal import append, atomic_json, file_hash, json_safe, recover

MIN_FRAMES = 32


def records(source):
    if source.suffix == ".jsonl":
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as error:
                        yield {"_input_error":str(error)}
    elif source.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(source).iter_batches(batch_size=16):
            yield from batch.to_pylist()
    else:
        raise ValueError("input must be .jsonl or .parquet")


def extract(wave, config):
    import librosa
    c = config
    if wave.ndim != 1 or not np.isfinite(wave).all() or not wave.size:
        raise ValueError("expected finite mono audio")
    frames = math.ceil(len(wave)/c.hop)
    if frames < 1:
        raise ValueError("empty audio")
    if np.max(np.abs(wave)) > 1.01 or np.sqrt(np.mean(wave**2)) < 1e-5:
        raise ValueError("audio is clipped/out of range or effectively silent")
    wave = np.pad(wave, (0, frames*c.hop-len(wave))).astype(np.float32)
    spectrum = librosa.stft(wave, n_fft=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[:, :frames]
    filters = librosa.filters.mel(sr=c.sample_rate, n_fft=c.n_fft, n_mels=c.n_mels)
    mel = np.log(np.maximum(filters @ np.abs(spectrum)**2, 1e-5)).T
    f0, voiced, _ = librosa.pyin(wave, fmin=c.f0_min, fmax=c.f0_max, sr=c.sample_rate,
                                frame_length=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")
    f0, voiced = f0[:frames], voiced[:frames]
    pitch = np.where(voiced, np.log(np.maximum(np.nan_to_num(f0, nan=200.0), 1)/200.0), 0)
    rms = librosa.feature.rms(y=wave, frame_length=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[0, :frames]
    prosody = np.stack((pitch, voiced.astype(np.float32), np.log(np.maximum(rms, 1e-5))), axis=-1)
    return {"wave": torch.from_numpy(wave), "mel": torch.from_numpy(mel.astype(np.float32)),
            "prosody": torch.from_numpy(prosody.astype(np.float32))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--speaker-column", default="voice_id")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--resume", action="store_true", help="Skip durably accepted/rejected records from these same inputs")
    parser.add_argument("--peak", type=float, help="Scale every clip so that its loudest sample has this value (e.g. 0.95)")
    parser.add_argument("--notch-hz", type=float, help="Filter out a steady hum at this frequency before anything else")
    parser.add_argument("--workers", type=int, default=1, help="Processes for the DSP (pitch tracking is slow and single-threaded)")
    args = parser.parse_args()
    c = Config.from_dict(json.loads(args.config.read_text())) if args.config else Config()
    args.output.mkdir(parents=True, exist_ok=True)
    # Lock is held through completion or an exception. Different splits may run separately.
    with (args.output/(args.split+".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare_split(args, c)


_setup = {}


def _worker_setup(config, split, text_column, speaker_column, output, peak=None, notch=None):
    # One thread per process: the pool already uses every core.
    torch.set_num_threads(1)
    _setup.update(config=Config.from_dict(config), split=split, text_column=text_column, speaker_column=speaker_column,
                  output=Path(output), peak=peak, notch=notch)


def _prepare_record(task):
    """Read, check and convert one source row; writes its feature file.
    Returns ``(record_key, source, id, manifest entry or None, error or None)``."""
    record_key, source, row = task
    c, split, output = _setup["config"], _setup["split"], _setup["output"]
    source_path = Path(source)
    identifier = None
    try:
        if not isinstance(row, dict):
            raise ValueError("row must be an object")
        if "_input_error" in row:
            raise ValueError(row["_input_error"])
        identifier = row.get("id")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("row must have a stable nonempty string id")
        if row.get("split", split) != split:
            raise ValueError("row split differs from --split")
        text, speaker = row[_setup["text_column"]], row[_setup["speaker_column"]]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a nonempty string")
        if speaker not in c.speakers:
            raise ValueError(f"unknown speaker {speaker!r}; expected {c.speakers}")
        provenance = json_safe({k:row[k] for k in ("text_id", "origin", "source_id", "source_license", "source_url", "teacher_model", "reference_audio", "cer") if k in row})
        audio = row["audio"]
        if isinstance(audio, dict):
            audio = io.BytesIO(audio["bytes"]) if audio.get("bytes") is not None else source_path.parent / audio["path"]
        else:
            audio = source_path.parent / audio      # an absolute path stays as it is
        wave, sr = sf.read(audio, dtype="float32")
        if sr != c.sample_rate:
            from scipy.signal import resample_poly      # e.g. 48 kHz recordings: polyphase low-pass and decimate
            divisor = math.gcd(sr, c.sample_rate)
            wave = resample_poly(wave, c.sample_rate // divisor, sr // divisor, axis=0).astype(np.float32)
        frames = math.ceil(len(wave)/c.hop)
        if not MIN_FRAMES <= frames <= c.max_frames:
            raise ValueError("audio duration outside admission limits")
        if _setup["notch"] and wave.ndim == 1:
            # Remove a steady hum at one frequency (zero-phase notch, about 11 Hz wide at 90 Hz).
            from scipy.signal import filtfilt, iirnotch
            wave = filtfilt(*iirnotch(_setup["notch"], 8.0, fs=c.sample_rate), wave.astype(np.float64)).astype(np.float32)
        if _setup["peak"] and wave.ndim == 1 and np.isfinite(wave).all() and np.abs(wave).max() > 1e-4:
            # One gain per clip. The model's level constants (mel_mean, energy_mean,
            # the log floor) assume clips near full scale, as in upstream's dataset.
            wave = wave * (_setup["peak"] / np.abs(wave).max())
        name = hashlib.sha256(identifier.encode()).hexdigest()+".pt"
        entry = {"record_key":record_key, "id":identifier, "path":f"{split}/{name}", "acoustic":c.acoustic_fingerprint,
                 "text_hash":hashlib.sha256(text.strip().encode()).hexdigest(), "text":text,
                 "speaker":speaker, "source_file":source, "frames":frames, "provenance":provenance}
        json.dumps(entry, ensure_ascii=False, allow_nan=False)  # Validate before expensive DSP.
        sample = extract(wave, c)
        sample.update(speaker=c.speakers.index(speaker))
        feature_dir = output / split
        temporary = feature_dir/(name+f".{os.getpid()}.tmp")
        with temporary.open("wb") as stream:
            torch.save(sample, stream)
        os.replace(temporary, feature_dir/name)
    except Exception as error:
        return record_key, source, identifier, None, f"{type(error).__name__}: {error}"
    return record_key, source, identifier, entry, None


def prepare_split(args, c):
    manifest = args.output / (args.split+".jsonl")
    rejects = args.output / (args.split+".rejected.jsonl")
    metadata_path = args.output/(args.split+".preparation.json")
    peak = getattr(args, "peak", None)
    notch = getattr(args, "notch_hz", None)
    identity = {"acoustic":c.acoustic_fingerprint, **({"peak":peak} if peak else {}), **({"notch_hz":notch} if notch else {}),
                "sources":[{"path":str(p.resolve()), "sha256":file_hash(p)} for p in args.inputs],
                "text_column":args.text_column, "speaker_column":args.speaker_column, "speakers":list(c.speakers),
                # Admission limits affect which rows finish as rejects, not tensor contents.
                "admission":{"max_frames":c.max_frames, "min_frames":MIN_FRAMES}}
    if metadata_path.exists():
        if not args.resume:
            raise FileExistsError("preparation exists; use --resume or a new directory")
        if json.loads(metadata_path.read_text())["identity"] != identity:
            raise ValueError("resume inputs, feature schema or admission limits changed")
    elif manifest.exists() or rejects.exists():
        raise ValueError("manifest has no compatible preparation metadata; use a new directory")
    feature_schema = args.output/"features.json"
    if feature_schema.exists() and json.loads(feature_schema.read_text())["fingerprint"] != c.acoustic_fingerprint:
        raise ValueError("feature schema differs from other splits in this directory")
    atomic_json(feature_schema, {"fingerprint":c.acoustic_fingerprint, "fields":c.acoustic_config})
    atomic_json(metadata_path, {"identity":identity, "complete":False})
    feature_dir = args.output / args.split
    feature_dir.mkdir(exist_ok=True)
    entries, rejected = recover(manifest), recover(rejects)
    done = {r["record_key"] for r in entries+rejected}
    seen = {r["id"] for r in entries}
    for entry in entries:
        if not (args.output/entry["path"]).is_file():
            raise ValueError(f"committed feature file is missing: {entry['path']}")
    accepted_count, rejected_count = len(entries), len(rejected)
    def tasks():
        for source_index, source in enumerate(args.inputs):
            for index, row in enumerate(records(source)):
                record_key = f"{source_index}:{index}"
                if record_key not in done:
                    yield record_key, str(source), row

    workers = max(1, getattr(args, "workers", 1))
    setup = (c.to_dict(), args.split, args.text_column, args.speaker_column, str(args.output), peak, notch)
    with manifest.open("a", encoding="utf-8") as accepted_stream, rejects.open("a", encoding="utf-8") as rejected_stream:
        if workers > 1:
            # Pitch tracking dominates the cost and is single-threaded: one process per
            # core. Results come back in input order, so the journals stay deterministic.
            import multiprocessing
            pool = multiprocessing.get_context("spawn").Pool(workers, initializer=_worker_setup, initargs=setup)
            results = pool.imap(_prepare_record, tasks(), chunksize=4)
        else:
            pool = None
            _worker_setup(*setup)
            results = map(_prepare_record, tasks())
        try:
            for count, (record_key, source, identifier, entry, error) in enumerate(results, 1):
                if error is None and identifier in seen:
                    # Ids must be unique in the input (tiny_voca.manifest guarantees it).
                    error = "ValueError: duplicate id"
                if error is not None:
                    append(rejected_stream, {"record_key":record_key, "id":str(identifier), "source":source, "reason":error})
                    rejected_count += 1
                else:
                    # Journal write failures must abort, not masquerade as bad source rows.
                    append(accepted_stream, entry, sync=workers == 1 or count % 200 == 0)
                    seen.add(identifier)
                    accepted_count += 1
                if count % 1000 == 0:
                    print(json.dumps({"split":args.split, "processed":count, "accepted":accepted_count, "rejected":rejected_count}), flush=True)
        finally:
            if pool is not None:
                pool.close()
                pool.join()
    atomic_json(metadata_path, {"identity":identity, "complete":True, "accepted":accepted_count, "rejected":rejected_count})
    print(json.dumps({"accepted":accepted_count, "rejected":rejected_count, "manifest":str(manifest)}))
    if not accepted_count:
        raise SystemExit("no usable records; inspect rejected.jsonl")


if __name__ == "__main__":
    main()
