"""Is the pitch level of a cloned voice the speaker's? Median pitch of every clone against the median pitch of the
speaker's own recording, in semitones, per system and language.

python clone_pitch.py --set clone_set.jsonl --output out_clone --systems ours_run8cf xtts_v2 omnivoice [--workers 16]
Uses the first sentence of every speaker and language. Writes OUT/pitch.json.
"""
import argparse
import collections
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np


def median(path):
    """Median pitch of a recording in semitones above 100 Hz (None when hardly anything is voiced)."""
    wave, rate = librosa.load(path, sr=16000)
    f0, voiced, _ = librosa.pyin(wave, fmin=50, fmax=600, sr=rate, frame_length=1024, hop_length=256)
    f0 = f0[voiced & ~np.isnan(f0)]
    return float(12 * np.log2(np.median(f0) / 100)) if len(f0) >= 20 else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--systems", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    rows = [row for row in map(json.loads, open(args.set, encoding="utf-8")) if row["id"].endswith("_0")]
    truth = {row["speaker"]: row["truth"] for row in rows}
    jobs = [("real", speaker, "-", path) for speaker, path in truth.items()]
    jobs += [("reference", row["speaker"], "-", row["ref"]) for row in rows if row["lang"] == "en"]
    jobs += [(system, row["speaker"], row["lang"], str(args.output / system / row["lang"] / f"{row['id']}.wav")) for system in args.systems for row in rows
             if (args.output / system / row["lang"] / f"{row['id']}.wav").exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        values = list(pool.map(median, [job[3] for job in jobs], chunksize=4))
    real = {speaker: value for (system, speaker, _, _), value in zip(jobs, values) if system == "real"}
    table = collections.defaultdict(list)
    for (system, speaker, language, _), value in zip(jobs, values):
        if system != "real" and value is not None and real.get(speaker) is not None:
            table[(system, language)].append(value - real[speaker])
    result = {}
    for (system, language), differences in table.items():
        d = np.array(differences)
        result.setdefault(system, {})[language] = {"clips": len(d), "mean_abs_semitones": round(float(np.abs(d).mean()), 2), "mean_semitones": round(float(d.mean()), 2),
                                                   "within_2_semitones": round(float((np.abs(d) <= 2).mean()), 3)}
        print("PITCH", system, language, json.dumps(result[system][language]), flush=True)
    (args.output / "pitch.json").write_text(json.dumps(result, indent=1) + "\n")
    print("PITCH_DONE")
