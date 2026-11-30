"""How noisy the clips of the cloning test are, without a reference signal.

python noise_measure.py --set clone_set.jsonl --systems NAME=FOLDER ... [--languages sr en]
Per system (FOLDER/<lang>/<id>.wav) and for the real recordings of the speakers ("truth" of the set):
- floor_db: level of the quietest frames (5th percentile of the frame level) below the loud ones (95th percentile);
- harmonic_db: harmonics-to-noise ratio of the voiced frames, 10 log10(r / (1 - r)) with r the highest normalised
  autocorrelation at a lag of 60-400 Hz (median over the frames with r > 0.45 among the louder half);
- above_6k_db: energy above 6 kHz below the whole energy, in the louder half of the frames.
Prints one NOISE line per system with the means over the clips.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

parser = argparse.ArgumentParser()
parser.add_argument("--set", type=Path, required=True)
parser.add_argument("--systems", nargs="+", required=True)
parser.add_argument("--languages", nargs="*", default=[])
args = parser.parse_args()


def measure(path):
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = wave.mean(1)
    size, hop = int(0.04 * rate), int(0.01 * rate)
    if len(wave) < 4 * size:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(wave, size)[::hop]
    level = 10 * np.log10((frames ** 2).mean(1) + 1e-12)
    floor = np.percentile(level, 95) - np.percentile(level, 5)
    loud = frames[level >= np.median(level)]
    loud = loud - loud.mean(1, keepdims=True)
    spectrum = np.abs(np.fft.rfft(loud * np.hanning(size), n=2 * size)) ** 2
    correlation = np.fft.irfft(np.abs(np.fft.rfft(loud, n=2 * size)) ** 2)[:, :size]
    window = np.correlate(np.ones(size), np.ones(size), "full")[size - 1:]                  # samples that overlap at each lag
    correlation = correlation / window / (correlation[:, :1] / size + 1e-12)
    r = correlation[:, rate // 400:rate // 60].max(1)
    voiced = r[r > 0.45].clip(max=0.9999)
    harmonic = float(np.median(10 * np.log10(voiced / (1 - voiced)))) if len(voiced) >= 5 else np.nan
    edge = int(6000 / (rate / 2) * (spectrum.shape[1] - 1))
    above = float(10 * np.log10(spectrum.sum() / (spectrum[:, edge:].sum() + 1e-12)))
    return floor, harmonic, above


rows = [json.loads(line) for line in open(args.set, encoding="utf-8")]
rows = [row for row in rows if not args.languages or row["lang"] in args.languages]


def report(name, paths):
    found = [m for m in (measure(p) for p in paths if Path(p).exists()) if m is not None]
    if found:
        values = np.nanmean(np.array(found, dtype=np.float64), 0)
        print("NOISE", name, json.dumps({"clips": len(found), "floor_db": round(float(values[0]), 1), "harmonic_db": round(float(values[1]), 2),
                                         "above_6k_db": round(float(values[2]), 1)}), flush=True)


report("real", sorted({row["truth"] for row in rows} | {row["ref"] for row in rows}))
for system in args.systems:
    name, folder = system.split("=", 1)
    by = {}
    for row in rows:
        by.setdefault(row["lang"], []).append(str(Path(folder) / row["lang"] / f"{row['id']}.wav"))
    report(name, [p for paths in by.values() for p in paths])
    for language, paths in by.items():
        if language in ("sr", "en"):
            report(f"{name}/{language}", paths)
print("NOISE_DONE")
