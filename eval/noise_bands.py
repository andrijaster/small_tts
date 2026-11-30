"""Where in the spectrum the clips carry their energy: is the noise in the training clips or made by the model?

python noise_bands.py [--meta NAME=FILE.jsonl ...] [--set clone_set.jsonl --systems NAME=FOLDER ...] [--clips 300]
Per group (a metadata file with "path" and "lang", or FOLDER/<lang>/<id>.wav of the cloning test) and language: the
energy of each band below the whole energy, in the louder half of the 40 ms frames, mean over the clips, in dB.
A larger number is a quieter band. Prints one BANDS line per group and language.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf

EDGES = (0, 2000, 4000, 6000, 8000, 12000)
parser = argparse.ArgumentParser()
parser.add_argument("--meta", nargs="*", default=[])
parser.add_argument("--set", type=Path)
parser.add_argument("--systems", nargs="*", default=[])
parser.add_argument("--clips", type=int, default=300)
parser.add_argument("--shortest", type=float, default=1.5)
args = parser.parse_args()


def measure(path):
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = wave.mean(1)
    size, hop = int(0.04 * rate), int(0.01 * rate)
    if len(wave) < 4 * size or rate < 2 * EDGES[-1]:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(wave, size)[::hop]
    level = 10 * np.log10((frames ** 2).mean(1) + 1e-12)
    loud = frames[level >= np.median(level)]
    loud = loud - loud.mean(1, keepdims=True)
    spectrum = (np.abs(np.fft.rfft(loud * np.hanning(size), n=2 * size)) ** 2).sum(0)
    bins = [int(edge / (rate / 2) * (len(spectrum) - 1)) for edge in EDGES]
    return [10 * np.log10(spectrum.sum() / (spectrum[a:b].sum() + 1e-12)) for a, b in zip(bins[:-1], bins[1:])]


def report(name, paths):
    found = [m for m in (measure(p) for p in paths if Path(p).exists()) if m is not None]
    if found:
        values = np.mean(np.array(found, dtype=np.float64), 0)
        print("BANDS", name, json.dumps({"clips": len(found), **{f"{a // 1000}-{b // 1000}k": round(float(v), 1) for a, b, v in zip(EDGES[:-1], EDGES[1:], values)}}), flush=True)


random.seed(0)
for group in args.meta:
    name, file = group.split("=", 1)
    by = {}
    for line in open(file, encoding="utf-8"):
        row = json.loads(line)
        if row.get("dur", args.shortest) >= args.shortest:
            by.setdefault(row.get("lang", "?"), []).append(row["path"])
    for language, paths in sorted(by.items()):
        report(f"{name}/{language}", random.sample(paths, min(args.clips, len(paths))))
if args.set:
    rows = [json.loads(line) for line in open(args.set, encoding="utf-8")]
    report("real", sorted({row["truth"] for row in rows} | {row["ref"] for row in rows}))
    for system in args.systems:
        name, folder = system.split("=", 1)
        by = {}
        for row in rows:
            by.setdefault(row["lang"], []).append(str(Path(folder) / row["lang"] / f"{row['id']}.wav"))
        for language, paths in by.items():
            report(f"{name}/{language}", paths)
print("BANDS_DONE")
