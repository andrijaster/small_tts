"""Readers of a corpus without reader labels (FLEURS-R gives only the gender): clips grouped by voice.

python open_readers.py --meta META.jsonl [...] --output READERS.jsonl [--models sv_models] [--threshold 0.5]
Every clip of the ``meta.jsonl`` rows (``open_meta.py``) gets an ECAPA-TDNN embedding (speechbrain/spkrec-ecapa-voxceleb).
Within one voice label and language (``fleurs_r_f`` + ``sr``) the clips are joined by average-linkage clustering
on cosine distance, cut at ``1 - threshold``. Output: the input rows with ``voice`` replaced by
``<voice><number>`` (``fleurs_r_f03``; numbered from the reader with the most audio) and ``reader_clips`` added.
Prints, per language, the number of readers and the hours of the largest ones, and how the count moves with the cut.
"""
import argparse
import collections
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy.cluster.hierarchy import fcluster, linkage
from speechbrain.inference.speaker import EncoderClassifier

parser = argparse.ArgumentParser()
parser.add_argument("--meta", nargs="+", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--models", type=Path, default=Path("sv_models"))
parser.add_argument("--threshold", type=float, default=0.5)
parser.add_argument("--seconds", type=float, default=8.0, help="Only this much of the start of a clip is embedded")
parser.add_argument("--threads", type=int, default=8)
args = parser.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"
encoder = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(args.models / "ecapa"), run_opts={"device": device})
rows = [json.loads(line) for path in args.meta for line in open(path, encoding="utf-8")]


def wave(row):
    samples, rate = sf.read(row["path"], dtype="float32", always_2d=True, frames=int(args.seconds * row["rate"]))
    return torchaudio.functional.resample(torch.from_numpy(samples.mean(1))[None], rate, 16000)


vectors = []
with ThreadPoolExecutor(args.threads) as pool, torch.inference_mode():
    for k, samples in enumerate(pool.map(wave, rows)):
        vectors.append(torch.nn.functional.normalize(encoder.encode_batch(samples.to(device)).reshape(-1), dim=0).cpu().numpy())
        if (k + 1) % 2000 == 0:
            print("EMBEDDED", k + 1, len(rows), flush=True)
vectors = np.stack(vectors)
groups = collections.defaultdict(list)
for k, row in enumerate(rows):
    groups[row["lang"], row["voice"]].append(k)
report = collections.defaultdict(list)
for (language, voice), members in sorted(groups.items()):
    tree = linkage(vectors[members], method="average", metric="cosine") if len(members) > 1 else None
    counts = {}
    for cut in (0.4, 0.5, 0.6):
        labels = fcluster(tree, 1 - cut, criterion="distance") if tree is not None else np.ones(1, dtype=int)
        sizes = collections.Counter(labels.tolist())
        counts[cut] = {"readers": len(sizes), "with_20_clips": sum(1 for n in sizes.values() if n >= 20)}
    labels = fcluster(tree, 1 - args.threshold, criterion="distance") if tree is not None else np.ones(1, dtype=int)
    seconds, clips = collections.Counter(), collections.Counter()
    for k, label in zip(members, labels.tolist()):
        seconds[label] += rows[k]["dur"]
        clips[label] += 1
    order = {label: n + 1 for n, (label, _) in enumerate(seconds.most_common())}
    for k, label in zip(members, labels.tolist()):
        rows[k]["voice"] = f"{voice}{order[label]:02d}"
        rows[k]["reader_clips"] = clips[label]
    # How tight the groups are: mean similarity of a clip to its own reader's centre and to the nearest other centre.
    centres = {label: vectors[[k for k, l in zip(members, labels.tolist()) if l == label]].mean(0) for label in seconds}
    names = list(centres)
    matrix = np.stack([centres[n] / np.linalg.norm(centres[n]) for n in names])
    scores = vectors[members] @ matrix.T
    own = np.array([names.index(l) for l in labels.tolist()])
    inside = float(scores[np.arange(len(members)), own].mean())
    scores[np.arange(len(members)), own] = -1
    outside = float(scores.max(1).mean()) if len(names) > 1 else float("nan")
    print("READERS", language, voice, json.dumps({"clips": len(members), "by_cut": counts, "to_own_centre": round(inside, 3), "to_nearest_other": round(outside, 3),
                                                  "largest_hours": [round(v / 3600, 2) for _, v in seconds.most_common(8)],
                                                  "largest_clips": [clips[l] for l, _ in seconds.most_common(8)]}), flush=True)
with open(args.output, "w", encoding="utf-8") as out:
    for row in rows:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
print("OPEN_READERS_DONE", args.output)
