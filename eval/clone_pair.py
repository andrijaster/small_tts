"""Two cloning runs on the same test, speaker similarity paired by reader.

python clone_pair.py --set clone_set.jsonl --systems NAME=DIR NAME=DIR --against NAME [--model resnet]
Every clip (DIR/<language>/<id>.wav) is compared with recording "b" of its reader, as in score_clone_sv.py. Per
reader the mean over the clips in the reader's own language (English) and in the other languages; the readers are
resampled with replacement, the same draw for both systems, so the difference SYSTEM - AGAINST comes with an interval.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier

parser = argparse.ArgumentParser()
parser.add_argument("--set", type=Path, required=True)
parser.add_argument("--systems", nargs="+", required=True)
parser.add_argument("--against", required=True)
parser.add_argument("--models", type=Path, default=Path("sv_models"))
parser.add_argument("--model", choices=("ecapa", "resnet"), default="resnet")
parser.add_argument("--own", default="en", help="The language the readers were recorded in")
parser.add_argument("--resamples", type=int, default=5000)
parser.add_argument("--threads", type=int, default=8)
args = parser.parse_args()
torch.set_num_threads(args.threads)
encoder = EncoderClassifier.from_hparams(source=f"speechbrain/spkrec-{args.model}-voxceleb", savedir=str(args.models / args.model), run_opts={"device": "cpu"})


def embed(path):
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = torch.from_numpy(wave.mean(1))[None]
    if rate != 16000:
        wave = torchaudio.functional.resample(wave, rate, 16000)
    with torch.inference_mode():
        return torch.nn.functional.normalize(encoder.encode_batch(wave).reshape(-1), dim=0)


rows = [json.loads(line) for line in open(args.set, encoding="utf-8")]
speakers = list(dict.fromkeys(row["speaker"] for row in rows))
truth = {row["speaker"]: embed(row["truth"]) for row in rows[::-1]}
folders = dict(item.split("=", 1) for item in args.systems)
table = {}                                                    # system -> group -> [per reader mean]
for name, folder in folders.items():
    sums = {group: {s: [] for s in speakers} for group in ("own", "other")}
    for row in rows:
        path = Path(folder) / row["lang"] / f"{row['id']}.wav"
        if path.exists():
            sums["own" if row["lang"] == args.own else "other"][row["speaker"]].append(float(truth[row["speaker"]] @ embed(path)))
    table[name] = {group: np.array([np.mean(v[s]) if v[s] else np.nan for s in speakers]) for group, v in sums.items()}
    print("PAIR_READ", name, {group: round(float(np.nanmean(v)), 4) for group, v in table[name].items()}, flush=True)
rng = np.random.default_rng(0)
draws = rng.integers(0, len(speakers), (args.resamples, len(speakers)))
for name in folders:
    if name == args.against:
        continue
    for group in ("own", "other"):
        gap = table[name][group] - table[args.against][group]
        low, high = np.percentile(np.nanmean(gap[draws], axis=1), [2.5, 97.5])
        print("PAIR", args.model, f"{name} minus {args.against}", group,
              json.dumps({"gap": round(float(np.nanmean(gap)), 4), "ci": [round(float(low), 4), round(float(high), 4)], "readers": int(np.isfinite(gap).sum())}), flush=True)
print("PAIR_DONE")
