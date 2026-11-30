"""Cloning runs on the same test: how much nearer a clip is to its own reader than to the other readers.

python clone_margin.py --set clone_set.jsonl --systems NAME=DIR NAME=DIR ... --against NAME [--model resnet]
Every clip (DIR/<language>/<id>.wav) is compared with recording "b" of its reader and with recording "b" of every
other reader of the test. Per reader, in the reader's own language (English) and in the other languages: similarity
to the own reader, mean similarity to the other readers, their difference (the margin), the share of clips whose
own reader is the nearest of all, and the same share with the clips of a reader in one language taken together
(their similarities averaged before the nearest reader is picked, as score_clone_sv.py counts it). The readers are resampled with replacement, the same draw for every system, so
every value, every difference SYSTEM - AGAINST and the difference between the other languages and the own language
inside a system come with an interval.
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
place = {speaker: number for number, speaker in enumerate(speakers)}
sample = {row["speaker"]: row["truth"] for row in rows[::-1]}     # the first row of a reader names its recording
truth = torch.stack([embed(sample[speaker]) for speaker in speakers])
folders = dict(item.split("=", 1) for item in args.systems)
MEASURES, GROUPS = ("own_reader", "other_readers", "margin", "nearest", "nearest_reader"), ("own", "other")
table = {}                                                    # system -> group -> measure -> [per reader mean]
for name, folder in folders.items():
    sums = {group: {measure: [[] for _ in speakers] for measure in MEASURES} for group in GROUPS}
    together = {}                                             # (reader, language) -> similarities of its clips to all readers
    for row in rows:
        path = Path(folder) / row["lang"] / f"{row['id']}.wav"
        if not path.exists():
            continue
        near, me = truth @ embed(path), place[row["speaker"]]
        others = float((near.sum() - near[me]) / (len(speakers) - 1))
        group = sums["own" if row["lang"] == args.own else "other"]
        for measure, value in zip(MEASURES, (float(near[me]), others, float(near[me]) - others, float(int(near.argmax()) == me))):
            group[measure][me].append(value)
        together.setdefault((me, row["lang"]), []).append(near)
    for (me, language), clips in together.items():
        sums["own" if language == args.own else "other"]["nearest_reader"][me].append(float(int(torch.stack(clips).mean(0).argmax()) == me))
    table[name] = {group: {measure: np.array([np.mean(v) if v else np.nan for v in per]) for measure, per in sums[group].items()} for group in GROUPS}
    print("MARGIN_READ", name, json.dumps({group: {m: round(float(np.nanmean(v)), 4) for m, v in table[name][group].items()} for group in GROUPS}), flush=True)
rng = np.random.default_rng(0)
draws = rng.integers(0, len(speakers), (args.resamples, len(speakers)))


def interval(values):
    low, high = np.percentile(np.nanmean(values[draws], axis=1), [2.5, 97.5])
    return {"mean": round(float(np.nanmean(values)), 4), "ci": [round(float(low), 4), round(float(high), 4)]}


for name in folders:
    for measure in MEASURES:
        print("MARGIN", args.model, name, measure, json.dumps({
            **{group: interval(table[name][group][measure]) for group in GROUPS},
            "other_minus_own": interval(table[name]["other"][measure] - table[name]["own"][measure]),
            **({} if name == args.against else {f"{group}_minus_{args.against}": interval(table[name][group][measure] - table[args.against][group][measure]) for group in GROUPS})}), flush=True)
print("MARGIN_DONE")
