"""Speaker similarity of the cloning test with a model none of the systems was trained with.

python score_clone_sv.py --set clone_set.jsonl --output OUT --systems NAME ...
Embeddings: ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb). Per system and language: cosine similarity of every
cloned clip with recording "b" of its speaker (never given to the system), with the "b" recordings of the other
speakers, and how often the own speaker is the nearest. Ceiling: recording "a" against "b" of the same speaker.
Writes OUT/similarity.json. ``--model resnet``: a third network (speechbrain/spkrec-resnet-voxceleb), for systems
that had ECAPA as a judge in training; writes OUT/similarity_resnet.json.
"""
import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier

parser = argparse.ArgumentParser()
parser.add_argument("--set", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--systems", nargs="*", default=[])
parser.add_argument("--models", type=Path, default=Path("sv_models"))
parser.add_argument("--threads", type=int, default=8)
parser.add_argument("--model", choices=("ecapa", "resnet"), default="ecapa")
args = parser.parse_args()
torch.set_num_threads(args.threads)
encoder = EncoderClassifier.from_hparams(source=f"speechbrain/spkrec-{args.model}-voxceleb", savedir=str(args.models / args.model), run_opts={"device": "cpu"})


def embed(path):
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = torch.from_numpy(wave.mean(1))[None]
    if rate != 16000:
        wave = torchaudio.functional.resample(wave, rate, 16000)
    with torch.inference_mode():
        return torch.nn.functional.normalize(encoder.encode_batch(wave).reshape(-1), dim=0)    # ECAPA gives [1, 1, D], ResNet [1, D]


rows = [json.loads(line) for line in open(args.set, encoding="utf-8")]
speakers = list(dict.fromkeys(row["speaker"] for row in rows))
first = {row["speaker"]: row for row in reversed(rows)}
truth = torch.stack([embed(first[s]["truth"]) for s in speakers])
given = torch.stack([embed(first[s]["ref"]) for s in speakers])
eye = torch.eye(len(speakers), dtype=torch.bool)
real = given @ truth.T
file = args.output / ("similarity.json" if args.model == "ecapa" else f"similarity_{args.model}.json")
report = json.loads(file.read_text()) if file.exists() else {}
report["real"] = {"speakers": len(speakers), "same_speaker": round(float(real[eye].mean()), 4), "other_speaker": round(float(real[~eye].mean()), 4),
                  "nearest_is_own": round(float((real.argmax(1) == torch.arange(len(speakers))).float().mean()), 4)}
print("SIM real", json.dumps(report["real"]), flush=True)
index = {s: i for i, s in enumerate(speakers)}
for system in args.systems:
    report[system] = {}
    for language in dict.fromkeys(row["lang"] for row in rows):
        own, other, per = [], [], {}
        for row in rows:
            path = args.output / system / language / f"{row['id']}.wav"
            if row["lang"] != language or not path.exists():
                continue
            scores = truth @ embed(path)
            i = index[row["speaker"]]
            own.append(float(scores[i]))
            other.append(float((scores.sum() - scores[i]) / (len(speakers) - 1)))
            per.setdefault(i, []).append(scores)
        if not own:
            continue
        nearest = [int(torch.stack(v).mean(0).argmax()) == i for i, v in per.items()]
        report[system][language] = {"clips": len(own), "to_own_speaker": round(sum(own) / len(own), 4), "to_other_speakers": round(sum(other) / len(other), 4),
                                    "nearest_is_own": round(sum(nearest) / len(nearest), 4)}
        print("SIM", system, language, json.dumps(report[system][language]), flush=True)
    file.write_text(json.dumps(report, indent=1) + "\n")
print("SIM_DONE")
