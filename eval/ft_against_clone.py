"""Fine-tuned voices and zero-shot cloning on one scale: the same speakers, the same truth, the same speaker network.

python ft_against_clone.py --manifest ft_voice/manifest/test.jsonl --set clone_set.jsonl --output rows_resnet.json \
    --voices transfer=ft_voice/out_RUN_tr1.0 plain=ft_voice/out_RUN --cloned ours=OUT/ours_NAME xtts=OUT/xtts_v2 [--model resnet]

Truth of a speaker: the mean embedding of the speaker's test recordings of the fine-tuning manifest (not used in
fine-tuning). Fine-tuned clips: DIR/glas_<speaker>_<minutes>min_<language>_<k>.wav. Cloned clips: DIR/<language>/<id>.wav
for the rows of the cloning set whose speaker is one of the fine-tuned speakers. Ceiling ("real"): every test
recording against the mean of the speaker's other test recordings. Writes one row per clip, so that intervals can be
drawn over speakers afterwards.
"""
import argparse
import collections
import json
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier

parser = argparse.ArgumentParser()
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--set", type=Path, required=True)
parser.add_argument("--voices", nargs="*", default=[], help="NAME=DIR of fine-tuned voices")
parser.add_argument("--cloned", nargs="*", default=[], help="NAME=DIR of a cloning system's clips")
parser.add_argument("--models", type=Path, default=Path("sv_models"))
parser.add_argument("--model", choices=("ecapa", "resnet"), default="resnet")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
torch.set_num_threads(16)
encoder = EncoderClassifier.from_hparams(source=f"speechbrain/spkrec-{args.model}-voxceleb", savedir=str(args.models / args.model), run_opts={"device": "cpu"})
unit = torch.nn.functional.normalize


def embed(path):
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = torch.from_numpy(wave.mean(1))[None]
    if rate != 16000:
        wave = torchaudio.functional.resample(wave, rate, 16000)
    with torch.inference_mode():
        return unit(encoder.encode_batch(wave).reshape(-1), dim=0)    # ECAPA gives [1, 1, D], ResNet [1, D]


real = collections.defaultdict(list)
for line in open(args.manifest, encoding="utf-8"):
    d = json.loads(line)
    real[d["voice_id"].split("_")[0]].append(embed(d["audio"]))
speakers = sorted(real)
index = {s: i for i, s in enumerate(speakers)}
truth = torch.stack([unit(torch.stack(real[s]).mean(0), dim=0) for s in speakers])
rows = []


def add(system, amount, speaker, language, vector, centres=truth):
    scores = centres @ vector
    i = index[speaker]
    rows.append({"system": system, "amount": amount, "speaker": speaker, "lang": language, "own": round(float(scores[i]), 4),
                 "other": round(float((scores.sum() - scores[i]) / (len(speakers) - 1)), 4), "nearest": int(int(scores.argmax()) == i)})


for s in speakers:
    for k, vector in enumerate(real[s]):
        centres = truth.clone()
        centres[index[s]] = unit(torch.stack(real[s][:k] + real[s][k + 1:]).mean(0), dim=0)
        add("real", "", s, "en", vector, centres)
print("AGAINST real", len(rows), flush=True)
for item in args.voices:
    name, folder = item.split("=", 1)
    count = len(rows)
    for path in sorted(Path(folder).glob("glas_*_*min_*_*.wav")):
        _, speaker, minutes, language, _ = path.stem.split("_")
        add(name, minutes, speaker, language, embed(path))
    print("AGAINST", name, len(rows) - count, flush=True)
tests = [json.loads(line) for line in open(args.set, encoding="utf-8")]
for item in args.cloned:
    name, folder = item.split("=", 1)
    count = len(rows)
    for row in tests:
        path = Path(folder) / row["lang"] / f"{row['id']}.wav"
        if "g" + row["speaker"] in index and path.exists():
            add(name, "", "g" + row["speaker"], row["lang"], embed(path))
    print("AGAINST", name, len(rows) - count, flush=True)
args.output.write_text(json.dumps({"model": args.model, "speakers": speakers, "rows": rows}))
print("AGAINST_DONE", args.output, len(rows))
