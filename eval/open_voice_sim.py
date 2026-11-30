"""Does a table voice stay the same voice in languages it has no recordings in?

python open_voice_sim.py --manifest MANIFEST/train.jsonl --output OUT --systems NAME=VOICE ... [--models sv_models] [--model resnet]
Speaker network: speechbrain/spkrec-resnet-voxceleb (or ecapa). Every voice of the manifest gets a centre from
``--clips`` of its real recordings; other real recordings of the same voice give the ceiling. For a system
(OUT/NAME/<language>/*.wav, all read by VOICE) and each language: mean cosine similarity of the clips to the centre of
VOICE, to the centres of the other voices, and how often VOICE is the nearest of all voices.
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
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--systems", nargs="+", required=True)
parser.add_argument("--models", type=Path, default=Path("sv_models"))
parser.add_argument("--model", choices=("ecapa", "resnet"), default="resnet")
parser.add_argument("--clips", type=int, default=6)
parser.add_argument("--threads", type=int, default=8)
args = parser.parse_args()
torch.set_num_threads(args.threads)
encoder = EncoderClassifier.from_hparams(source=f"speechbrain/spkrec-{args.model}-voxceleb", savedir=str(args.models / args.model), run_opts={"device": "cpu"})


def embed(path):
    wave, rate = sf.read(str(path), dtype="float32", always_2d=True)
    wave = torch.from_numpy(wave.mean(1))[None]
    if rate != 16000:
        wave = torchaudio.functional.resample(wave, rate, 16000)
    with torch.inference_mode():
        return torch.nn.functional.normalize(encoder.encode_batch(wave).reshape(-1), dim=0)


real = collections.defaultdict(list)
for line in open(args.manifest, encoding="utf-8"):
    row = json.loads(line)
    voice = row["voice_id"].rsplit("_", 1)[0]
    if len(real[voice]) < 2 * args.clips:
        real[voice].append(row["audio"])
voices = sorted(real)
centres = torch.stack([torch.nn.functional.normalize(torch.stack([embed(p) for p in real[v][:args.clips]]).mean(0), dim=0) for v in voices])
held = {v: torch.stack([embed(p) for p in real[v][args.clips:]]) for v in voices if len(real[v]) > args.clips}
own, other, hit = [], [], []
for v, vectors in held.items():
    scores = vectors @ centres.T
    i = voices.index(v)
    own.append(float(scores[:, i].mean()))
    other.append(float((scores.sum(1) - scores[:, i]).mean() / (len(voices) - 1)))
    hit.append(float((scores.argmax(1) == i).float().mean()))
print("VOICE real", json.dumps({"voices": len(voices), "to_own": round(sum(own) / len(own), 3), "to_others": round(sum(other) / len(other), 3),
                                 "nearest_is_own": round(sum(hit) / len(hit), 3)}), flush=True)
for item in args.systems:
    name, voice = item.split("=", 1)
    i = voices.index(voice)
    for folder in sorted(p for p in (args.output / name).iterdir() if p.is_dir()):
        clips = sorted(folder.glob("*.wav"))
        if not clips:
            continue
        scores = torch.stack([embed(p) for p in clips]) @ centres.T
        # 95% interval of the mean similarity: the clips resampled with replacement 5000 times.
        draws = scores[:, i][torch.randint(len(clips), (5000, len(clips)), generator=torch.Generator().manual_seed(0))].mean(1)
        print("VOICE", name, folder.name, json.dumps({"clips": len(clips), "to_own": round(float(scores[:, i].mean()), 3),
              "to_own_ci": [round(float(torch.quantile(draws, q)), 3) for q in (0.025, 0.975)],
              "to_others": round(float((scores.sum(1) - scores[:, i]).mean() / (len(voices) - 1)), 3),
              "nearest_is_own": round(float((scores.argmax(1) == i).float().mean()), 3)}), flush=True)
print("VOICE_DONE")
