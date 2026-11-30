"""Is a voice the same voice in every language? Recordings of the voice against what a model says with it.

python voice_across_languages.py --systems NAME=DIR ... [--annotations ANN/train.jsonl --voices NAME=VOICE ...]
    [--anchor sr] [--model resnet] [--models sv_models] [--clips 100]

For a voice with clips in several languages (DIR/<language>/*.wav, all one voice) the clips of the anchor language
are split in two halves: the first gives the centre of the voice, the second the similarity "in the same language".
The clips of every other language are compared with that centre. The same is done with the recordings of the voice
(``--annotations``: conditions <voice>_<language>; NAME=VOICE says which voice a system speaks with), so that the two
can be read side by side: how far the recordings of one voice drift from language to language, and how far the model
does. The similarity to the centre of the OTHER systems (voices) is printed too. Speaker networks:
speechbrain/spkrec-resnet-voxceleb or -ecapa-voxceleb; neither takes part in any training of the "same voice" loss,
whose judge is a WavLM x-vector. Intervals: clips resampled 2 000 times.
"""
import argparse
import collections
import json
from pathlib import Path
import random

import numpy as np
import soundfile as sf
import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier

parser = argparse.ArgumentParser()
parser.add_argument("--systems", nargs="+", required=True)
parser.add_argument("--annotations", type=Path)
parser.add_argument("--voices", nargs="*", default=[])
parser.add_argument("--anchor", default="sr")
parser.add_argument("--models", type=Path, default=Path("sv_models"))
parser.add_argument("--model", choices=("ecapa", "resnet"), default="resnet")
parser.add_argument("--clips", type=int, default=100)
parser.add_argument("--seconds", type=float, default=10.0)
parser.add_argument("--threads", type=int, default=8)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
torch.set_num_threads(args.threads)
encoder = EncoderClassifier.from_hparams(source=f"speechbrain/spkrec-{args.model}-voxceleb", savedir=str(args.models / args.model), run_opts={"device": "cpu"})
picker = random.Random(args.seed)
rng = np.random.default_rng(args.seed)


def embed(wave, rate):
    wave = torch.as_tensor(wave, dtype=torch.float32)[:int(args.seconds * rate)][None]
    if rate != 16000:
        wave = torchaudio.functional.resample(wave, rate, 16000)
    with torch.inference_mode():
        return torch.nn.functional.normalize(encoder.encode_batch(wave).reshape(-1), dim=0)


def interval(values):
    values = np.asarray(values)
    draws = values[rng.integers(0, len(values), (2000, len(values)))].mean(1)
    return [round(float(np.percentile(draws, q)), 3) for q in (2.5, 97.5)]


sets = {}                                             # name -> language -> [embedding]
for item in args.systems:
    name, folder = item.split("=", 1)
    sets[name] = {}
    for language in sorted(p.name for p in Path(folder).iterdir() if p.is_dir()):
        files = sorted((Path(folder) / language).glob("*.wav"))
        files = picker.sample(files, min(args.clips, len(files)))
        loaded = [sf.read(f, dtype="float32", always_2d=True) for f in files]
        sets[name][language] = torch.stack([embed(wave.mean(1), rate) for wave, rate in loaded])
    print("READ", name, {language: len(v) for language, v in sets[name].items()}, flush=True)
if args.annotations:
    metadata = json.loads((args.annotations.parent / "annotations.json").read_text())
    rate = int(metadata.get("sample_rate", 24000))
    rows = collections.defaultdict(list)
    for line in open(args.annotations, encoding="utf-8"):
        row = json.loads(line)
        if row["frames"] * 256 >= 2 * rate:
            rows[row["speaker"]].append(row["path"])
    for item in args.voices:
        name, voice = item.split("=", 1)
        sets[f"recordings_{name}"] = {}
        for condition, paths in sorted(rows.items()):
            if condition.rsplit("_", 1)[0] != voice:
                continue
            chosen = picker.sample(paths, min(args.clips, len(paths)))
            waves = [torch.load(Path(metadata["acoustic_root"]) / path, map_location="cpu", weights_only=True)["wave"].float() for path in chosen]
            sets[f"recordings_{name}"][condition.rsplit("_", 1)[1]] = torch.stack([embed(wave, rate) for wave in waves])
        print("READ", f"recordings_{name}", {language: len(v) for language, v in sets[f"recordings_{name}"].items()}, flush=True)
centres, held = {}, {}
for name, languages in sets.items():
    home = languages[args.anchor]
    half = len(home) // 2
    centres[name] = torch.nn.functional.normalize(home[:half].mean(0), dim=0)
    held[name] = home[half:]
for name, languages in sets.items():
    line = {}
    for language, vectors in languages.items():
        own = (held[name] if language == args.anchor else vectors) @ centres[name]
        line[language] = {"to_anchor": round(float(own.mean()), 3), "ci": interval(own.numpy())}
        others = [float(((held[name] if language == args.anchor else vectors) @ centres[other]).mean()) for other in centres
                  if other != name and other.startswith("recordings_") == name.startswith("recordings_")]
        if others:
            line[language]["to_other_voice"] = round(float(np.mean(others)), 3)
    foreign = [v["to_anchor"] for language, v in line.items() if language != args.anchor]
    line["other_languages_mean"] = round(float(np.mean(foreign)), 3) if foreign else None
    print("ACROSS", args.model, name, json.dumps(line), flush=True)
print("ACROSS_DONE")
