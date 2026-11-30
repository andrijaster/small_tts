"""Targets for ``train.py --voice-swap`` when every voice was recorded in ONE language only.

python scripts/home_targets.py --voices voices.pt --manifest MANIFEST/train.jsonl [...] [--table MANIFEST ...] \
    --judge-model sv_models/ecapa --output voices_home.pt --output-second voices_home_ecapa.pt

``scripts/language_vectors.py`` gives a cloned voice one centre per language from clips of that voice in other
languages. Freely licensed corpora have no such clips: a reader is recorded in one language. Here the centre of a
voice in its own language stands in every language, so that a sentence spoken once more through that voice in a
language it never recorded is pulled to the voice as its own recordings have it, by the first judge (the WavLM
x-vectors of ``voices.pt``, ``--output``) and by a second, unrelated one (ECAPA-TDNN, ``--output-second``, embedded
here from ``--clips`` recordings of each voice). Both files have the layout of ``language_vectors.py``.
"""
import argparse
import collections
import json
from pathlib import Path
import random

import soundfile as sf
import torch
from torch.nn.functional import normalize

from tiny_voca.text import LANGUAGES
from tiny_voca.voice import SecondVoiceEncoder

parser = argparse.ArgumentParser()
parser.add_argument("--voices", type=Path, required=True)
parser.add_argument("--manifest", nargs="+", type=Path, required=True, help="Manifests of the cloned voices (as given to voice_vectors.py)")
parser.add_argument("--table", nargs="*", type=Path, default=[], help="Manifests of the table voices whose clips are in the book")
parser.add_argument("--judge-model", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--output-second", type=Path, required=True)
parser.add_argument("--home", default="en", help="The language of the cloned voices: its rows are not swapped")
parser.add_argument("--clips", type=int, default=8)
parser.add_argument("--seconds", type=float, default=8.0)
parser.add_argument("--shortest", type=float, default=3.0)
parser.add_argument("--device", default="auto")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
book = torch.load(args.voices, map_location="cpu", weights_only=True)
names, vectors, owner, real = book["voices"], book["vectors"].float(), book["owner"].long(), book["reference"].bool()
index = {name: number for number, name in enumerate(names)}
V, L = len(names), len(LANGUAGES)

# First judge: the voice as its own training clips have it (what VoiceBook.centroid is), in every language.
first = normalize(torch.zeros(V, vectors.shape[1]).index_add_(0, owner[~real], vectors[~real]), dim=-1)
layout = lambda centre: {"voices": names, "languages": list(LANGUAGES), "home": args.home, "centroid": centre[:, None].expand(-1, L, -1).clone(),
                         "nuisance": torch.zeros(0, centre.shape[1]), "shifts": 0, "report": {"every_language_is_the_home_centre": True}}
torch.save(layout(first), args.output)

# Second judge: a few recordings of each voice.
paths = collections.defaultdict(list)
for group, voice_of_row in ((args.manifest, lambda d: d["id"].split("_", 2)[2].split("x")[0]), (args.table, lambda d: d["voice_id"].rsplit("_", 1)[0])):
    for path in group:
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            voice = voice_of_row(d)
            if voice in index:
                paths[index[voice]].append(d["audio"])
encoder = SecondVoiceEncoder(args.judge_model, device)
picker = random.Random(args.seed)
second = torch.zeros(V, encoder.size)
for done, (voice, listed) in enumerate(sorted(paths.items())):
    total, used = torch.zeros(encoder.size), 0
    for path in picker.sample(listed, len(listed)):
        wave, rate = sf.read(path, dtype="float32", always_2d=True)
        wave = wave.mean(1)[:int(args.seconds * rate)]
        if len(wave) < args.shortest * rate:
            continue
        total += encoder.embed(wave, rate)[0].cpu().float()
        used += 1
        if used == args.clips:
            break
    if used:
        second[voice] = normalize(total, dim=0)
    if done % 200 == 0:
        print("second judge", done, "/", len(paths), flush=True)
torch.save(layout(second), args.output_second)
missing = int((second == 0).all(-1).sum())
print("HOME_TARGETS", json.dumps({"voices": V, "with_second_centre": V - missing, "first_dim": first.shape[1], "second_dim": second.shape[1]}))
