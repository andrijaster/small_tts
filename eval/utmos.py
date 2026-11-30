"""Predicted naturalness (UTMOS22 strong learner, MIT) of generated clips and of recordings.

python utmos.py --repo SpeechMOS --systems NAME=DIR [NAME=DIR ...] [--against NAME] --output rows.json \
    [--real MANIFEST --native "en=ljspeech_f1 de=thorsten_m1"]

DIR holds <language>/<id>.wav. The repository is tarepan/SpeechMOS (tag v1.2.0), cloned beforehand; its weights are
fetched once into the torch hub cache. The predictor was trained on English listening tests: across languages its
level is not comparable, differences between systems on the same sentences of one language are what it is used for.
Prints the mean per language and the mean of the language means with a 95 % bootstrap interval over sentences, and
with --against the paired difference on the sentences both systems have. --real adds recordings of the named voices.
"""
import argparse
import collections
import json
import random
from pathlib import Path

import soundfile as sf
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--systems", nargs="+", required=True, help="NAME=DIR")
parser.add_argument("--against")
parser.add_argument("--real", type=Path, help="Manifest (jsonl with audio and voice_id)")
parser.add_argument("--native", default="", help="lang=voice pairs whose recordings are scored as the system 'real'")
parser.add_argument("--per", type=int, default=100, help="Recordings per voice")
parser.add_argument("--limit", type=int, default=0, help="Clips per language of a system (0: all)")
parser.add_argument("--threads", type=int, default=16)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
torch.set_num_threads(args.threads)
model = torch.hub.load(str(args.repo), "utmos22_strong", source="local", trust_repo=True)


def score(path):
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    with torch.inference_mode():
        return float(model(torch.from_numpy(wave.mean(1))[None], rate))


rows = json.loads(args.output.read_text())["rows"] if args.output.exists() else []
done = {(r["system"], r["lang"], r["id"]) for r in rows}
for item in args.systems:
    name, folder = item.split("=", 1)
    count = 0
    for language in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
        for path in sorted(language.glob("*.wav"))[:args.limit or None]:
            if (name, language.name, path.stem) not in done:
                rows.append({"system": name, "lang": language.name, "id": path.stem, "score": round(score(path), 4)})
                count += 1
    print("UTMOS_READ", name, count, flush=True)
    args.output.write_text(json.dumps({"rows": rows}))
if args.real and not any(r["system"] == "real" for r in rows):
    wanted = dict(pair.split("=") for pair in args.native.split())
    found = collections.defaultdict(list)
    for line in open(args.real, encoding="utf-8"):
        d = json.loads(line)
        voice, language = d["voice_id"].rsplit("_", 1)          # the manifest names a voice as <voice>_<language>
        if wanted.get(language) == voice:
            found[language].append(d)
    for language, clips in sorted(found.items()):
        random.Random(0).shuffle(clips)
        for k, d in enumerate(clips[:args.per]):
            rows.append({"system": "real", "lang": language, "id": f"real_{k:03d}", "score": round(score(d["audio"]), 4)})
    print("UTMOS_READ real", sum(r["system"] == "real" for r in rows), flush=True)
    args.output.write_text(json.dumps({"rows": rows}))

table = collections.defaultdict(dict)                    # system -> (lang, id) -> score
for r in rows:
    table[r["system"]][r["lang"], r["id"]] = r["score"]


def summary(values, other=None, resamples=5000):
    """Mean of the language means of ``values`` (minus those of ``other`` on the common sentences), with an interval."""
    keys = sorted(k for k in values if other is None or k in other)
    by = collections.defaultdict(list)
    for k in keys:
        by[k[0]].append(values[k] - (other[k] if other else 0.0))
    mean = lambda lists: sum(sum(v) / len(v) for v in lists) / len(lists)
    rng = random.Random(7)
    draws = sorted(mean([rng.choices(v, k=len(v)) for v in by.values()]) for _ in range(resamples))
    return {"mean": round(mean(list(by.values())), 3), "ci": [round(draws[int(0.025 * resamples)], 3), round(draws[int(0.975 * resamples)], 3)],
            "langs": {language: round(sum(v) / len(v), 3) for language, v in sorted(by.items())}, "clips": len(keys)}


for name, values in table.items():
    print("UTMOS", name, json.dumps(summary(values)), flush=True)
    if args.against and name not in (args.against, "real") and args.against in table:
        print("UTMOS_GAP", name, "minus", args.against, json.dumps(summary(values, table[args.against])), flush=True)
print("UTMOS_DONE", args.output)
