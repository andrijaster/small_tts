"""Manifest for fine-tuning single voices: all recordings of a few speakers in one language.

python scripts/speaker_manifest.py --meta META.jsonl --output MANIFEST [--test 12] [--validation 4]
``meta`` rows: speaker, path, text, dur, lang. Conditions are named ``g<speaker>_<lang>``. Per speaker the clips
are split by a hash of the text: --test held out for measuring the voice, --validation, the rest for training.
"""
import argparse, collections, hashlib, json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--meta", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--test", type=int, default=12)
parser.add_argument("--validation", type=int, default=4)
args = parser.parse_args()
by = collections.defaultdict(list)
for line in open(args.meta, encoding="utf-8"):
    d = json.loads(line)
    by[(d["speaker"], d["lang"])].append(d)
splits = collections.defaultdict(list)
for (speaker, lang), rows in sorted(by.items()):
    rows = sorted(rows, key=lambda d: hashlib.sha256(d["text"].encode()).hexdigest())
    long_enough = [d for d in rows if d["dur"] >= 4.0]            # the voice is measured on clips of four seconds or more
    test = {d["path"] for d in long_enough[:args.test]}
    rest = [d for d in rows if d["path"] not in test]
    for k, d in enumerate([d for d in rows if d["path"] in test] + rest):
        split = "test" if d["path"] in test else "validation" if k < len(test) + args.validation else "train"
        splits[split].append({"id": f"g{speaker}_{lang}_{Path(d['path']).stem}", "text": d["text"], "voice_id": f"g{speaker}_{lang}", "audio": d["path"],
                              "split": split, "origin": "libritts-r", "dur": d["dur"]})
args.output.mkdir(parents=True, exist_ok=True)
for split, rows in splits.items():
    with open(args.output / f"{split}.jsonl", "w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
print("SPEAKER_MANIFEST", json.dumps({"conditions": sorted({r["voice_id"] for rows in splits.values() for r in rows}),
                                      **{split: {"clips": len(rows), "minutes": round(sum(r["dur"] for r in rows) / 60, 1)} for split, rows in splits.items()}}))
