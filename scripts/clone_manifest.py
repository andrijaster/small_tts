"""Manifest of the many-voice clips for voice cloning.

python scripts/clone_manifest.py --meta META.jsonl [...] --existing ANNOTATIONS --output MANIFEST [--limit-voices N]
Every clip becomes a row of the condition ``klon_<language>``; the voice is part of the id
(``klon_en_<voice>x<clip>``). A sentence that is held out in the existing annotations (validation or test of the
table voices) is held out here too, so no held-out sentence is heard in training in any voice.
"""
import argparse
import collections
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--meta", nargs="+", type=Path, required=True)
parser.add_argument("--existing", type=Path, required=True, help="Annotation folder of the model that is branched from")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--languages", nargs="*", help="Keep these languages only")
parser.add_argument("--limit-voices", type=int)
args = parser.parse_args()
held = {}
for split in ("validation", "test"):
    for line in open(args.existing / f"{split}.jsonl", encoding="utf-8"):
        row = json.loads(line)
        held[(row["speaker"].rsplit("_", 1)[1], row["text"].strip())] = split
rows, voices = collections.defaultdict(list), {}
for path in args.meta:
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        if args.languages and d["lang"] not in args.languages:
            continue
        if d["voice"] not in voices:
            if args.limit_voices and len(voices) >= args.limit_voices:
                continue
            voices[d["voice"]] = len(voices)
        split = held.get((d["lang"], d["text"].strip()), "train")
        rows[split].append({"id": f"klon_{d['lang']}_{d['voice']}x{Path(d['path']).stem}", "text": d["text"].strip(), "voice_id": f"klon_{d['lang']}",
                            "audio": d["path"], "split": split, "origin": "clone", "dur": d["dur"]})
args.output.mkdir(parents=True, exist_ok=True)
summary = {"voices": len(voices)}
for split in ("train", "validation", "test"):
    with open(args.output / f"{split}.jsonl", "w", encoding="utf-8") as out:
        for row in rows[split]:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary[split] = {"clips": len(rows[split]), "hours": round(sum(r["dur"] for r in rows[split]) / 3600, 2),
                      "by_language": dict(collections.Counter(r["voice_id"] for r in rows[split]))}
(args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("CLONE_MANIFEST", json.dumps(summary))
