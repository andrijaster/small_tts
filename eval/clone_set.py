"""The cloning test of the comparison: who says what, in whose voice.

python clone_set.py --references refs.jsonl --texts texts.jsonl --output clone_set.jsonl [--speakers 60] [--per 3]
Speakers: real readers of LibriTTS-R dev.clean / test.clean with two recordings of 7-13 s (the same choice as
scripts/clone_eval.py). Recording "a" is the reference a system may hear (with its text); recording "b" is never
given to a system and is what the cloned voice is compared with. Every speaker reads --per sentences of the
common test set in each language. Rows: {"id", "speaker", "lang", "text", "ref", "ref_text", "truth"}.
"""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--references", type=Path, required=True)
parser.add_argument("--texts", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--splits", nargs="+", default=["dev.clean", "test.clean"])
parser.add_argument("--speakers", type=int, default=60)
parser.add_argument("--per", type=int, default=3)
args = parser.parse_args()
clips = {}
for line in open(args.references, encoding="utf-8"):
    d = json.loads(line)
    if d["split"] in args.splits:
        clips.setdefault(d["speaker"], {})[d["clip"]] = d
speakers = sorted((s for s, c in clips.items() if len(c) == 2), key=int)
speakers = speakers[::max(1, len(speakers) // args.speakers)][:args.speakers]
texts = {}
for line in open(args.texts, encoding="utf-8"):
    d = json.loads(line)
    texts.setdefault(d["lang"], []).append(d)
rows = []
for number, speaker in enumerate(speakers):
    a, b = clips[speaker]["a"], clips[speaker]["b"]
    for language, part in texts.items():
        for k in range(args.per):
            text = part[(number * args.per + k) % len(part)]
            rows.append({"id": f"{speaker}_{language}_{k}", "speaker": speaker, "lang": language, "text": text["text"], "text_id": text["id"],
                         "ref": a["path"], "ref_text": a["text"], "truth": b["path"]})
args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
print("CLONE_SET", len(speakers), "speakers,", len(rows), "clips")
