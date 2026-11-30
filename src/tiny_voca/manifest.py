"""Split manifests for ``tiny_voca.prepare`` from one-voice ``meta.jsonl`` files.

Input: JSON lines ``{"path": wav, "lang": "sr"|"en", "voice": name, "text": ...,
"dur": seconds, "cer": ...}`` (``cer`` is optional: the Whisper character error
rate of the clip; without ``voice`` the condition is the bare language).
Output: ``<output>/{train,validation,test}.jsonl`` with the columns the
preparation step reads (``id``, ``text``, ``voice_id`` = ``<voice>_<language>``, ``audio``).

* Clips with ``cer`` above ``--max-cer`` are dropped; rows without the field
  (the partial ``meta_w*.jsonl`` files) are kept.
* The split is by sentence: every clip of one text lands in one split, so no
  held-out sentence is heard in training. Which texts are held out depends only
  on the text and the seed (a hash), not on the order of the input.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from .config import Config
from .text import LANGUAGES, language_of
from .journal import atomic_json


def read_meta(paths, languages, max_cer):
    rows, dropped, seen = [], Counter(), set()
    for path in paths:
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:   # a line still being written by the generator
                    dropped["unreadable_line"] += 1
                    continue
                text = row.get("text")
                if row.get("lang") not in languages or not isinstance(text, str) or not text.strip():
                    dropped["bad_row"] += 1
                elif row["path"] in seen:
                    dropped["duplicate_path"] += 1
                elif row.get("cer") is not None and row["cer"] > max_cer:
                    dropped["cer_above_limit:" + row["lang"]] += 1
                elif not Path(row["path"]).is_file():
                    dropped["missing_audio"] += 1
                else:
                    seen.add(row["path"])
                    rows.append(row)
    return rows, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meta", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-cer", type=float, default=0.05)
    parser.add_argument("--validation-per-language", type=int, default=100, help="Held-out TEXTS per language (each voice that read one gives a clip)")
    parser.add_argument("--test-per-language", type=int, default=50)
    parser.add_argument("--limit-per-language", type=int, help="Use only the first N clips of each voice and language (smoke test)")
    parser.add_argument("--seed", default="sr-en-1")
    parser.add_argument("--config", type=Path, help="Model configuration; its speakers are the conditions to keep")
    parser.add_argument("--allow-missing-language", action="store_true", help="Go on when a voice/language pair has no clips (test runs only)")
    args = parser.parse_args()
    speakers = (Config.from_dict(json.loads(args.config.read_text())) if args.config else Config()).speakers
    rows, dropped = read_meta(args.meta, LANGUAGES, args.max_cer)
    by_speaker = defaultdict(list)
    for row in rows:
        name = f"{row['voice']}_{row['lang']}" if row.get("voice") else row["lang"]
        if name not in speakers:
            dropped["unknown_voice:" + name] += 1
        else:
            by_speaker[name].append(row)
    if args.limit_per_language:
        by_speaker = {name: values[:args.limit_per_language] for name, values in by_speaker.items()}
    # Held-out sentences are chosen per language over all voices together: the
    # voices read the same texts, and a held-out sentence must be new in every voice.
    target = {}
    for language in LANGUAGES:
        texts = {row["text"].strip() for name, values in by_speaker.items() if language_of(name) == language for row in values}
        order = sorted(texts, key=lambda text: hashlib.sha256((args.seed + "\n" + text).encode()).hexdigest())
        if order and len(order) <= args.validation_per_language + args.test_per_language:
            raise SystemExit(f"{language}: {len(order)} distinct texts are not enough for the held-out sets")
        for text in order[:args.validation_per_language]:
            target[language, text] = "validation"
        for text in order[args.validation_per_language:args.validation_per_language + args.test_per_language]:
            target[language, text] = "test"
    splits = {"train": [], "validation": [], "test": []}
    summary = {"sources": [str(p) for p in args.meta], "max_cer": args.max_cer, "dropped": dict(dropped), "conditions": {}}
    for name in speakers:
        chosen = by_speaker.get(name, [])
        if not chosen:
            if args.allow_missing_language:
                print(f"WARNING: no clips for {name}; continuing without it (test runs only)")
                continue
            raise SystemExit(f"no clips for {name}")
        counts, seconds = Counter(), Counter()
        for row in chosen:
            split = target.get((language_of(name), row["text"].strip()), "train")
            path = Path(row["path"])
            entry = {"id": f"{name}_{path.stem}", "text": row["text"].strip(), "voice_id": name, "audio": str(path),
                     "split": split, "origin": row.get("src", "one-voice")}
            if row.get("cer") is not None:
                entry["cer"] = row["cer"]
            splits[split].append(entry)
            counts[split] += 1
            seconds[split] += float(row.get("dur") or 0)
        summary["conditions"][name] = {"clips": dict(counts), "hours": {k: round(v / 3600, 3) for k, v in seconds.items()}}
    ids = [entry["id"] for values in splits.values() for entry in values]
    if len(ids) != len(set(ids)):
        raise SystemExit("clip file names are not unique within a voice and language")
    args.output.mkdir(parents=True, exist_ok=True)
    for split, values in splits.items():
        temporary = args.output / (split + ".jsonl.tmp")
        temporary.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in values), encoding="utf-8")
        temporary.replace(args.output / (split + ".jsonl"))
    atomic_json(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
