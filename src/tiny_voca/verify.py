"""Check cut clips against their text: does each clip say what its text says?

    python -m tiny_voca.verify --segments OUT/segments.jsonl --output OUT/meta.jsonl

Transcribes EVERY clip (Soniox by default, Whisper large-v3 for clips Soniox
fails on, or ``--engine whisper``; see ``tiny_voca.asr``) and writes the rows
again with ``asr``, ``asr_engine`` and ``cer``. A clip checked with both
engines must pass with both (its ``cer`` is the larger one), and the summary
says how well the two agree.
Fields: ``asr``, ``asr_engine`` and ``cer`` (character error rate against the clip's text; lower
case, no punctuation, Serbian Cyrillic as Latin). ``tiny_voca.manifest`` then
keeps the clips under its ``--max-cer``. Work is journalled: run the same
command again to continue. A summary per voice and language is printed and
saved next to the output.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import numpy as np

from .asr import character_error_rate, transcribe
from .journal import append, atomic_json, recover


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine", choices=("soniox", "whisper"), default="soniox")
    parser.add_argument("--whisper-model", default="openai/whisper-large-v3")
    parser.add_argument("--workers", type=int, default=4, help="Parallel Soniox requests")
    parser.add_argument("--sample-per-language", type=int, help="With this engine check only a random sample of this many clips "
                        "per language (counting the ones it has already checked)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-fallback", action="store_true", help="Leave clips Soniox fails on for a later run instead of "
                        "transcribing them with Whisper now (Whisper needs a GPU to be fast)")
    parser.add_argument("--chunk", type=int, default=160, help="Clips per journalled step")
    parser.add_argument("--limits", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2])
    parser.add_argument("--max-cer", type=float, default=0.05, help="Only for the 'kept' numbers of the summary")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.segments.read_text(encoding="utf-8").split("\n") if line.strip()]
    journal = args.output.with_suffix(".journal.jsonl")
    done = {"soniox": {}, "whisper": {}}                # engine -> path -> record
    for record in recover(journal):
        done[record["asr_engine"]][record["path"]] = record
    chooser = random.Random(args.seed)
    with journal.open("a", encoding="utf-8") as stream:
        for language in sorted({row["lang"] for row in rows}):
            every = [row for row in rows if row["lang"] == language]
            part = [row for row in every if row["path"] not in done[args.engine]]
            if args.sample_per_language is not None:
                have = len(every) - len(part)
                part = chooser.sample(part, max(0, min(len(part), args.sample_per_language - have)))
            for start in range(0, len(part), args.chunk):
                batch = part[start:start + args.chunk]
                texts, engines = transcribe([row["path"] for row in batch], language, args.engine, whisper_model=args.whisper_model,
                                            workers=args.workers, fallback=not args.no_fallback)
                for row, text, engine in zip(batch, texts, engines):
                    if text is None:
                        continue
                    record = {"path": row["path"], "asr": text.strip(), "asr_engine": engine, "cer": character_error_rate(row["text"], text)}
                    append(stream, record, sync=False)
                    done[engine][row["path"]] = record
                print(json.dumps({"language": language, "done": start + len(batch), "of": len(part), "engines": dict(Counter(engines))}), flush=True)
    # A clip checked with both engines must pass with both: its ``cer`` is the
    # larger of the two (each is also kept as ``cer_soniox`` / ``cer_whisper``).
    verdict = {}
    for engine in ("whisper", "soniox"):
        for path, record in done[engine].items():
            merged = {**verdict.get(path, {}), **record, "cer_" + engine: record["cer"]}
            if path in verdict:
                merged["cer"] = max(record["cer"], verdict[path]["cer"])
                merged["asr_engine"] = "soniox+whisper"
            verdict[path] = merged
    missing = sum(row["path"] not in verdict for row in rows)
    if missing:
        raise SystemExit(f"{missing} of {len(rows)} clips have no transcript yet: run again (or with --engine whisper on a GPU)")
    both = [(row, done["soniox"][row["path"]], done["whisper"][row["path"]]) for row in rows
            if row["path"] in done["soniox"] and row["path"] in done["whisper"]]
    rows = [{**row, **verdict[row["path"]]} for row in rows]
    temporary = args.output.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(args.output)

    def describe(values):
        cer, seconds = np.array([r["cer"] for r in values]), np.array([r["dur"] for r in values])
        kept = cer <= args.max_cer
        return {"clips_cut": len(cer), "hours_cut": round(float(seconds.sum()) / 3600, 3),
                "clips_kept": int(kept.sum()), "hours_kept": round(float(seconds[kept].sum()) / 3600, 3),
                "cer_mean": round(float(cer.mean()), 4), "cer_median": round(float(np.median(cer)), 4),
                "cer_p90": round(float(np.percentile(cer, 90)), 4), "cer_p99": round(float(np.percentile(cer, 99)), 4),
                **{f"share_cer<={limit}": round(float((cer <= limit).mean()), 4) for limit in args.limits},
                "engines": dict(Counter(r["asr_engine"] for r in values))}
    groups = defaultdict(list)
    for row in rows:
        groups[f"{row.get('voice', '')}_{row['lang']}".lstrip("_")].append(row)
    summary = {"max_cer": args.max_cer, "all": describe(rows), "conditions": {key: describe(values) for key, values in sorted(groups.items())},
               "soniox_whisper_agreement": {}}
    for language in sorted({row["lang"] for row in rows}):
        pairs = [(a["cer"], b["cer"]) for row, a, b in both if row["lang"] == language]
        if pairs:
            soniox, whisper = np.array(pairs).T
            summary["soniox_whisper_agreement"][language] = {
                "clips_checked_with_both": len(pairs),
                "same_keep_or_drop_decision": round(float(((soniox <= args.max_cer) == (whisper <= args.max_cer)).mean()), 4),
                "kept_by_soniox": round(float((soniox <= args.max_cer).mean()), 4), "kept_by_whisper": round(float((whisper <= args.max_cer).mean()), 4),
                "kept_by_whisper_dropped_by_soniox": int(((whisper <= args.max_cer) & (soniox > args.max_cer)).sum()),
                "dropped_by_whisper_kept_by_soniox": int(((whisper > args.max_cer) & (soniox <= args.max_cer)).sum()),
                "cer_mean_soniox": round(float(soniox.mean()), 4), "cer_mean_whisper": round(float(whisper.mean()), 4),
                "cer_difference_mean_abs": round(float(np.abs(soniox - whisper).mean()), 4)}
    atomic_json(args.output.with_suffix(".summary.json"), summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
