"""Confidence intervals of the recognition error for the tables of the paper (rad/DNEVNIK.md 9.24).
The transcripts score.py kept (OUT/<system>/heard.jsonl) are scored again per sentence (errors and reference
length, the same normalisation; characters for Chinese), and the sentences of a language are resampled with
replacement: the 2.5th and 97.5th percentile of the pooled error rate over RESAMPLES draws. "mean" is the plain mean
over languages, each language resampled on its own. With --against, the difference SYSTEM - AGAINST on the same
sentences (the same draw for both), so a difference between two voices or two models can be read with its interval.
python open_ci.py --texts texts.jsonl --output OUT --systems A B ... [--against A]
More than one OUT: --systems OUT1:A OUT2:B (a system without a folder is looked up in --output)."""
import argparse, json
from pathlib import Path
import jiwer, numpy as np
from tiny_voca.asr import normalize
try:
    from zhconv import convert
    simple = lambda text: convert(text, "zh-cn")
except ImportError:
    simple = lambda text: text
parser = argparse.ArgumentParser()
parser.add_argument("--texts", type=Path, required=True); parser.add_argument("--output", type=Path, default=None)
parser.add_argument("--systems", nargs="+", required=True); parser.add_argument("--against", default=None)
parser.add_argument("--resamples", type=int, default=5000)
parser.add_argument("--skip", type=int, default=0, help="Leave out the first sentences of every language in --texts (those used during development)")
parser.add_argument("--without", nargs="*", default=[], help="Languages left out of everything, e.g. the voice's own language for the mean cost of a foreign voice")
parser.add_argument("--by-reader", action="store_true", help="Resample readers (the part of the id before the first underscore) and not sentences: the cloning test has three sentences per reader and language")
parser.add_argument("--capped", action="store_true", help="The mean over sentences of the sentence's own error rate cut at 1 (score.py wer_capped), "
                    "so that a transcript in which the recogniser loops counts as one wrong sentence")
args = parser.parse_args()
texts = {row["id"]: row for row in map(json.loads, open(args.texts, encoding="utf-8"))}
rng = np.random.default_rng(0)
seen = {}; late = set()
for row in texts.values():
    seen[row["lang"]] = seen.get(row["lang"], 0) + 1
    if seen[row["lang"]] > args.skip:
        late.add(row["id"])


def counts(system):
    """language -> {sentence id: (errors, reference length)}"""
    folder = Path(system.replace(":", "/")) if ":" in system else args.output / system
    out = {}
    for row in map(json.loads, open(folder / "heard.jsonl", encoding="utf-8")):
        if row["id"] not in late or row["lang"] in args.without:
            continue
        language = row["lang"]; heard = simple(row["heard"]) if language == "zh" else row["heard"]
        truth, said = normalize(texts[row["id"]]["text"]) or "-", normalize(heard) or "-"
        m = jiwer.process_characters(truth, said) if language == "zh" else jiwer.process_words(truth, said)
        out.setdefault(language, {})[row["id"]] = (m.substitutions + m.deletions + m.insertions, m.hits + m.substitutions + m.deletions)
    return out


def interval(values):
    return [round(100 * float(np.percentile(values, q)), 2) for q in (2.5, 97.5)]


base = counts(args.against) if args.against else None
for system in args.systems:
    own = counts(system); line = {}; means = []; point = []; gaps = []; gap_point = []
    for language, rows in own.items():
        ids = sorted(rows if base is None else set(rows) & set(base.get(language, {})))
        e, n = (np.array([rows[i][k] for i in ids], dtype=np.float64) for k in (0, 1))
        if args.capped:
            e, n = np.minimum(e / n, 1.0), np.ones_like(n)
        if args.by_reader:      # whole readers are drawn: errors and lengths summed per reader first
            readers = sorted({i.split("_")[0] for i in ids}); where = np.array([readers.index(i.split("_")[0]) for i in ids])
            fold = lambda v: np.bincount(where, weights=v, minlength=len(readers))
            draw = rng.integers(0, len(readers), size=(args.resamples, len(readers)))
        else:
            fold = lambda v: v
            draw = rng.integers(0, len(ids), size=(args.resamples, len(ids)))
        rate = fold(e)[draw].sum(1) / fold(n)[draw].sum(1); point.append(e.sum() / n.sum()); means.append(rate)
        line[language] = {"wer": round(100 * point[-1], 2), "ci": interval(rate), "n": len(ids)}
        if base is not None:
            be, bn = (np.array([base[language][i][k] for i in ids], dtype=np.float64) for k in (0, 1))
            if args.capped:
                be, bn = np.minimum(be / bn, 1.0), np.ones_like(bn)
            gap = rate - fold(be)[draw].sum(1) / fold(bn)[draw].sum(1); gaps.append(gap); gap_point.append(point[-1] - be.sum() / bn.sum())
            line[language]["gap"] = round(100 * gap_point[-1], 2); line[language]["gap_ci"] = interval(gap)
    line["mean"] = {"wer": round(100 * float(np.mean(point)), 2), "ci": interval(np.mean(means, 0))}
    if base is not None:
        line["mean"]["gap"] = round(100 * float(np.mean(gap_point)), 2); line["mean"]["gap_ci"] = interval(np.mean(gaps, 0))
    print("CI", system.split(":")[-1], json.dumps(line), flush=True)
print("CI_DONE")
