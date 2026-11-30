"""Which recogniser labels does the aligner actually hear for each phone?

python scripts/aligner_labels.py MANIFEST.jsonl --voice anna_sr --clips 200

Aligns clips of a split manifest (``tiny_voca.manifest`` output) with the
current settings and, for every inventory phone, lists the recogniser's most
probable non-blank labels inside the phone's emission span. Use it to check
``tiny_voca.align.ALIGNER_CANDIDATES``: a phone whose usual label is not among
its candidates is aligned poorly.
"""
import argparse
from collections import Counter, defaultdict
import json

import numpy as np
import soundfile as sf

from tiny_voca.align import ALIGNER_CANDIDATES, PhoneRecognizer, merged_labels, token_spans
from tiny_voca.text import PHONE_SET, UNK, language_of, phonemize

parser = argparse.ArgumentParser()
parser.add_argument("manifest")
parser.add_argument("--voice", required=True, help="Condition name in the manifest, e.g. anna_sr")
parser.add_argument("--clips", type=int, default=200)
parser.add_argument("--device", default="cuda")
args = parser.parse_args()
rows = [json.loads(line) for line in open(args.manifest, encoding="utf-8") if line.strip()]
rows = [row for row in rows if row["voice_id"] == args.voice][:args.clips]
args.language = language_of(args.voice)
recognizer = PhoneRecognizer(args.device)
names = {index: name for name, index in recognizer.vocabulary.items()}
heard, inside, weak, failed = defaultdict(Counter), defaultdict(list), defaultdict(list), 0
for row in rows:
    wave, rate = sf.read(row["audio"], dtype="float32")
    everything = phonemize(row["text"], args.language).symbols
    kept = [k for k, s in enumerate(everything) if s in PHONE_SET or s == UNK]
    symbols = [everything[k] for k in kept]
    finals = [k + 1 >= len(everything) or everything[k + 1] not in PHONE_SET for k in kept]
    groups = [recognizer.candidates(s, args.language) for s in symbols]
    raw = recognizer.log_probs(wave, rate)
    log_probs, labels = merged_labels(raw, groups)
    try:
        spans = token_spans(log_probs, labels, recognizer.blank)
    except ValueError:
        failed += 1
        continue
    for symbol, group, (first, last), label, final in zip(symbols, groups, spans, labels, finals):
        frame = raw[first:last + 1].copy()
        frame[:, recognizer.blank] = -np.inf
        best = int(frame.max(0).argmax())
        key = symbol + "#" if final else symbol          # '#': the last phone of a word
        heard[key][names[best]] += 1
        inside[key].append(best in group)
        weak[key].append(float(np.exp(log_probs[first:last + 1, label]).mean()) < 0.1)
print(f"{len(rows)} clips, {failed} could not be aligned")
for symbol in sorted(heard, key=lambda s: -sum(heard[s].values())):
    total = sum(heard[symbol].values())
    top = ", ".join(f"{name} {count / total:.0%}" for name, count in heard[symbol].most_common(5))
    candidates = ALIGNER_CANDIDATES.get(args.language, {}).get(symbol.rstrip("#"), (symbol.rstrip("#"),))
    print(f"{symbol:4} n={total:6} top label among candidates {np.mean(inside[symbol]):.0%} weak {np.mean(weak[symbol]):.0%}  candidates={'/'.join(candidates)}  heard: {top}")
