"""Scores of the comparison: intelligibility and speed of every system on the common test sentences.

python score.py --texts texts.jsonl --output OUT --systems piper kokoro ours_anna ...
Intelligibility: every clip is transcribed with Whisper large-v3 (the same recogniser for all systems and
languages) and compared with the sentence it should say: word error rate, character error rate for Chinese.
Speed: seconds of audio per second of computing over all sentences of a language, and the median computing time
until the first audio. Writes OUT/scores.json and prints one line per system and language.
The recogniser sometimes loops on one clip and writes a long repeated text; one such clip moves the pooled error rate
of a language by several points. "wer_capped" is the mean over sentences of the sentence's own error rate cut at 1,
so one clip counts for at most one fully wrong sentence. Transcripts are kept in OUT/<system>/heard.jsonl and read
again with --reuse.
"""
import argparse
import json
from pathlib import Path

import jiwer
import numpy as np

from tiny_voca.asr import Whisper, normalize

try:
    from zhconv import convert

    def simple(text):
        return convert(text, "zh-cn")
except ImportError:
    print("zhconv missing: traditional characters in transcripts count as errors", flush=True)

    def simple(text):
        return text

parser = argparse.ArgumentParser()
parser.add_argument("--texts", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--systems", nargs="+", required=True)
parser.add_argument("--reuse", action="store_true", help="Take the transcripts from heard.jsonl where they exist")
args = parser.parse_args()
texts = {row["id"]: row for row in map(json.loads, open(args.texts, encoding="utf-8"))}
whisper = None
file = args.output / "scores.json"
scores = json.loads(file.read_text()) if file.exists() else {}
for system in args.systems:
    folder = args.output / system
    times = [json.loads(line) for line in open(folder / "times.jsonl")]
    scores[system] = {"meta": json.loads((folder / "meta.json").read_text()), "languages": {}}
    kept = folder / "heard.jsonl"
    known = {row["id"]: row["heard"] for row in map(json.loads, open(kept, encoding="utf-8"))} if args.reuse and kept.exists() else {}
    written = []
    for language in dict.fromkeys(row["lang"] for row in times):
        part = [row for row in times if row["lang"] == language]
        if all(row["id"] in known for row in part):
            heard = [known[row["id"]] for row in part]
        else:
            whisper = whisper or Whisper()
            heard = whisper([folder / language / f"{row['id']}.wav" for row in part], language)
        written += [{"id": row["id"], "lang": language, "heard": text} for row, text in zip(part, heard)]
        if language == "zh":
            heard = [simple(text) for text in heard]
        pairs = [(normalize(texts[row["id"]]["text"]) or "-", normalize(text) or "-") for row, text in zip(part, heard)]
        truth, said = map(list, zip(*pairs))
        per = [jiwer.cer(a, b) if language == "zh" else jiwer.wer(a, b) for a, b in pairs]
        result = {"sentences": len(part), "missing": sum(1 for row in texts.values() if row["lang"] == language) - len(part),
                  "wer": round(jiwer.cer(truth, said) if language == "zh" else jiwer.wer(truth, said), 4), "cer": round(jiwer.cer(truth, said), 4),
                  "wer_capped": round(float(np.mean(np.minimum(per, 1.0))), 4),
                  "exact": round(float(np.mean([a == b for a, b in pairs])), 3), "bad_sentences": round(float(np.mean(np.array(per) > 0.3)), 3),
                  "times_real_time": round(sum(r["audio_seconds"] for r in part) / sum(r["synth_seconds"] for r in part), 2),
                  "first_ms_median": round(1000 * float(np.median([r["first_seconds"] for r in part])), 1),
                  "first_ms_p95": round(1000 * float(np.percentile([r["first_seconds"] for r in part], 95)), 1),
                  "audio_seconds_mean": round(float(np.mean([r["audio_seconds"] for r in part])), 2)}
        scores[system]["languages"][language] = result
        print("SCORE", system, language, json.dumps(result), flush=True)
        for (a, b), row in list(zip(pairs, part))[:400]:
            if a != b:
                print("     ", row["id"], a[:70], "=>", b[:70], flush=True)
                break
    kept.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in written), encoding="utf-8")
    file.write_text(json.dumps(scores, indent=1, ensure_ascii=False) + "\n")
print("SCORE_DONE")
