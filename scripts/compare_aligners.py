"""Which aligner cuts paragraph recordings best, and which gives saner phone durations?

python scripts/compare_aligners.py --records svi_snimci.json --media mp4 --output DIR --per-condition 25

Runs the three aligners of ``tiny_voca.segment`` (espeak: wav2vec2 phoneme
recogniser; mms: torchaudio MMS_FA letters; whisper: word timestamps) over the
same recordings with the same cutting rules and reports, per language:

* Whisper large-v3 character error rate of the resulting clips against their text,
* the share of sentence ends where the aligner's gap holds a real pause,
* clips that start or end inside speech,
* how often two aligners cut at the same pause.

For Serbian it also compares phone durations inside clips from the espeak
aligner (what ``tiny_voca.annotate`` uses) and from MMS letters, with
annotate's label-free check: where a vowel meets a voiceless consonant the
pitch tracker's voicing must flip at the aligned boundary.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import jiwer
import numpy as np
from scipy.signal import resample_poly

from tiny_voca.align import AlignmentSettings, align_utterance, assemble, frame_energy_db, silence_mask
from tiny_voca.annotate import boundary_offsets, summarize_offsets
from tiny_voca.config import Config
from tiny_voca.asr import normalize
from tiny_voca.prepare import extract
from tiny_voca.segment import ALIGNERS, add_cut_arguments, cut_recording, decode, drop_reason
from tiny_voca.text import PHONE_SET, phonemize

LETTERS = {"ts": "c", "tʃ": "c", "tɕ": "c", "dʒ": "dz", "dʑ": "d", "ʎ": "lj", "ɲ": "nj", "x": "h", "ʃ": "s", "ʒ": "z", "r̩": "r", "ɡ": "g"}

parser = argparse.ArgumentParser()
parser.add_argument("--records", type=Path, required=True)
parser.add_argument("--media", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--per-condition", type=int, default=25)
parser.add_argument("--min-record-seconds", type=float, default=30.0)
parser.add_argument("--duration-clips", type=int, default=120)
parser.add_argument("--device", default="cuda")
add_cut_arguments(parser)
args = parser.parse_args()
config = Config()
records, seen = [], Counter()
for record in json.loads(args.records.read_text(encoding="utf-8")):
    key = (record["character"], record["language"])
    if record["duration_s"] >= args.min_record_seconds and seen[key] < args.per_condition:
        seen[key] += 1
        records.append(record)
aligners = {name: maker(args.device) for name, maker in ALIGNERS.items()}
asr = aligners["whisper"].asr
names = {"sr": "serbian", "en": "english"}
clips = defaultdict(list)          # (language, method) -> clips with audio
bounds = defaultdict(dict)         # record id -> method -> boundaries
dropped = defaultdict(Counter)
language_of_record = {}
for number, record in enumerate(records, 1):
    wave = decode(args.media / (record["id"] + ".mp4"), config.sample_rate)
    language = language_of_record[record["id"]] = record["language"]
    for name, aligner in aligners.items():
        try:
            found, _, boundaries = cut_recording(aligner, wave, record["text"], language, config, args)
        except (ValueError, RuntimeError) as error:
            dropped[language, name]["record_failed"] += 1
            print(json.dumps({"failed": record["id"], "aligner": name, "reason": str(error)[:200]}), flush=True)
            continue
        bounds[record["id"]][name] = boundaries
        for clip in found:
            reason = drop_reason(clip, args)
            dropped[language, name][reason or "kept"] += 1
            if reason is None:
                a, b = int(clip["t0"] * config.sample_rate), int(clip["t1"] * config.sample_rate)
                clips[language, name].append({**clip, "wave": wave[a:b], "voice": record["character"]})
    if number % 20 == 0:
        print(json.dumps({"records": number}), flush=True)

report = {"records": len(records), "cutting": {}, "agreement": {}, "durations_sr": {}}
for (language, name), items in sorted(clips.items()):
    for start in range(0, len(items), 16):
        batch = items[start:start + 16]
        audio = [{"raw": resample_poly(c["wave"].astype(np.float64), 2, 3).astype(np.float32), "sampling_rate": 16000} for c in batch]
        for clip, result in zip(batch, asr(audio, generate_kwargs={"language": names[language], "task": "transcribe"}, batch_size=16)):
            clip["cer"] = float(jiwer.cer(normalize(clip["text"]) or "-", normalize(result["text"]) or "-"))
    cer = np.array([c["cer"] for c in items])
    seconds = np.array([c["t1"] - c["t0"] for c in items])
    ends = [b for rid, record in bounds.items() if language_of_record[rid] == language
            for b in record.get(name, []) if b["kind"] == "sentence"]
    report["cutting"][f"{language}/{name}"] = {
        "clips": len(items), "hours": round(float(seconds.sum()) / 3600, 3), "median_clip_seconds": round(float(np.median(seconds)), 2),
        "cer_mean": round(float(cer.mean()), 4), "cer_median": round(float(np.median(cer)), 4), "cer_p90": round(float(np.percentile(cer, 90)), 4),
        "share_cer<=0.05": round(float((cer <= 0.05).mean()), 4), "hours_cer<=0.05": round(float(seconds[cer <= 0.05].sum()) / 3600, 3),
        "share_cer>0.2": round(float((cer > 0.2).mean()), 4),
        "sentence_ends": len(ends), "sentence_ends_with_pause": round(float(np.mean([b["pause"] is not None for b in ends])), 4) if ends else None,
        "dropped": dict(dropped[language, name])}
methods = sorted(ALIGNERS)
for language in ("sr", "en"):
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            same, both, either, gaps = 0, 0, 0, []
            for rid, record in bounds.items():
                if language_of_record[rid] != language or a not in record or b not in record:
                    continue
                for x, y in zip(record[a], record[b]):
                    if x["kind"] != "sentence":
                        continue
                    gaps.append(abs(x["end"] - y["end"]))
                    either += x["pause"] is not None or y["pause"] is not None
                    if x["pause"] is not None and y["pause"] is not None:
                        both += 1
                        same += abs(x["pause"][0] - y["pause"][0]) <= 0.05
            report["agreement"][f"{language}/{a}-{b}"] = {
                "sentence_ends": len(gaps), "same_pause_when_both_cut": round(same / max(both, 1), 4), "both_cut_of_either": round(both / max(either, 1), 4),
                "sentence_end_time_difference_median_s": round(float(np.median(gaps)), 3) if gaps else None,
                "sentence_end_time_difference_p90_s": round(float(np.percentile(gaps, 90)), 3) if gaps else None}

# Phone durations inside Serbian clips: espeak phonemes versus MMS letters.
settings = AlignmentSettings()
collected = {"espeak": defaultdict(list), "mms": defaultdict(list)}
frames_of = {"espeak": [], "mms": []}
failed = Counter()
recognizer, mms = aligners["espeak"].recognizer, aligners["mms"]
for clip in [c for c in clips["sr", "espeak"] if c["cer"] <= 0.05][:args.duration_clips]:
    wave = clip["wave"] * (0.95 / max(float(np.abs(clip["wave"]).max()), 1e-6))
    features = extract(wave, config)
    wave, voiced = features["wave"].numpy(), features["prosody"][:, 1].numpy()
    result = phonemize(clip["text"], "sr")
    symbols = result.symbols
    try:
        durations, _ = align_utterance(recognizer, result, wave, voiced, config, settings, language="sr")
    except ValueError:
        failed["espeak"] += 1
        durations = None
    try:
        phones = [s for s in symbols if s in PHONE_SET]
        wave16 = resample_poly(wave.astype(np.float64), 2, 3)
        spans, _, _ = mms.letter_spans(wave16, [LETTERS.get(p, p) for p in phones])
        position, phone_spans = 0, []
        for phone in phones:
            count = len(LETTERS.get(phone, phone))
            phone_spans.append((spans[position][0], spans[position + count - 1][1]))
            position += count
        level = frame_energy_db(wave, config.hop, settings.energy_window)
        silent, _ = silence_mask(level, settings)
        letters = assemble(symbols, phone_spans, len(voiced), silent, config.hop, config.sample_rate, settings).tolist()
    except ValueError:
        failed["mms"] += 1
        letters = None
    for name, value in (("espeak", durations), ("mms", letters)):
        if value is None:
            continue
        for kind, values in boundary_offsets(symbols, value, voiced > 0.5).items():
            collected[name][kind].extend(values)
        frames_of[name] += [d for s, d in zip(symbols, value) if s in PHONE_SET]
for name in collected:
    values = np.array(frames_of[name]) if frames_of[name] else np.zeros(1)
    report["durations_sr"][name] = {"failed_clips": failed[name], "phones": len(frames_of[name]),
                                    "mean_phone_ms": round(float(values.mean()) * 1000 * config.hop / config.sample_rate, 1),
                                    "one_frame_share": round(float((values == 1).mean()), 4), "longest_phone_frames": int(values.max()),
                                    "voicing_check": summarize_offsets(collected[name])}
args.output.mkdir(parents=True, exist_ok=True)
(args.output / "compare_aligners.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(report, indent=1, ensure_ascii=False))
