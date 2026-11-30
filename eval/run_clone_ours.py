"""Our cloning model reads the cloning test (clone_set.jsonl): the voice is one recording, no training per voice.

python run_clone_ours.py --checkpoint inference.pt --name NAME --set clone_set.jsonl --output OUT [--device cpu] [--threads 1]
"""
import argparse
import json
import os
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--name", required=True)
parser.add_argument("--set", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--device", default="cpu")
parser.add_argument("--threads", type=int, default=1)
parser.add_argument("--limit", type=int, default=0)
args = parser.parse_args()

import soundfile as sf
import torch

from tiny_voca.infer import load_model, speak_text
from tiny_voca.voice import VoiceEncoder

torch.set_num_threads(args.threads)
rows = [json.loads(line) for line in open(args.set, encoding="utf-8")]
if args.limit:
    rows = rows[:args.limit]
encoder = VoiceEncoder("cuda" if torch.cuda.is_available() else "cpu")
voices = {}
for row in rows:
    if row["speaker"] not in voices:
        voices[row["speaker"]] = encoder.reference(row["ref"]).cpu()
model = load_model(args.checkpoint, args.device, check_frontend=False)
rate = model.config.sample_rate
target = args.output / args.name
times, warm = [], set()
for row in rows:
    (target / row["lang"]).mkdir(parents=True, exist_ok=True)
    clone = voices[row["speaker"]].to(args.device)
    try:
        if row["lang"] not in warm:
            speak_text(model, row["text"], "klon", lang=row["lang"], clone=clone)
            warm.add(row["lang"])
        start = time.perf_counter()
        wave, _ = speak_text(model, row["text"], "klon", lang=row["lang"], clone=clone)
        seconds = time.perf_counter() - start
    except Exception as error:
        print("FAILED", args.name, row["id"], repr(error)[:200], flush=True)
        continue
    sf.write(target / row["lang"] / f"{row['id']}.wav", wave.clamp(-1, 1).cpu().numpy(), rate)
    times.append({"id": row["id"], "lang": row["lang"], "audio_seconds": round(len(wave) / rate, 4), "synth_seconds": round(seconds, 4),
                  "first_seconds": round(seconds, 4)})
(target / "times.jsonl").write_text("".join(json.dumps(row) + "\n" for row in times))
(target / "meta.json").write_text(json.dumps({"system": args.name, "device": args.device, "threads": args.threads,
                                              "parameters": sum(p.numel() for p in model.parameters())}, indent=1) + "\n")
print("RUN_DONE", args.name, len(times))
