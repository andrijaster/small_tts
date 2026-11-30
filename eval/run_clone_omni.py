"""OmniVoice (k2-fsa; weights under a non-commercial licence, used here for measurement only) reads the cloning
test: the voice is the reference recording with its text; the target text is in the target language.

python run_clone_omni.py --set clone_set.jsonl --output OUT [--device cuda:0] [--download]
"""
import argparse
import inspect
import json
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--set", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--download", action="store_true")
args = parser.parse_args()

import numpy as np
import soundfile as sf
import torch
from omnivoice import OmniVoice

NAMES = {"sr": "Serbian", "en": "English", "fr": "French", "zh": "Chinese", "de": "German", "es": "Spanish", "ru": "Russian",
         "ar": "Standard Arabic"}
device = "cpu" if args.download else args.device
model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=device, dtype=torch.float32 if device == "cpu" else torch.float16)
accepted = inspect.signature(model.generate).parameters
print("OMNI generate", list(accepted), flush=True)
rows = [json.loads(line) for line in open(args.set, encoding="utf-8")]
if args.download:
    raise SystemExit("DOWNLOADED omnivoice")
if args.limit:
    rows = rows[:args.limit]
target = args.output / "omnivoice"
prompts, times = {}, []


def read(row):
    if row["speaker"] not in prompts:
        prompts[row["speaker"]] = model.create_voice_clone_prompt(ref_audio=row["ref"], ref_text=row["ref_text"])
    extra = {"language": NAMES[row["lang"]]} if "language" in accepted else {}
    return np.asarray(model.generate(text=row["text"], voice_clone_prompt=prompts[row["speaker"]], **extra)[0], dtype=np.float32)


read(rows[0])
for row in rows:
    (target / row["lang"]).mkdir(parents=True, exist_ok=True)
    try:
        torch.manual_seed(0)
        start = time.perf_counter()
        wave = read(row)
        seconds = time.perf_counter() - start
    except Exception as error:
        print("FAILED omnivoice", row["id"], repr(error)[:200], flush=True)
        continue
    sf.write(target / row["lang"] / f"{row['id']}.wav", wave, 24000)
    times.append({"id": row["id"], "lang": row["lang"], "audio_seconds": round(len(wave) / 24000, 4), "synth_seconds": round(seconds, 4),
                  "first_seconds": round(seconds, 4)})
(target / "times.jsonl").write_text("".join(json.dumps(row) + "\n" for row in times))
(target / "meta.json").write_text(json.dumps({"system": "omnivoice", "device": args.device,
                                              "parameters": sum(p.numel() for p in model.parameters())}, indent=1) + "\n")
print("RUN_DONE omnivoice", len(times))
