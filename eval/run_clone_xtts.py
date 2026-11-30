"""XTTS-v2 (Coqui; weights under the non-commercial CPML licence, used here for measurement only) reads the
cloning test: the voice is the reference recording, the text is in the target language. No Serbian.

python run_clone_xtts.py --set clone_set.jsonl --output OUT [--device cuda] [--download]
"""
import argparse
import json
import os
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--set", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--device", default="cuda")
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--download", action="store_true")
args = parser.parse_args()
os.environ["COQUI_TOS_AGREED"] = "1"

import numpy as np
import soundfile as sf
import torch
from TTS.api import TTS

CODES = {"en": "en", "fr": "fr", "de": "de", "es": "es", "ru": "ru", "zh": "zh-cn", "ar": "ar"}
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
if args.download:
    raise SystemExit("DOWNLOADED xtts")
tts = tts.to(args.device)
rows = [row for row in map(json.loads, open(args.set, encoding="utf-8")) if row["lang"] in CODES]
if args.limit:
    rows = rows[:args.limit]
target = args.output / "xtts_v2"
times = []
tts.tts(text="Good morning.", speaker_wav=rows[0]["ref"], language="en")
for row in rows:
    (target / row["lang"]).mkdir(parents=True, exist_ok=True)
    try:
        torch.manual_seed(0)
        start = time.perf_counter()
        wave = np.asarray(tts.tts(text=row["text"], speaker_wav=row["ref"], language=CODES[row["lang"]]), dtype=np.float32)
        seconds = time.perf_counter() - start
    except Exception as error:
        print("FAILED xtts", row["id"], repr(error)[:200], flush=True)
        continue
    sf.write(target / row["lang"] / f"{row['id']}.wav", wave, 24000)
    times.append({"id": row["id"], "lang": row["lang"], "audio_seconds": round(len(wave) / 24000, 4), "synth_seconds": round(seconds, 4),
                  "first_seconds": round(seconds, 4)})
(target / "times.jsonl").write_text("".join(json.dumps(row) + "\n" for row in times))
(target / "meta.json").write_text(json.dumps({"system": "xtts_v2", "device": args.device,
                                              "parameters": sum(p.numel() for p in tts.synthesizer.tts_model.parameters())}, indent=1) + "\n")
print("RUN_DONE xtts_v2", len(times))
