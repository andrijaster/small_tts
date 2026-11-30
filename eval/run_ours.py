"""Our model reads the common test sentences on the processor, the same way as the baselines (run_small.py).

python run_ours.py --checkpoint inference.pt --name NAME --voice anna --texts texts.jsonl --output OUT [--threads 1]
Two measurements per sentence: the whole sentence at once (seconds of computing), and the same sentence fed word
by word as a language model would write it (computing time until the first piece of audio; waiting for the words
themselves is not counted).
"""
import argparse
import json
import os
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--name", required=True)
parser.add_argument("--voice", required=True)
parser.add_argument("--texts", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--threads", type=int, default=1)
parser.add_argument("--limit", type=int, default=0)
args = parser.parse_args()
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = str(args.threads)

import soundfile as sf
import torch

from tiny_voca.infer import TextStream, load_model, speak_text

torch.set_num_threads(args.threads)
model = load_model(args.checkpoint, "cpu", check_frontend=False)
rate = model.config.sample_rate
rows = [json.loads(line) for line in open(args.texts, encoding="utf-8")]
target = args.output / args.name
target.mkdir(parents=True, exist_ok=True)
times = []
meta = {"system": args.name, "threads": args.threads, "voice": args.voice, "parameters": sum(p.numel() for p in model.parameters()),
        "file_bytes": os.path.getsize(args.checkpoint)}


def live(text, language):
    """Computing seconds until the first audio when the text arrives word by word."""
    stream, spent = TextStream(model, args.voice, lang=language), 0.0
    for word in text.split(" "):
        start = time.perf_counter()
        chunks = list(stream.feed(word + " "))
        spent += time.perf_counter() - start
        if chunks:
            return spent
    start = time.perf_counter()
    list(stream.close())
    return spent + time.perf_counter() - start


with torch.inference_mode():
    for language in dict.fromkeys(row["lang"] for row in rows):
        part = [row for row in rows if row["lang"] == language]
        if args.limit:
            part = part[:args.limit]
        speak_text(model, part[0]["text"], args.voice, lang=language)          # warm-up: dictionaries and helpers of the language
        live(part[0]["text"], language)
        (target / language).mkdir(exist_ok=True)
        audio = spent = 0.0
        for row in part:
            try:
                start = time.perf_counter()
                wave, _ = speak_text(model, row["text"], args.voice, lang=language)
                seconds = time.perf_counter() - start
                first = live(row["text"], language)
            except Exception as error:
                print("FAILED", args.name, row["id"], repr(error)[:200], flush=True)
                continue
            sf.write(target / language / f"{row['id']}.wav", wave.clamp(-1, 1).numpy(), rate)
            times.append({"id": row["id"], "lang": language, "audio_seconds": round(len(wave) / rate, 4), "synth_seconds": round(seconds, 4),
                          "first_seconds": round(first, 4)})
            audio += len(wave) / rate
            spent += seconds
        print("READ", args.name, language, len(part), "sentences,", round(audio / max(spent, 1e-9), 1), "x real time", flush=True)
(target / "times.jsonl").write_text("".join(json.dumps(row) + "\n" for row in times))
(target / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
print("RUN_DONE", args.name)
