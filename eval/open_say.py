"""A model reads the common test sentences with a chosen voice per language, in the layout score.py reads.

python open_say.py --checkpoint inference.pt --name NAME --texts texts.jsonl --output OUT --voices sr=VOICE en=VOICE ... [--limit 40] [--skip 40]
``--voices all=VOICE`` gives one voice to every language. Whole sentences on the processor (no word-by-word run,
so the first-audio column of score.py is empty for these systems). A voice may read a language it has no recordings
in: the model keeps voice and language in separate tables.
"""
import argparse
import json
import os
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--name", required=True)
parser.add_argument("--texts", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--voices", nargs="+", required=True)
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--skip", type=int, default=0, help="Leave out the first sentences of every language (those used while the model was developed)")
parser.add_argument("--threads", type=int, default=4)
args = parser.parse_args()
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = str(args.threads)

import soundfile as sf
import torch

from tiny_voca.config import Config
from tiny_voca.infer import speak_text
from tiny_voca.model import TinyVoca
from tiny_voca.text import LANGUAGES, voice_of

torch.set_num_threads(args.threads)
# Every voice in every language: a condition is only a pair of rows (voice table, language table), so the pairs
# that had no recordings are added to the list of conditions here, at the end; no weight changes.
state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
known = list(state["config"]["speakers"])
state["config"]["speakers"] = known + [f"{voice}_{language}" for voice in dict.fromkeys(voice_of(name) for name in known) for language in LANGUAGES
                                       if f"{voice}_{language}" not in known]
if state["config"].get("pitch_offsets"):
    state["config"]["pitch_offsets"] = list(state["config"]["pitch_offsets"]) + [0.0] * (len(state["config"]["speakers"]) - len(known))
model = TinyVoca(Config.from_dict(state["config"]))
model.load_state_dict(state["model"], strict=True)
model.eval()
rate = model.config.sample_rate
voices = dict(item.split("=", 1) for item in args.voices)
rows = [json.loads(line) for line in open(args.texts, encoding="utf-8")]
target = args.output / args.name
target.mkdir(parents=True, exist_ok=True)
times = []
with torch.inference_mode():
    for language in dict.fromkeys(row["lang"] for row in rows):
        voice = voices.get(language, voices.get("all"))
        if voice is None:
            continue
        part = [row for row in rows if row["lang"] == language][args.skip:args.skip + args.limit if args.limit else None]
        (target / language).mkdir(exist_ok=True)
        audio = spent = 0.0
        for row in part:
            try:
                start = time.perf_counter()
                wave, _ = speak_text(model, row["text"], voice, lang=language)
                seconds = time.perf_counter() - start
            except Exception as error:
                print("FAILED", args.name, row["id"], repr(error)[:200], flush=True)
                continue
            sf.write(target / language / f"{row['id']}.wav", wave.clamp(-1, 1).numpy(), rate)
            times.append({"id": row["id"], "lang": language, "audio_seconds": round(len(wave) / rate, 4), "synth_seconds": round(seconds, 4), "first_seconds": 0.0})
            audio += len(wave) / rate
            spent += seconds
        print("READ", args.name, language, voice, len(part), "sentences,", round(audio / max(spent, 1e-9), 1), "x real time", flush=True)
(target / "times.jsonl").write_text("".join(json.dumps(row) + "\n" for row in times))
(target / "meta.json").write_text(json.dumps({"system": args.name, "threads": args.threads, "voices": voices, "parameters": sum(p.numel() for p in model.parameters()),
                                              "file_bytes": os.path.getsize(args.checkpoint)}, indent=1) + "\n")
print("RUN_DONE", args.name)
