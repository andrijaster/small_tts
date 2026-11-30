"""Baseline systems of the comparison read the common test sentences on the processor.

python run_small.py --system piper|kokoro|mms --texts texts.jsonl --output OUT [--download] [--threads 1] [--limit N]
Writes OUT/<system>/<language>/<id>.wav and OUT/<system>/times.jsonl (one row per sentence: seconds of audio,
seconds of computing, seconds until the first piece of audio could be played). Loading a model and one warm-up
sentence per language are not counted. ``--download`` only fetches the models (on a node with internet).
"""
import argparse
import json
import os
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--system", required=True, choices=["piper", "kokoro", "mms"])
parser.add_argument("--texts", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--threads", type=int, default=1)
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--download", action="store_true")
args = parser.parse_args()
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = str(args.threads)

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download

PIPER = {"en": "en/en_US/lessac/medium/en_US-lessac-medium", "fr": "fr/fr_FR/siwis/medium/fr_FR-siwis-medium",
         "de": "de/de_DE/thorsten/medium/de_DE-thorsten-medium", "es": "es/es_ES/davefx/medium/es_ES-davefx-medium",
         "ru": "ru/ru_RU/irina/medium/ru_RU-irina-medium", "zh": "zh/zh_CN/huayan/medium/zh_CN-huayan-medium",
         "ar": "ar/ar_JO/kareem/medium/ar_JO-kareem-medium"}
KOKORO = {"en": ("a", "af_heart"), "es": ("e", "ef_dora"), "fr": ("f", "ff_siwis"), "zh": ("z", "zf_xiaoxiao")}
WARM = {"en": "Good morning, how are you today?", "fr": "Bonjour, comment allez-vous ?", "de": "Guten Tag, wie geht es Ihnen?",
        "es": "Buenos días, ¿cómo está usted?", "ru": "Добрый день, как у вас дела?", "zh": "你好，今天过得怎么样？", "ar": "مرحبا، كيف حالك اليوم؟"}


def piper_reader(language):
    from piper import PiperVoice
    model = hf_hub_download("rhasspy/piper-voices", PIPER[language] + ".onnx")
    hf_hub_download("rhasspy/piper-voices", PIPER[language] + ".onnx.json")
    if args.download:
        return None, {"file_bytes": os.path.getsize(model)}
    import onnxruntime
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = args.threads
    voice = PiperVoice.load(model)
    voice.session = onnxruntime.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])

    def read(text):
        start, first, parts, rate = time.perf_counter(), None, [], None
        for chunk in voice.synthesize(text):
            first = first or time.perf_counter() - start
            parts.append(chunk.audio_float_array)
            rate = chunk.sample_rate
        return np.concatenate(parts), rate, time.perf_counter() - start, first
    return read, {"voice": PIPER[language].rsplit("/", 1)[-1], "file_bytes": os.path.getsize(model)}


_kokoro = {}


def kokoro_reader(language):
    import torch
    from kokoro import KModel, KPipeline
    torch.set_num_threads(args.threads)
    code, name = KOKORO[language]
    if "model" not in _kokoro:
        _kokoro["model"] = KModel(repo_id="hexgrad/Kokoro-82M").to("cpu").eval()
    pipeline = KPipeline(lang_code=code, repo_id="hexgrad/Kokoro-82M", model=_kokoro["model"])
    pipeline.load_voice(name)
    if args.download:
        list(pipeline(WARM[language], voice=name))
        return None, {}

    def read(text):
        start, first, parts = time.perf_counter(), None, []
        for result in pipeline(text, voice=name):
            first = first or time.perf_counter() - start
            parts.append(result.audio.numpy())
        return np.concatenate(parts), 24000, time.perf_counter() - start, first
    return read, {"voice": name, "parameters": sum(p.numel() for p in _kokoro["model"].parameters())}


MMS = {"en": "eng", "fr": "fra", "de": "deu", "es": "spa", "ru": "rus", "ar": "ara"}


def mms_reader(language):
    import torch
    from transformers import VitsModel, VitsTokenizer
    torch.set_num_threads(args.threads)
    name = f"facebook/mms-tts-{MMS[language]}"
    tokenizer, model = VitsTokenizer.from_pretrained(name), VitsModel.from_pretrained(name).eval()
    roman = None
    if getattr(tokenizer, "is_uroman", False):       # some languages are read from a romanised text
        import uroman
        roman = uroman.Uroman()
    info = {"voice": name, "parameters": sum(p.numel() for p in model.parameters()), "romanised": roman is not None}
    if args.download:
        return None, info

    def read(text):
        start = time.perf_counter()
        if roman is not None:
            text = roman.romanize_string(text)
        torch.manual_seed(0)
        with torch.inference_mode():
            wave = model(**tokenizer(text, return_tensors="pt")).waveform[0].numpy()
        seconds = time.perf_counter() - start
        return wave, model.config.sampling_rate, seconds, seconds
    return read, info


readers = {"piper": (PIPER, piper_reader), "kokoro": (KOKORO, kokoro_reader), "mms": (MMS, mms_reader)}
languages, make = readers[args.system]
rows = [json.loads(line) for line in open(args.texts, encoding="utf-8")]
target = args.output / args.system
target.mkdir(parents=True, exist_ok=True)
meta, times = {"system": args.system, "threads": args.threads, "languages": {}}, []
for language in languages:
    part = [row for row in rows if row["lang"] == language]
    if args.limit:
        part = part[:args.limit]
    began = time.perf_counter()
    try:
        read, info = make(language)
    except Exception as error:          # the system cannot be set up for this language on this machine
        print("UNAVAILABLE", args.system, language, repr(error)[:300], flush=True)
        continue
    meta["languages"][language] = {**info, "load_seconds": round(time.perf_counter() - began, 2)}
    if read is None:
        print("DOWNLOADED", args.system, language, info, flush=True)
        continue
    read(WARM[language])
    (target / language).mkdir(exist_ok=True)
    audio = spent = 0.0
    for row in part:
        try:
            wave, rate, seconds, first = read(row["text"])
        except Exception as error:      # a sentence the system cannot read is counted as missing
            print("FAILED", args.system, row["id"], repr(error)[:200], flush=True)
            continue
        sf.write(target / language / f"{row['id']}.wav", wave, rate)
        times.append({"id": row["id"], "lang": language, "audio_seconds": round(len(wave) / rate, 4), "synth_seconds": round(seconds, 4),
                      "first_seconds": round(first, 4)})
        audio += len(wave) / rate
        spent += seconds
    print("READ", args.system, language, len(part), "sentences,", round(audio / max(spent, 1e-9), 1), "x real time", flush=True)
if not args.download:
    (target / "times.jsonl").write_text("".join(json.dumps(row) + "\n" for row in times))
    (target / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
print("RUN_DONE", args.system)
