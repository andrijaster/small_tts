"""How well does the model copy a voice it is given as one recording?

python scripts/clone_eval.py --checkpoint inference.pt --references REFS.jsonl --splits dev.clean test.clean
    --output DIR [--languages en sr de] [--speakers 60] [--keep 6]
For every speaker: the embedding of recording "a" is the voice; the model reads two sentences per language; the
audio is embedded again and compared with recording "b" of the same speaker (never given to the model) and with
the "b" recordings of all other speakers. Reported per language: similarity to the own speaker, to the other
speakers, how often the own speaker is the nearest of all, and how similar two real recordings of one speaker
are (the ceiling). Table voices are measured the same way as a floor ("somebody else"). Audio of --keep speakers
is written for listening.
"""
import argparse
import json
from pathlib import Path

import soundfile as sf
import torch

from tiny_voca.infer import load_model, speak_text
from tiny_voca.voice import VoiceEncoder

TEXTS = {"sr": ["Dobar dan, izvolite, kako mogu da vam pomognem?", "Vaša porudžbina je poslata juče i stiže sutra pre podne."],
         "en": ["Good morning, how can I help you today?", "Your package was sent yesterday and should arrive tomorrow before noon."],
         "fr": ["Bonjour, comment puis-je vous aider aujourd'hui ?", "Votre colis a été envoyé hier et arrivera demain avant midi."],
         "zh": ["你好，请问有什么可以帮您？", "您的包裹昨天已经寄出，明天中午之前就能到。"],
         "de": ["Guten Tag, wie kann ich Ihnen heute helfen?", "Ihr Paket wurde gestern verschickt und kommt morgen vor dem Mittag an."],
         "es": ["Buenos días, ¿en qué puedo ayudarle hoy?", "Su paquete fue enviado ayer y llegará mañana antes del mediodía."],
         "ru": ["Добрый день, чем я могу вам помочь?", "Ваша посылка была отправлена вчера и придёт завтра до полудня."],
         "ar": ["مرحبا، كيف يمكنني مساعدتك اليوم؟", "تم إرسال طلبك أمس وسيصل غدا قبل الظهر."]}
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--references", type=Path, required=True)
parser.add_argument("--splits", nargs="+", default=["dev.clean", "test.clean"])
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--languages", nargs="+", default=["en", "sr"])
parser.add_argument("--speakers", type=int, default=60)
parser.add_argument("--keep", type=int, default=6)
parser.add_argument("--device", default="cuda")
parser.add_argument("--tag", default="unseen")
args = parser.parse_args()
clips = {}
for line in open(args.references, encoding="utf-8"):
    d = json.loads(line)
    if d["split"] in args.splits:
        clips.setdefault(d["speaker"], {})[d["clip"]] = d["path"]
speakers = sorted((s for s, c in clips.items() if len(c) == 2), key=int)
speakers = speakers[::max(1, len(speakers) // args.speakers)][:args.speakers]
encoder = VoiceEncoder(args.device)
model = load_model(args.checkpoint, args.device, check_frontend=False)
rate = model.config.sample_rate
given = torch.stack([encoder.reference(clips[s]["a"]) for s in speakers])       # what the model hears
truth = torch.stack([encoder.reference(clips[s]["b"]) for s in speakers])       # what it is compared with
args.output.mkdir(parents=True, exist_ok=True)
eye = torch.eye(len(speakers), dtype=torch.bool)
real = given @ truth.T
report = {"tag": args.tag, "checkpoint": str(args.checkpoint), "speakers": len(speakers),
          "real_same_speaker": round(float(real[eye].mean()), 4), "real_other_speaker": round(float(real[~eye].mean()), 4),
          "real_nearest_is_own": round(float((real.argmax(1) == torch.arange(len(speakers))).float().mean()), 4), "languages": {}}


def embed_spoken(text, language, **voice):
    wave, _ = speak_text(model, text, lang=language, **voice)
    return encoder.embed(wave, rate)[0].cpu(), wave


for language in args.languages:
    made = []
    for number, speaker in enumerate(speakers):
        parts = []
        for k, text in enumerate(TEXTS[language]):
            vector, wave = embed_spoken(text, language, voice="klon", clone=given[number])
            parts.append(vector)
            if number < args.keep:
                sf.write(args.output / f"{args.tag}_{speaker}_{language}_{k}.wav", wave.clamp(-1, 1).numpy(), rate)
                if k == 0 and language == args.languages[0]:
                    original, original_rate = sf.read(clips[speaker]["a"], dtype="float32")
                    sf.write(args.output / f"{args.tag}_{speaker}_uzor.wav", original, original_rate)
        made.append(torch.nn.functional.normalize(torch.stack(parts).mean(0), dim=0))
    made = torch.stack(made)
    similarity = made @ truth.T
    table = {}
    for name in sorted({s.rsplit("_", 1)[0] for s in model.config.speakers if not s.startswith("klon_")}):
        if f"{name}_{language}" in model.config.speakers:
            vector = torch.nn.functional.normalize(torch.stack([embed_spoken(t, language, voice=name)[0] for t in TEXTS[language]]).mean(0), dim=0)
            table[name] = round(float((vector @ truth.T).mean()), 4)
    report["languages"][language] = {
        "clone_to_own_speaker": round(float(similarity[eye].mean()), 4), "clone_to_other_speakers": round(float(similarity[~eye].mean()), 4),
        "nearest_is_own": round(float((similarity.argmax(1) == torch.arange(len(speakers))).float().mean()), 4),
        "own_in_top5": round(float((similarity.argsort(1, descending=True)[:, :5] == torch.arange(len(speakers))[:, None]).any(1).float().mean()), 4),
        "clone_to_given_recording": round(float((made * given).sum(-1).mean()), 4), "table_voice_to_speakers": table}
    print("CLONE_EVAL", args.tag, language, json.dumps(report["languages"][language]), flush=True)
(args.output / f"report_{args.tag}.json").write_text(json.dumps(report, indent=2) + "\n")
print("CLONE_EVAL_DONE", args.tag, json.dumps({k: v for k, v in report.items() if k != "languages"}))
