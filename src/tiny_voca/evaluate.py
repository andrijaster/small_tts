"""Free-running evaluation of a checkpoint. Cloud only.

For training sentences (memorisation), held-out sentences (generalisation) and
new sentences that are in no split, synthesise speech from TEXT ALONE (predicted
durations, pitch, voicing and energy), then

* transcribe generated and recorded audio with an ASR service or model
  (Soniox or multilingual Whisper, told the language of each clip) and compare
  word and character error rates (the ASR model is an external evaluation tool, never part of the
  TTS model),
* compare timing, pitch statistics and a DTW-aligned log-mel distance with the
  recording,
* re-run the front end on the raw text and verify it reproduces the annotated
  tokens (preparation/inference consistency),
* write WAV pairs and a report for listening.

Numbers here support a listening test; they do not replace one.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import torch

from .config import Config
from .data import AnnotatedDataset
from .infer import load_model, speak
from .losses import SpectralLoss
from .asr import Whisper, normalize, transcribe
from .text import language_of, phonemize

NOVEL_SENTENCES = {
    "en": (
        "The quick brown fox jumps over the lazy dog near the quiet river.",
        "Please remember to call your grandmother before the weekend starts.",
        "How many people are coming to the conference in September?",
        "I can't believe it's already half past nine; we should leave now!",
        "Tiny voca is a small text to speech model trained from scratch.",
        "After the storm passed, the mountain air felt fresh, clear, and surprisingly warm.",
        "Could you send me the report by Friday afternoon, please?",
        "She sells seashells by the seashore, and the shells she sells are surely seashells.",
    ),
    "sr": (
        "Dobar dan, kako ste danas i šta ima novo kod vas?",
        "Molim vas, pošaljite mi izveštaj do petka posle podne.",
        "Koliko ljudi dolazi na konferenciju u septembru?",
        "Ne mogu da verujem da je već pola deset; trebalo bi da krenemo!",
        "Ovo je mali model za pretvaranje teksta u govor, obučen od nule.",
        "Posle oluje je planinski vazduh bio svež, čist i iznenađujuće topao.",
        "Ljubazni fenjerdžija čađavog lica hoće da mi pokaže štos.",
        "Na vrh brda vrba mrda, a crni trn raste kraj tvrdog puta.",
    ),
    "fr": (
        "Bonjour, comment allez-vous aujourd'hui et quoi de neuf chez vous ?",
        "Pourriez-vous m'envoyer le rapport avant vendredi après-midi, s'il vous plaît ?",
        "Combien de personnes viennent à la conférence au mois de septembre ?",
        "Je n'arrive pas à croire qu'il est déjà neuf heures et demie ; il faut partir !",
        "Ceci est un petit modèle de synthèse vocale, entraîné à partir de zéro.",
        "Après l'orage, l'air de la montagne était frais, pur et étonnamment doux.",
        "Les enfants ont joué dans le jardin jusqu'au coucher du soleil.",
        "Un chasseur sachant chasser doit savoir chasser sans son chien.",
    ),
    "zh": (
        "你好，今天过得怎么样，最近有什么新鲜事吗？",
        "请你在星期五下午之前把报告发给我，好吗？",
        "九月份有多少人来参加这个会议？",
        "真不敢相信已经九点半了，我们得马上出发！",
        "这是一个从零开始训练的小型语音合成模型。",
        "暴风雨过后，山里的空气清新、干净，而且出奇地温暖。",
        "孩子们在花园里一直玩到太阳下山。",
        "四是四，十是十，十四是十四，四十是四十。",
    ),
    "de": (
        "Guten Tag, wie geht es Ihnen heute und was gibt es Neues bei Ihnen?",
        "Könnten Sie mir den Bericht bitte bis Freitagnachmittag schicken?",
        "Wie viele Leute kommen im September zu der Konferenz?",
        "Ich kann nicht glauben, dass es schon halb zehn ist; wir sollten jetzt gehen!",
        "Das ist ein kleines Modell für Sprachsynthese, das von Grund auf trainiert wurde.",
        "Nach dem Gewitter war die Bergluft frisch, klar und überraschend warm.",
        "Die Kinder haben im Garten gespielt, bis die Sonne unterging.",
        "Entschuldigung, wo finde ich hier in der Nähe eine Apotheke?",
    ),
    "es": (
        "Buenos días, ¿cómo está usted hoy y qué hay de nuevo por su casa?",
        "¿Podría enviarme el informe antes del viernes por la tarde, por favor?",
        "¿Cuántas personas vienen a la conferencia en septiembre?",
        "No puedo creer que ya sean las nueve y media; ¡deberíamos irnos ahora!",
        "Este es un pequeño modelo de síntesis de voz, entrenado desde cero.",
        "Después de la tormenta, el aire de la montaña era fresco, limpio y sorprendentemente cálido.",
        "Los niños jugaron en el jardín hasta que se puso el sol.",
        "Perdone, ¿dónde hay una farmacia cerca de aquí?",
    ),
    "ru": (
        "Добрый день, как вы сегодня поживаете и что у вас нового?",
        "Пожалуйста, пришлите мне отчёт до пятницы после обеда.",
        "Сколько человек приедет на конференцию в сентябре?",
        "Не могу поверить, что уже половина десятого; нам пора идти!",
        "Это небольшая модель синтеза речи, обученная с нуля.",
        "После грозы горный воздух был свежим, чистым и удивительно тёплым.",
        "Дети играли в саду, пока не зашло солнце.",
        "Извините, где здесь поблизости находится аптека?",
    ),
    "ar": (
        "مرحبا، كيف حالك اليوم وما الجديد عندك؟",
        "من فضلك، أرسل لي التقرير قبل يوم الجمعة بعد الظهر.",
        "كم شخصا سيحضر المؤتمر في شهر سبتمبر؟",
        "لا أصدق أن الساعة أصبحت التاسعة والنصف، يجب أن نذهب الآن!",
        "هذا نموذج صغير لتحويل النص إلى كلام، تم تدريبه من الصفر.",
        "بعد العاصفة كان هواء الجبل منعشا ونقيا ودافئا بشكل مفاجئ.",
        "لعب الأطفال في الحديقة حتى غربت الشمس.",
        "عفوا، أين أجد صيدلية قريبة من هنا؟",
    ),
}
SEMITONES = 12 / np.log(2)

def spread(indices, lengths, count):
    """``count`` items spread over the length distribution (deterministic)."""
    ordered = sorted(indices, key=lambda i: (lengths[i], i))
    if len(ordered) <= count:
        return ordered
    return [ordered[int(q * (len(ordered) - 1))] for q in np.linspace(0.1, 0.9, count)]


def dtw_distance(a, b):
    """Mean absolute log-mel difference along the best monotonic path; a, b are [mel, frames]."""
    import librosa
    from scipy.spatial.distance import cdist
    cost = cdist(a.T, b.T, metric="cityblock") / a.shape[0]
    _, path = librosa.sequence.dtw(C=cost)
    return float(cost[path[:, 0], path[:, 1]].mean())


def pcm16(wave):
    """Samples for a 16-bit file and the attenuation applied (dB, 0 if none).
    A clip that peaks above full scale is scaled down as a whole, never
    hard-clipped; the attenuation is reported, not hidden."""
    wave = np.asarray(wave, dtype=np.float64)
    peak = float(np.abs(wave).max()) if wave.size else 0.0
    if peak <= 1.0:
        return wave, 0.0
    return wave / peak, round(20 * float(np.log10(peak)), 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True, help="Directory with train/validation/test.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    parser.add_argument("--train-subset", type=int, help="Restrict 'train' examples to the first N balanced rows (the --subset used in training)")
    parser.add_argument("--per-voice", type=int, default=4)
    parser.add_argument("--novel", type=int, default=8, help="New sentences per language")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--asr", choices=("soniox", "whisper"), default="soniox", help="Soniox (Whisper for clips it fails on) or Whisper only")
    parser.add_argument("--asr-model", default="openai/whisper-large-v3", help="The multilingual Whisper model (fallback or --asr whisper)")
    parser.add_argument("--no-asr", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--pitch-range", type=float, default=1.0, help="Inference pitch-range setting under test (1 = as predicted)")
    args = parser.parse_args()
    import soundfile as sf
    from .train import balanced_indices
    model = load_model(args.checkpoint, args.device)
    c = model.config
    checkpoint_step = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["step"]
    spectral = SpectralLoss(c.sample_rate)
    audio_dir = args.output / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    datasets = {split: AnnotatedDataset(args.annotations / (split + ".jsonl"), c, cache=False) for split in args.splits}
    known_texts = set()
    for split in ("train", "validation", "test"):
        manifest = args.annotations / (split + ".jsonl")
        if manifest.exists():
            known_texts |= {json.loads(line)["text_hash"] for line in manifest.read_text(encoding="utf-8").split("\n") if line.strip()}

    jobs = []
    for split, dataset in datasets.items():
        candidates = list(range(len(dataset)))
        if split == "train" and args.train_subset:
            candidates = balanced_indices(dataset, args.train_subset)
        for voice in c.speakers:
            chosen = spread([i for i in candidates if dataset.rows[i]["speaker"] == voice], dataset.lengths, args.per_voice)
            jobs += [{"group": split, "voice": voice, "index": i, "id": dataset.rows[i]["id"], "text": dataset.rows[i]["text"]} for i in chosen]
    for voice in c.speakers:
        for number, text in enumerate(NOVEL_SENTENCES[language_of(voice)][:args.novel]):
            if hashlib.sha256(text.strip().encode()).hexdigest() in known_texts:
                raise ValueError("a 'novel' sentence is part of the dataset")
            jobs.append({"group": "novel", "voice": voice, "index": None, "id": f"novel{number:02d}_{voice}", "text": text})

    samples = []
    for job in jobs:
        wave, phones, details = speak(model, job["text"], job["voice"], speed=args.speed, seed=args.seed, pitch_range=args.pitch_range)
        wave = wave.numpy()
        generated_path = audio_dir / f"{job['id']}-generated.wav"
        samples_out, attenuation = pcm16(wave)
        sf.write(generated_path, samples_out, c.sample_rate, subtype="PCM_16")
        prediction = details["prosody"][0].float().cpu()
        voiced = prediction[:, 1] > 0
        record = {**{k: job[k] for k in ("group", "voice", "id", "text")}, "phonemes": " ".join(phones.symbols),
                  "generated": generated_path.name, "generated_seconds": round(len(wave) / c.sample_rate, 3),
                  "peak": round(float(np.abs(wave).max()), 4), "rms": round(float(np.sqrt(np.mean(wave ** 2))), 4),
                  "attenuated_db": attenuation,
                  "generated_voiced_fraction": round(float(voiced.float().mean()), 3),
                  "generated_pitch_mean_hz": round(float(c.pitch_reference_hz * prediction[voiced, 0].mean().exp()), 1) if voiced.any() else None,
                  "generated_pitch_std_semitones": round(float(SEMITONES * prediction[voiced, 0].std()), 2) if int(voiced.sum()) > 1 else None}
        if job["index"] is not None:
            dataset = datasets[job["group"]]
            row, item = dataset.rows[job["index"]], dataset[job["index"]]
            reference = item["wave"].numpy()
            reference_path = audio_dir / f"{job['id']}-reference.wav"
            sf.write(reference_path, pcm16(reference)[0], c.sample_rate, subtype="PCM_16")
            trusted = (item["prosody"][:, 1] > 0.5) & (item["pitch_trusted"] > 0.5)
            with torch.no_grad():
                mel_generated = spectral.log_mel(torch.from_numpy(wave)[None])[0].numpy()
                mel_reference = spectral.log_mel(item["wave"][None])[0].numpy()
            predicted_durations = details["durations"][0].cpu().tolist()
            record.update(
                reference=reference_path.name, reference_seconds=round(len(reference) / c.sample_rate, 3),
                tokens_match_annotation=list(phones.ids) == row["tokens"],
                duration_ratio=round(len(wave) / len(reference), 3),
                pause_frames_generated=int(sum(d for d, t in zip(predicted_durations, phones.ids) if not bool(model.phone_tokens[t]))),
                pause_frames_reference=int(sum(d for d, t in zip(row["durations"], row["tokens"]) if not bool(model.phone_tokens[t]))),
                pause_ratio=round(sum(d for d, t in zip(predicted_durations, phones.ids) if not bool(model.phone_tokens[t]))
                                  / max(1, sum(d for d, t in zip(row["durations"], row["tokens"]) if not bool(model.phone_tokens[t]))), 3),
                reference_voiced_fraction=round(float((item["prosody"][:, 1] > 0.5).float().mean()), 3),
                reference_pitch_mean_hz=round(float(c.pitch_reference_hz * item["prosody"][trusted, 0].mean().exp()), 1) if trusted.any() else None,
                reference_pitch_std_semitones=round(float(SEMITONES * item["prosody"][trusted, 0].std()), 2) if int(trusted.sum()) > 1 else None,
                mel_dtw=round(dtw_distance(mel_generated, mel_reference), 4))
        samples.append(record)
        print(json.dumps({"synthesised": record["id"], "seconds": record["generated_seconds"]}), flush=True)

    if not args.no_asr:
        import jiwer
        whisper = Whisper(args.asr_model, args.device) if args.asr == "whisper" else None
        heard = {}
        for language in sorted({language_of(record["voice"]) for record in samples}):
            paths = [audio_dir / record[kind] for record in samples if language_of(record["voice"]) == language
                     for kind in ("generated", "reference") if kind in record]
            texts, engines = transcribe(paths, language, args.asr, whisper=whisper, whisper_model=args.asr_model, device=args.device)
            heard.update({path.name: (text, engine) for path, text, engine in zip(paths, texts, engines)})
        for record in samples:
            truth = normalize(record["text"])
            for kind in ("generated", "reference"):
                if kind in record:
                    hypothesis, record[kind + "_asr_engine"] = heard[record[kind]]
                    record[kind + "_transcript"] = hypothesis
                    record[kind + "_wer"] = round(float(jiwer.wer(truth, normalize(hypothesis) or "<empty>")), 4)
                    record[kind + "_cer"] = round(float(jiwer.cer(truth, normalize(hypothesis) or "-")), 4)
            print(json.dumps({"transcribed": record["id"], "generated_wer": record.get("generated_wer"), "reference_wer": record.get("reference_wer")}), flush=True)

    def mean(group, voice, key):
        values = [s[key] for s in samples if s["group"] == group and s["voice"] in voice and s.get(key) is not None]
        return round(float(np.mean(values)), 4) if values else None
    summary = {}
    for group in sorted({s["group"] for s in samples}):
        summary[group] = {}
        for label, voices in (("all", c.speakers), *((v, (v,)) for v in c.speakers)):
            summary[group][label] = {"samples": sum(s["group"] == group and s["voice"] in voices for s in samples),
                                     **{key: mean(group, voices, key) for key in
                                        ("generated_wer", "reference_wer", "generated_cer", "reference_cer", "duration_ratio", "pause_ratio", "mel_dtw", "generated_pitch_std_semitones",
                                         "reference_pitch_std_semitones", "generated_voiced_fraction", "reference_voiced_fraction")}}
    mismatched = [s["id"] for s in samples if s.get("tokens_match_annotation") is False]
    report = {"tag": args.tag, "checkpoint": str(args.checkpoint), "step": checkpoint_step,
              "inference_parameters": sum(p.numel() for p in model.parameters()), "asr": None if args.no_asr else args.asr, "asr_model": None if args.no_asr else args.asr_model,
              "note": "generated audio is free-running: text in, predicted durations/pitch/voicing/energy",
              "settings": {"speed": args.speed, "pitch_range": args.pitch_range, "seed": args.seed},
              "frontend_token_mismatches": mismatched, "summary": summary, "samples": samples}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "frontend_token_mismatches": len(mismatched)}, indent=1))


if __name__ == "__main__":
    main()
