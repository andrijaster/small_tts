"""A new voice from recordings in ONE language, by learning only its row of the voice tables.

python scripts/finetune_voice.py --checkpoint BASE/inference.pt --annotations ANN --config ANN_CONFIG.json
    --output DIR [--minutes 1 5 0] [--steps 400] [--speakers N] [--asr]

The model is frozen. For a speaker with annotated recordings in one language (conditions ``<voice>_<language>`` of
the annotation run), a new voice is added to the model for all its languages and only the two rows that stand
for that voice (token level and frame level, 2 x channels numbers) are trained on the reconstruction and
prosody losses. Voice and language are apart in the model, so the voice should carry over to the languages the
speaker never spoke, with the pronunciation the model already has.

Measured for every speaker, amount of audio (--minutes; 0 = all) and language: speaker similarity (WavLM
x-vector) between what the model says and held-out recordings of the speaker, against the other speakers of the
experiment and against the model's own table voices; with --asr the word error rate (Soniox) of the new voice
and of the table voices on the same sentences. Writes report.json, audio of the first --keep speakers and the
inference checkpoints of the largest amount (one voice each).
"""
import argparse
import json
from pathlib import Path
import random
import time

import soundfile as sf
import torch

from tiny_voca.config import CHECKPOINT_FORMAT, Config
from tiny_voca.data import AnnotatedDataset, collate
from tiny_voca.evaluate import NOVEL_SENTENCES
from tiny_voca.infer import speak
from dataclasses import replace

from tiny_voca.model import TinyVoca
from tiny_voca.text import LANGUAGES, language_of, voice_of
from tiny_voca.losses import Discriminators, discriminator_loss, generator_gan_loss
from tiny_voca.train import WEIGHTS, TrainingSystem, crops, load_compatible
from tiny_voca.voice import VoiceEncoder, VoiceLoss

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--annotations", type=Path, required=True)
parser.add_argument("--config", type=Path, required=True, help="Configuration the annotations were made with")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--minutes", type=float, nargs="+", default=[1.0, 5.0, 0.0])
parser.add_argument("--steps", type=int, default=400)
parser.add_argument("--learning-rate", type=float, default=0.005)
parser.add_argument("--batch-frames", type=int, default=9000)
parser.add_argument("--mode", choices=("rows", "timbre", "donor", "acoustic", "all"), default="rows", help="What is trained besides the voice rows: nothing; "
                    "the acoustic layers and the vocoder (timbre; intonation stays the model's); those and the prosody layers; or the whole model")
# donor: rhythm and intonation are those of the table voice nearest in pitch (its rows are copied and stay fixed), moved to the
# speaker's pitch by one offset; only the acoustic layers and the vocoder learn the speaker (the timbre).
parser.add_argument("--critics", type=Path, help="Training checkpoint (last.pt) with the discriminators: fine-tune with the adversarial and "
                    "feature-matching terms of the main training, which keep the sound from turning smooth and buzzy")
parser.add_argument("--gan-ratio", type=float, default=0.7)
parser.add_argument("--net-lr", type=float, default=0.0001, help="Learning rate of the layers that --mode opens")
parser.add_argument("--voice-ratio", type=float, default=0.0, help="Speaker-similarity loss towards the speaker's training recordings: its "
                    "gradient at the waveform as a fraction of the reconstruction gradient (0.3 in the main training)")
parser.add_argument("--speakers", type=int, default=0, help="Use the first N speakers only")
parser.add_argument("--languages", nargs="+", default=list(LANGUAGES))
parser.add_argument("--sentences", type=int, default=4)
parser.add_argument("--keep", type=int, default=4)
parser.add_argument("--keep-all", action="store_true", help="Write the audio of the kept speakers for every amount of recordings, not only the last")
parser.add_argument("--asr", action="store_true")
parser.add_argument("--transfer", type=Path, help="Annotation folder of the table voices: their texts in the OTHER languages are spoken "
                    "with the new voice (free-running, no recording of the speaker exists) and pulled to the speaker's embedding")
parser.add_argument("--transfer-config", type=Path)
parser.add_argument("--transfer-ratio", type=float, default=0.3)
parser.add_argument("--transfer-batch", type=int, default=6)
parser.add_argument("--device", default="cuda")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
device = args.device
args.output.mkdir(parents=True, exist_ok=True)
state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
base_config = dict(state["config"])
annotation_config = Config.from_dict(json.loads(args.config.read_text()))
train = AnnotatedDataset(args.annotations / "train.jsonl", annotation_config, cache=True)
held = AnnotatedDataset(args.annotations / "test.jsonl", annotation_config, cache=False)
voices = list(dict.fromkeys(voice_of(name) for name in annotation_config.speakers))
voices = voices[:args.speakers] if args.speakers else voices
source = {voice_of(name): language_of(name) for name in annotation_config.speakers}        # the language each speaker was recorded in
encoder = VoiceEncoder(device)
rate, hop = annotation_config.sample_rate, annotation_config.hop


def real_voice(dataset, voice, half=None):
    """Mean embedding of the recordings of ``voice`` in ``dataset`` (``half``: every second one, 0 or 1)."""
    rows = [i for i, row in enumerate(dataset.rows) if voice_of(row["speaker"]) == voice]
    rows = rows if half is None else rows[half::2]
    total = torch.zeros(encoder.size)
    for i in rows:
        total += encoder.embed(dataset[i]["wave"], rate)[0].cpu()
    return torch.nn.functional.normalize(total, dim=0)


truth = torch.stack([real_voice(held, voice) for voice in voices])
halves = torch.stack([real_voice(held, voice, 0) for voice in voices]) @ torch.stack([real_voice(held, voice, 1) for voice in voices]).T
eye = torch.eye(len(voices), dtype=torch.bool)
report = {"checkpoint": str(args.checkpoint), "step": int(state["step"]), "speakers": voices, "recorded_in": source, "steps": args.steps,
          "learning_rate": args.learning_rate, "mode": args.mode, "net_lr": args.net_lr, "voice_ratio": args.voice_ratio, "gan_ratio": args.gan_ratio if args.critics else 0.0, "transfer_ratio": args.transfer_ratio if args.transfer else 0.0, "trained_numbers_per_voice": 2 * base_config["channels"],
          "real_same_speaker": round(float(halves[eye].mean()), 4), "real_other_speaker": round(float(halves[~eye].mean()), 4) if len(voices) > 1 else None,
          "runs": []}
texts = {language: list(NOVEL_SENTENCES[language][:args.sentences]) for language in args.languages}
spoken = []          # (path, language, text, kind) for the word error rate
last_spread = {}     # language -> predicted pitch movement (semitones) of the voice measured last


def measure(model, name, tag, keep):
    """language -> embedding of what ``name`` says; audio is written when ``keep``."""
    made, spreads = {}, {}
    for language in args.languages:
        parts = []
        for k, text in enumerate(texts[language]):
            wave, _, details = speak(model, text, f"{name}_{language}")
            pitch = details["prosody"][0]
            spreads.setdefault(language, []).append(float(pitch[pitch[:, 1] > 0, 0].std()) * 17.31)      # semitones
            parts.append(encoder.embed(wave, rate)[0].cpu())
            if keep:
                path = args.output / f"{tag}_{language}_{k}.wav"
                sf.write(path, wave.clamp(-1, 1).numpy(), rate)
                spoken.append((str(path), language, text, tag))
        made[language] = torch.nn.functional.normalize(torch.stack(parts).mean(0), dim=0)
    last_spread.clear()
    last_spread.update({language: round(sum(values) / len(values), 2) for language, values in spreads.items()})
    return made


base = TinyVoca(Config.from_dict(base_config)).to(device).eval()
base.load_state_dict(state["model"])
table = {name: measure(base, name, f"tabela_{name}", True) for name in dict.fromkeys(voice_of(s) for s in base_config["speakers"])}
report["table_voice_pitch_spread"] = {}
for name in table:
    measure(base, name, f"tabela_{name}", False)
    report["table_voice_pitch_spread"][name] = dict(last_spread)
report["table_voice_to_speakers"] = {name: {language: round(float((vector @ truth.T).mean()), 4) for language, vector in made.items()} for name, made in table.items()}
weights = {**WEIGHTS, "mel_head": 0.0}          # the auxiliary mel head is not part of an inference checkpoint
judge = VoiceLoss(rate).to(device) if args.voice_ratio > 0 or args.transfer else None
critic_state = torch.load(args.critics, map_location=device, weights_only=True)["critics"] if args.critics else None
other, other_rows = None, []
if args.transfer:
    other = AnnotatedDataset(args.transfer / "train.jsonl", Config.from_dict(json.loads(args.transfer_config.read_text())), cache=False)
    pick = random.Random(args.seed + 1)
    by_language = {}
    for i, row in enumerate(other.rows):
        if 150 <= row["frames"] <= 420:          # about 1.6 to 4.5 seconds: long enough to carry a voice, short enough for a batch
            by_language.setdefault(language_of(row["speaker"]), []).append(i)
    other_rows = {language: pick.sample(rows, min(400, len(rows))) for language, rows in by_language.items()}
for number, voice in enumerate(voices):
    rows = [i for i, row in enumerate(train.rows) if voice_of(row["speaker"]) == voice]
    random.Random(args.seed).shuffle(rows)
    seconds = [train.lengths[i] * hop / rate for i in rows]
    for minutes in args.minutes:
        chosen, total = [], 0.0
        for i, length in zip(rows, seconds):
            if minutes and total >= minutes * 60:
                break
            chosen.append(i)
            total += length
        speakers = tuple(base_config["speakers"]) + tuple(f"{voice}_{language}" for language in LANGUAGES)
        config = Config.from_dict({**base_config, "speakers": speakers, "pitch_offsets": tuple(base_config.get("pitch_offsets") or ()) + (0.0,) * len(LANGUAGES)
                                   if base_config.get("pitch_offsets") else ()})
        system = TrainingSystem(config).to(device)
        load_compatible(system.model, {k: v.to(device) for k, v in state["model"].items()})
        model = system.model
        system.eval()
        for parameter in system.parameters():
            parameter.requires_grad_(False)
        learned = [model.voices.weight, model.frame_voices.weight]
        condition = config.speakers.index(f"{voice}_{source[voice]}")
        donor = None
        if args.mode == "donor":
            # Predicted pitch of every table voice on the speaker's own sentences, against the pitch the speaker has.
            sample = collate([train[i] for i in sorted(chosen[:24], key=lambda i: train.lengths[i])], device)
            sung = (sample["prosody"][..., 1] > 0.5) & (sample["pitch_trusted"] > 0.5)
            recorded = float(sample["prosody"][..., 0][sung].median())
            best = None
            with torch.no_grad():
                for name in dict.fromkeys(voice_of(s) for s in base_config["speakers"]):
                    speakers = torch.full_like(sample["speakers"], config.speakers.index(f"{name}_{source[voice]}"))
                    ends = model.chunk_ends(sample["tokens"], sample["token_lengths"]) if config.chunk_words else None
                    hidden, token_mask = model.encode(sample["tokens"], sample["stress"], sample["token_lengths"], speakers, ends)
                    frames, frame_mask, _ = model.expand(hidden, sample["durations"], token_mask, speakers)
                    frame_ends = model.frame_ends(sample["durations"], ends, frames.shape[1]) if ends is not None else None
                    predicted = float(model.predict_prosody(frames, frame_mask, frame_ends)[1][..., 0].float()[sung].median())
                    if best is None or abs(recorded - predicted) < abs(recorded - best[1]):
                        best = (name, predicted)
                donor = best[0]
                row = int(model.voice_index[config.speakers.index(f"{donor}_{source[voice]}")])
                for weight in learned:
                    weight[-1] = weight[row]
                offsets = list(config.pitch_offsets or [0.0] * len(config.speakers))
                donor_offset = offsets[config.speakers.index(f"{donor}_{source[voice]}")]
                for language in LANGUAGES:          # each language keeps the donor's own offset, plus the move to the speaker's pitch
                    offsets[config.speakers.index(f"{voice}_{language}")] = round(
                        offsets[config.speakers.index(f"{donor}_{language}")] - donor_offset + recorded - best[1], 4)
                config = replace(config, pitch_offsets=tuple(offsets))
                model.config = config
                model.pitch_offset = torch.tensor(offsets, device=device)
        else:
            with torch.no_grad():
                for weight in learned:
                    weight[-1] = weight[:-1].mean(0)          # start between the voices the model has
            for weight in learned:
                weight.requires_grad_(True)
        network = []
        if args.mode != "rows":
            opened = ("acoustic_stack", "vocoder") if args.mode in ("timbre", "donor") else (
                "frame_position", "prosody_stack", "prosody_head", "prosody_projection", "acoustic_stack", "vocoder")
            network = [p for name, p in model.named_parameters() if (args.mode == "all" or name.startswith(opened)) and all(p is not w for w in learned)]
            for parameter in network:
                parameter.requires_grad_(True)
        rows_learned = learned if donor is None else []
        optimizer = torch.optim.Adam(([{"params": learned, "lr": args.learning_rate, "base": args.learning_rate}] if rows_learned else [])
                                     + ([{"params": network, "lr": args.net_lr, "base": args.net_lr}] if network else []))
        critics = critic_optimizer = None
        if args.critics:
            critics = Discriminators().to(device)
            critics.load_state_dict(critic_state)
            critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=args.net_lr, betas=(0.8, 0.99), weight_decay=0.0)
        torch.set_grad_enabled(True)          # a front end (the Russian stress model) switches gradients off for the whole process
        wanted = None
        if judge is not None:          # the voice of the recordings this run trains on
            total_vector = torch.zeros(encoder.size)
            for i in chosen[:60]:
                total_vector += encoder.embed(train[i]["wave"], rate)[0].cpu()
            wanted = torch.nn.functional.normalize(total_vector, dim=0).to(device)
        generator = torch.Generator().manual_seed(args.seed)
        started, first, last = time.monotonic(), None, None
        for step in range(args.steps):
            order = sorted((chosen[int(torch.randint(len(chosen), (1,), generator=generator))] for _ in range(48)), key=lambda i: train.lengths[i])
            picked, longest = [], 0
            for i in order:
                if picked and (len(picked) + 1) * train.lengths[i] > args.batch_frames:
                    break
                picked.append(i)
            batch = collate([train[i] for i in picked], device)
            batch["speakers"] = torch.full_like(batch["speakers"], condition)
            for group in optimizer.param_groups:
                group["lr"] = group["base"] * min(1.0, (step + 1) / 20) * 0.5 ** (step / max(args.steps / 3, 1))
            loss, terms, auxiliary = system.objective(batch, 0.0, weights, random_phase=True)
            reconstruction_norm = None
            if judge is not None:
                judged = judge(auxiliary["wave"], batch["frame_lengths"] * hop, torch.zeros_like(batch["speakers"]),
                               wanted[None].expand(len(batch["speakers"]), -1))
                if judged is not None:
                    distance = judged[0]
                    reconstruction_norm = torch.autograd.grad(auxiliary["reconstruction"], auxiliary["wave"], retain_graph=True)[0].norm().detach()
                    voice_norm = torch.autograd.grad(distance, auxiliary["wave"], retain_graph=True)[0].norm()
                    ramp = min(1.0, (step + 1) / 50)
                    loss = loss + (args.voice_ratio * ramp * reconstruction_norm / voice_norm.clamp_min(1e-12)).clamp(max=2000.0).detach() * distance
            if other is not None and args.voice_ratio <= 0:
                reconstruction_norm = torch.autograd.grad(auxiliary["reconstruction"], auxiliary["wave"], retain_graph=True)[0].norm().detach()
            if other is not None and reconstruction_norm is not None:
                # The other languages: texts and durations of the table voices, spoken by the new voice with the model's own
                # pitch and energy (as in use); only the speaker embedding of the result is judged.
                languages = [language for language in other_rows if language != source[voice]]
                picked_rows = []
                for _ in range(args.transfer_batch):
                    rows_of = other_rows[languages[int(torch.randint(len(languages), (1,), generator=generator))]]
                    picked_rows.append(rows_of[int(torch.randint(len(rows_of), (1,), generator=generator))])
                spoken_batch = collate([other[i] for i in picked_rows], device)
                speakers = torch.tensor([config.speakers.index(f"{voice}_{language_of(other.rows[i]['speaker'])}") for i in picked_rows], device=device)
                ends = model.chunk_ends(spoken_batch["tokens"], spoken_batch["token_lengths"]) if config.chunk_words else None
                hidden, token_mask = model.encode(spoken_batch["tokens"], spoken_batch["stress"], spoken_batch["token_lengths"], speakers, ends)
                frames, frame_mask, lengths = model.expand(hidden, spoken_batch["durations"], token_mask, speakers)
                frame_ends = model.frame_ends(spoken_batch["durations"], ends, frames.shape[1]) if ends is not None else None
                prosody_hidden, prediction = model.predict_prosody(frames, frame_mask, frame_ends)
                prediction = prediction.float()
                acoustic = model.decode(prosody_hidden, model.hard_prosody(prediction.detach()).to(prosody_hidden.dtype), frame_mask, frame_ends)
                pitch = prediction[..., 0].detach() + model.pitch_offset[speakers][:, None]
                wave = model.vocoder(acoustic, model.frequency(pitch), lengths, phase=2 * torch.pi * torch.rand(len(lengths), device=device))
                judged = judge(wave, lengths * hop, torch.zeros_like(speakers), wanted[None].expand(len(speakers), -1))
                if judged is not None:
                    voice_norm = torch.autograd.grad(judged[0], wave, retain_graph=True)[0].norm()
                    ramp = min(1.0, (step + 1) / 50)
                    loss = loss + (args.transfer_ratio * ramp * reconstruction_norm / voice_norm.clamp_min(1e-12)).clamp(max=2000.0).detach() * judged[0]
            if critics is not None:
                wave = auxiliary["wave"]
                fake, real, index = crops(wave, batch["wave"], batch["frame_lengths"] * hop, 8192, 2)
                critic_optimizer.zero_grad(set_to_none=True)
                discriminator = discriminator_loss(critics(real), critics(fake.detach()))
                discriminator.backward()
                torch.nn.utils.clip_grad_norm_(critics.parameters(), 10)
                critic_optimizer.step()
                critics.requires_grad_(False)
                with torch.no_grad():
                    real_features = critics(real)
                adversarial, matching = generator_gan_loss(real_features, critics(fake))
                gan = adversarial + 30.0 * matching
                reconstruction_gradient = torch.autograd.grad(auxiliary["reconstruction"], wave, retain_graph=True)[0].gather(1, index)
                gan_gradient = torch.autograd.grad(gan, wave, retain_graph=True)[0].gather(1, index)
                scale = (args.gan_ratio * min(1.0, (step + 1) / 50) * reconstruction_gradient.norm() / gan_gradient.norm().clamp_min(1e-12)).clamp(max=2000.0)
                loss = loss + scale.detach() * gan
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if critics is not None:
                critics.requires_grad_(True)
            torch.nn.utils.clip_grad_norm_(rows_learned + network, 10.0)
            for weight in rows_learned:
                weight.grad[:-1] = 0          # only the new voice moves
            optimizer.step()
            value = float(terms["mel"])
            first = value if first is None else first
            last = value if last is None else 0.9 * last + 0.1 * value
        spent = time.monotonic() - started
        keep = number < args.keep and (args.keep_all or minutes == args.minutes[-1])
        made = measure(model, voice, f"glas_{voice}_{minutes:g}min", keep)
        run = {"speaker": voice, "donor": donor, "minutes": minutes, "audio_minutes": round(total / 60, 2), "clips": len(chosen), "seconds": round(spent, 1),
               "mel_first": round(first, 4), "mel_last": round(last, 4), "trained_parameters": sum(p.numel() for p in network) + 2 * base_config["channels"],
               "languages": {}}
        for language, vector in made.items():
            similarity = vector @ truth.T
            run["languages"][language] = {"to_own_speaker": round(float(similarity[number]), 4), "pitch_spread": last_spread.get(language),
                                          "to_other_speakers": round(float(similarity[torch.arange(len(voices)) != number].mean()), 4) if len(voices) > 1 else None,
                                          "nearest_is_own": bool(similarity.argmax() == number)}
        report["runs"].append(run)
        recorded = [train[i]["prosody"] for i in chosen[:40]]
        run["recorded_pitch_spread"] = round(sum(float(p[(p[:, 1] > 0.5), 0].std()) * 17.31 for p in recorded) / len(recorded), 2)
        print("FT_VOICE", json.dumps({k: v for k, v in run.items() if k != "languages"}), "spread", dict(last_spread),
              {language: value["to_own_speaker"] for language, value in run["languages"].items()}, flush=True)
        if minutes == args.minutes[-1]:
            torch.save({"format_version": CHECKPOINT_FORMAT, "config": config.to_dict(), "step": int(state["step"]), "frontend": state["frontend"],
                        "annotation": state.get("annotation"), "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}},
                       args.output / f"glas_{voice}.pt")
summary = {}
for minutes in args.minutes:
    runs = [run for run in report["runs"] if run["minutes"] == minutes]
    summary[f"{minutes:g}"] = {language: {"to_own_speaker": round(sum(r["languages"][language]["to_own_speaker"] for r in runs) / len(runs), 4),
                                          "pitch_spread": round(sum(r["languages"][language]["pitch_spread"] or 0 for r in runs) / len(runs), 2),
                                          "to_other_speakers": round(sum(r["languages"][language]["to_other_speakers"] or 0 for r in runs) / len(runs), 4),
                                          "nearest_is_own": round(sum(r["languages"][language]["nearest_is_own"] for r in runs) / len(runs), 3)}
                               for language in args.languages}
    print("FT_SUMMARY minutes", minutes, json.dumps(summary[f"{minutes:g}"]), flush=True)
report["summary"] = summary
(args.output / "spoken.jsonl").write_text("".join(json.dumps({"path": path, "lang": language, "text": text, "tag": tag}, ensure_ascii=False) + "\n"
                                                    for path, language, text, tag in spoken), encoding="utf-8")       # for scoring later
if args.asr and spoken:
    import jiwer
    from tiny_voca.asr import normalize, transcribe
    errors = {}
    for language in args.languages:
        part = [item for item in spoken if item[1] == language]
        heard, _ = transcribe([item[0] for item in part], language, engine="soniox")
        for kind in ("tabela", "glas"):
            pairs = [(normalize(item[2]) or "-", normalize(text or "") or "-") for item, text in zip(part, heard) if item[3].startswith(kind)]
            if pairs:
                errors.setdefault(language, {})[kind] = {"sentences": len(pairs), "wer": round(float(jiwer.wer([a for a, _ in pairs], [b for _, b in pairs])), 4),
                                                         "cer": round(float(jiwer.cer([a for a, _ in pairs], [b for _, b in pairs])), 4)}
        print("FT_WER", language, json.dumps(errors.get(language)), flush=True)
    report["word_error"] = errors
(args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
print("FT_DONE", json.dumps({k: report[k] for k in ("real_same_speaker", "real_other_speaker", "table_voice_to_speakers")}))
