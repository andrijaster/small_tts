"""Pitch level of cloned voices per language, set without training.

python clone_pitch_fix.py --checkpoint inference.pt --references refs.jsonl --output fixed.pt [--speakers 120]
The conditions a cloned voice speaks through (klon_<language>) have no pitch offset, and the model knows the usual
pitch of most languages only from its two table voices; clones come out higher than the speaker in some languages.
For speakers of the TRAINING split: median pitch of the reference recording (the tracker of the training data)
against the median pitch the model predicts for that voice in every language. The mean difference per language
becomes the pitch offset of klon_<language>. The checkpoint is written again with only the offsets changed.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import torch

SEMITONES = 12 / np.log(2)


def recorded(path):
    """Median log pitch (over 200 Hz) of the voiced frames of a recording, None when hardly voiced."""
    wave, _ = librosa.load(path, sr=24000)
    f0, voiced, _ = librosa.pyin(wave, fmin=50.0, fmax=600.0, sr=24000, frame_length=1024, hop_length=256, center=True, pad_mode="constant")
    f0 = f0[voiced & ~np.isnan(f0)]
    return float(np.median(np.log(f0 / 200.0))) if len(f0) >= 20 else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="train.clean.100")
    parser.add_argument("--speakers", type=int, default=120)
    parser.add_argument("--sentences", type=int, default=4)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    from tiny_voca.evaluate import NOVEL_SENTENCES
    from tiny_voca.infer import CLONE, load_model
    from tiny_voca.text import language_of, phonemize, voice_of
    from tiny_voca.voice import VoiceEncoder

    rows = [d for d in map(json.loads, open(args.references, encoding="utf-8")) if d["split"] == args.split and d["clip"] == "a"]
    rows = rows[::max(1, len(rows) // args.speakers)][:args.speakers]
    with ProcessPoolExecutor(args.workers) as pool:
        level = list(pool.map(recorded, [d["path"] for d in rows]))
    rows, level = [d for d, v in zip(rows, level) if v is not None], [v for v in level if v is not None]
    torch.set_num_threads(args.workers)
    encoder, model = VoiceEncoder("cpu"), load_model(args.checkpoint, "cpu", check_frontend=False)
    c = model.config
    vectors = [encoder.reference(d["path"]) for d in rows]
    offsets, report = list(c.pitch_offsets or [0.0] * len(c.speakers)), {}
    with torch.inference_mode():
        for number, name in enumerate(c.speakers):
            if voice_of(name) != CLONE:
                continue
            language = language_of(name)
            phones = [phonemize(text, language) for text in NOVEL_SENTENCES[language][:args.sentences]]
            differences = []
            for vector, own in zip(vectors, level):
                curves = []
                for p in phones:
                    _, _, details = model.synthesize(torch.tensor([p.ids]), torch.tensor([p.stress]), torch.tensor([len(p)]), torch.tensor([number]), voice=vector.reshape(1, -1))
                    prosody = details["prosody"][0]
                    curves.append(prosody[prosody[:, 1] > 0, 0])
                differences.append(own - float(torch.cat(curves).median()) - offsets[number])
            d = np.array(differences)
            report[language] = {"speakers": len(d), "offset_semitones": round(float(d.mean() * SEMITONES), 2), "spread_semitones": round(float(d.std() * SEMITONES), 2),
                                "mean_abs_before": round(float(np.abs(d).mean() * SEMITONES), 2), "mean_abs_after": round(float(np.abs(d - d.mean()).mean() * SEMITONES), 2)}
            offsets[number] = round(offsets[number] + float(d.mean()), 4)
            print("PITCH_FIX", language, json.dumps(report[language]), flush=True)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state["config"]["pitch_offsets"] = offsets
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.output)
    (args.output.parent / "pitch_fix.json").write_text(json.dumps(report, indent=1) + "\n")
    print("PITCH_FIX_DONE", args.output)
