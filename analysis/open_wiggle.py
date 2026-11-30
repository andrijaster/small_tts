"""Does the predicted pitch zigzag from frame to frame more than the recorded pitch of the same reader?

python open_wiggle.py --data $V/open1 --texts texts.jsonl --pairs sr_single_f1:sr sr_single_f1:en ... --checkpoints NAME=inference.pt ...
The measure of rad/DNEVNIK.md 6.15 (cache/pitch_wiggle.py), for any model and voice: inside voiced stretches of
12 frames or more, the fast part of the pitch curve (curve minus its 5-frame average, semitones) and the number of
turns of the curve per second. Recorded: clips of the reader in his or her own language ($DATA/annotations).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tiny_voca.config import Config
from tiny_voca.data import AnnotatedDataset
from tiny_voca.model import TinyVoca
from tiny_voca.text import LANGUAGES, phonemize, voice_of

parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--texts", type=Path, required=True)
parser.add_argument("--pairs", nargs="+", required=True, help="VOICE:LANGUAGE")
parser.add_argument("--checkpoints", nargs="+", required=True, help="NAME=PATH")
parser.add_argument("--sentences", type=int, default=12)
parser.add_argument("--clips", type=int, default=18)
args = parser.parse_args()
HOP, RATE = 256, 24000
torch.set_num_threads(4)


def runs(curve, voiced, minimum=12):
    out, start = [], None
    for i, v in enumerate(list(voiced) + [False]):
        if v and start is None:
            start = i
        if not v and start is not None:
            if i - start >= minimum:
                out.append(curve[start:i])
            start = None
    return out


def stats(curves):
    if not curves:
        return {}
    fast, turns, frames = [], 0, 0
    for c in curves:
        smooth = np.convolve(np.pad(c, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        fast.append((c - smooth)[2:-2])
        d = np.diff(c)
        turns += int(np.sum(np.sign(d[1:]) * np.sign(d[:-1]) < 0))
        frames += len(c)
    long = [c.std() for c in curves if len(c) > 20]
    # Wobble: what is left between a 5-frame and a 25-frame average (periods of about 0.1-0.3 s), and the slow
    # movement of the 25-frame average, inside voiced stretches of 40 frames or more (9.13).
    average = lambda c, n: np.convolve(c, np.ones(n) / n, mode="valid")
    wobble = [average(c, 5)[10:-10] - average(c, 25) for c in curves if len(c) >= 40]
    slow = [average(c, 25).std() for c in curves if len(c) >= 40]
    return {"turns_per_second": round(turns / (frames * HOP / RATE), 1), "fast_semitones": round(float(np.sqrt(np.mean(np.concatenate(fast) ** 2))), 3),
            "movement": round(float(np.mean(long)), 2) if long else None,
            "wobble": round(float(np.sqrt(np.mean(np.concatenate(wobble) ** 2))), 3) if wobble else None, "slow": round(float(np.mean(slow)), 2) if slow else None, "median_hz": round(float(100 * 2 ** (np.median(np.concatenate(curves)) / 12))),
            "voiced_seconds": round(frames * HOP / RATE)}


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    known = list(state["config"]["speakers"])
    state["config"]["speakers"] = known + [f"{voice}_{language}" for voice in dict.fromkeys(voice_of(name) for name in known) for language in LANGUAGES
                                           if f"{voice}_{language}" not in known]
    if state["config"].get("pitch_offsets"):
        state["config"]["pitch_offsets"] = list(state["config"]["pitch_offsets"]) + [0.0] * (len(state["config"]["speakers"]) - len(known))
    model = TinyVoca(Config.from_dict(state["config"]))
    model.load_state_dict(state["model"], strict=True)
    return model.eval()


texts = {}
for row in map(json.loads, open(args.texts, encoding="utf-8")):
    texts.setdefault(row["lang"], []).append(row["text"])
dataset = AnnotatedDataset(args.data / "annotations/train.jsonl", Config.from_dict(json.load(open(args.data / "config.json"))), cache=False)
models = [(item.split("=", 1)[0], load(item.split("=", 1)[1])) for item in args.checkpoints]
own_pitch = {}
with torch.inference_mode():
    for pair in args.pairs:
        voice, language = pair.split(":")
        own = [k for k, r in enumerate(dataset.rows) if r["speaker"] == f"{voice}_{language}"][:args.clips]
        curves = []
        for k in own:
            item = dataset[k]
            p = item["prosody"]
            curves += runs(12 * np.log2(200 * np.exp(p[:, 0].numpy()) / 100), ((p[:, 1] > 0.5) & (item["pitch_trusted"] > 0.5)).numpy())
        if curves:
            print("WIGGLE", pair, "recorded", json.dumps(stats(curves)), flush=True)
        # The reader's own pitch (median over long voiced stretches of his or her recordings, any language): voiced
        # frames of the model far below it are the hum learnt from the tracker's false voicing in pauses (9.10).
        if voice not in own_pitch:
            native = []
            for k in [k for k, r in enumerate(dataset.rows) if voice_of(r["speaker"]) == voice][:args.clips]:
                item = dataset[k]
                p = item["prosody"]
                native += runs(200 * np.exp(p[:, 0].numpy()), ((p[:, 1] > 0.5) & (item["pitch_trusted"] > 0.5)).numpy())
            own_pitch[voice] = float(np.median(np.concatenate(native))) if native else None
        for name, model in models:
            c = model.config
            if f"{voice}_{language}" not in c.speakers:
                continue
            speaker = c.speakers.index(f"{voice}_{language}")
            curves, low, voiced, frames, count = [], 0, 0, 0, 0
            for text in texts[language][:args.sentences]:
                phones = phonemize(text, language)
                _, _, details = model.synthesize(torch.tensor([phones.ids]), torch.tensor([phones.stress]), torch.tensor([len(phones)]), torch.tensor([speaker]))
                p = details["prosody"][0]
                f0 = 200 * np.exp(p[:, 0].numpy() + float(model.pitch_offset[speaker]))
                curves += runs(12 * np.log2(f0 / 100), (p[:, 1] > 0).numpy())
                on = (p[:, 1] > 0).numpy()
                low += int((f0[on] < 0.6 * (own_pitch[voice] or 0)).sum())
                voiced += int(on.sum())
                frames += len(on)
                count += 1
            print("WIGGLE", pair, name, json.dumps({**stats(curves), "voiced_far_below_own_pitch": round(low / max(voiced, 1), 3),
                                                    "seconds_per_sentence": round(frames / max(count, 1) * HOP / RATE, 2)}), flush=True)
print("WIGGLE_DONE")
