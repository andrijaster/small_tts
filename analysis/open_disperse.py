"""Buzz of the pulse excitation on low voices, and pulse dispersion as the cure (rad/DNEVNIK.md 9.20).
Measure: how peaked the sound is inside a pitch period, per band (st.dev./mean of the 1 ms envelope inside 30 ms
windows, and the crest factor), the model against recordings of the same reader. Cure tried here without any training:
the harmonic branch's response is multiplied by a fixed all-pass spectrum whose group delay varies smoothly and
randomly over frequency (a pulse dispersion filter, as in MELP), AMOUNT ms r.m.s. above 1.5 kHz.
python open_disperse.py --data D --checkpoint P --out OUT --pairs VOICE:LANG ... [--amounts 0 1 2 3]"""
import argparse, collections, json
from pathlib import Path
import numpy as np, torch, soundfile as sf
from scipy.signal import butter, hilbert, sosfiltfilt
import tiny_voca.model as M
from tiny_voca.config import Config
from tiny_voca.data import AnnotatedDataset
from tiny_voca.text import LANGUAGES, phonemize, voice_of
parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, required=True); parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--texts", type=Path, required=True); parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--pairs", nargs="+", required=True); parser.add_argument("--amounts", type=float, nargs="+", default=[0, 1, 2, 3])
parser.add_argument("--sentences", type=int, default=12); parser.add_argument("--clips", type=int, default=16); parser.add_argument("--save", type=int, default=3)
parser.add_argument("--low", type=float, default=500); parser.add_argument("--high", type=float, default=1500); parser.add_argument("--width", type=float, default=400)
args = parser.parse_args()
RATE = 24000; BANDS = ((100, 1000), (1000, 2000), (2000, 4000), (4000, 8000)); torch.set_num_threads(4)
SOS = [butter(4, [lo, hi], btype="band", fs=RATE, output="sos") for lo, hi in BANDS]
def peaked(waves):
    depth, crest = [[] for _ in BANDS], [[] for _ in BANDS]
    for x in waves:
        x = np.asarray(x, dtype=np.float64); loud = np.sqrt(np.convolve(x ** 2, np.ones(720) / 720, mode="same")); on = loud > 0.25 * np.percentile(loud, 95)
        for j, sos in enumerate(SOS):
            y = sosfiltfilt(sos, x); env = np.convolve(np.abs(hilbert(y)), np.ones(24) / 24, mode="same")
            for a in range(0, len(x) - 720, 360):
                if on[a:a + 720].mean() < 0.95: continue
                e = env[a:a + 720]; depth[j].append(e.std() / (e.mean() + 1e-9)); crest[j].append(np.abs(y[a:a + 720]).max() / (np.sqrt(np.mean(y[a:a + 720] ** 2)) + 1e-9))
    return [round(float(np.mean(d)), 3) for d in depth], [round(float(np.mean(c)), 2) for c in crest]
def dispersion(fft, amount_ms):
    """exp(j phase): group delay = smooth noise over frequency (fixed seed), 0 under --low, full above --high."""
    if amount_ms <= 0: return None
    freq = np.fft.rfftfreq(fft, 1 / RATE); rng = np.random.default_rng(7); noise = rng.standard_normal(len(freq) + 200)
    k = max(3, int(args.width / (RATE / fft))); smooth = np.convolve(noise, np.hanning(k) / np.hanning(k).sum(), mode="same")[100:100 + len(freq)]
    delay = smooth / smooth.std() * amount_ms * 1e-3 * RATE * np.clip((freq - args.low) / (args.high - args.low), 0, 1)       # samples
    phase = -2 * np.pi / fft * np.cumsum(delay)
    return torch.polar(torch.ones(len(freq)), torch.tensor(phase, dtype=torch.float32))
original = M.cepstrum_response; spread = {"d": None}
def response(causal, anticausal, fft):
    out = original(causal, anticausal, fft)
    return out * spread["d"] if anticausal is not None and spread["d"] is not None else out
M.cepstrum_response = response
state = torch.load(args.checkpoint, map_location="cpu", weights_only=True); known = list(state["config"]["speakers"])
state["config"]["speakers"] = known + [f"{v}_{l}" for v in dict.fromkeys(voice_of(n) for n in known) for l in LANGUAGES if f"{v}_{l}" not in known]
model = M.TinyVoca(Config.from_dict(state["config"])); model.load_state_dict(state["model"], strict=True); model.eval(); c = model.config
texts = collections.defaultdict(list)
for row in map(json.loads, open(args.texts, encoding="utf-8")): texts[row["lang"]].append(row["text"])
dc = Config.from_dict(json.load(open(args.data / "config.json")))
dataset = AnnotatedDataset(args.data / "annotations/train.jsonl", dc, cache=False, voiced_vowels=True, silent_pauses=True, edge_frames=(6, 10), pitch_outliers=0.55)
by = collections.defaultdict(list)
for k, r in enumerate(dataset.rows): by[voice_of(r["speaker"])].append(k)
args.out.mkdir(parents=True, exist_ok=True); recorded = {}
with torch.inference_mode():
    for pair in args.pairs:
        voice, lang = pair.split(":")
        if voice not in recorded:
            recorded[voice] = peaked([dataset[k]["wave"].numpy() for k in by[voice][::max(1, len(by[voice]) // args.clips)][:args.clips]])
        print("PEAKED", pair, "recorded", json.dumps({"depth": recorded[voice][0], "crest": recorded[voice][1]}), flush=True)
        speaker = c.speakers.index(f"{voice}_{lang}")
        for amount in args.amounts:
            spread["d"] = dispersion(c.synth_fft, amount); waves = []
            for n, text in enumerate(texts[lang][:args.sentences]):
                ph = phonemize(text, lang)
                wave, lengths, _ = model.synthesize(torch.tensor([ph.ids]), torch.tensor([ph.stress]), torch.tensor([len(ph)]), torch.tensor([speaker]))
                w = wave[0, :int(lengths[0])].clamp(-1, 1).numpy(); waves.append(w)
                if n < args.save: sf.write(args.out / f"{voice}_{lang}_{n}_d{amount:g}.wav", w, RATE)
            depth, crest = peaked(waves)
            print("PEAKED", pair, f"model_{amount:g}ms", json.dumps({"depth": depth, "crest": crest, "depth_ratio": [round(a / b, 2) for a, b in zip(depth, recorded[voice][0])]}), flush=True)
print("PEAKED_DONE")
