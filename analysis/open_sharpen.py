"""The acoustic decoder gives the vocoder an over-smoothed spectral envelope (rad/DNEVNIK.md 9.22): formant contrast is
70-85% of the recordings', and low voices buzz. A test without training: the cepstral coefficients of the harmonic branch
(all but the gain and the first few, which carry loudness and tilt) are multiplied by BOOST when the model speaks.
Measured against recordings of the same reader: the envelope's fine structure (cepstrum of loud frames, per quefrency
band) and how peaked the sound is inside a pitch period.
python open_sharpen.py --data D --checkpoint P --texts T --out OUT --pairs VOICE:LANG ... [--boosts 1 1.25 1.5]"""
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
parser.add_argument("--pairs", nargs="+", required=True); parser.add_argument("--boosts", type=float, nargs="+", default=[1.0, 1.25, 1.5])
parser.add_argument("--sentences", type=int, default=12); parser.add_argument("--clips", type=int, default=16); parser.add_argument("--save", type=int, default=3)
parser.add_argument("--tag", default=""); parser.add_argument("--anti", type=float, default=None, help="boost of the anticausal coefficients alone (default: the same as BOOST)"); parser.add_argument("--first", type=int, default=4, help="coefficients below this keep their value; full boost from twice this")
args = parser.parse_args()
RATE = 24000; torch.set_num_threads(4)
SOS = [butter(4, [lo, hi], btype="band", fs=RATE, output="sos") for lo, hi in ((100, 1000), (1000, 2000), (2000, 4000), (4000, 8000))]


def measures(waves):
    depth = [[] for _ in SOS]; cep = []
    for x in waves:
        x = np.asarray(x, dtype=np.float64); loud = np.sqrt(np.convolve(x ** 2, np.ones(720) / 720, mode="same")); on = loud > 0.25 * np.percentile(loud, 95)
        for j, sos in enumerate(SOS):
            env = np.convolve(np.abs(hilbert(sosfiltfilt(sos, x))), np.ones(24) / 24, mode="same")
            depth[j] += [env[a:a + 720].std() / (env[a:a + 720].mean() + 1e-9) for a in range(0, len(x) - 720, 360) if on[a:a + 720].mean() >= 0.95]
        s = torch.stft(torch.tensor(x, dtype=torch.float32), 2048, 256, window=torch.hann_window(2048), return_complex=True).abs().numpy().T
        keep = on[::256][:len(s)]; cep.append(np.fft.irfft(np.log(s[:len(keep)][keep] + 1e-5), axis=1)[:, :160])
    cep = np.concatenate(cep)
    return ([round(float(np.mean(d)), 3) for d in depth], [round(float(np.sqrt(np.mean(cep[:, a:b] ** 2)) * 1000), 1) for a, b in ((6, 24), (24, 48), (48, 80))])


def envelope(waves):
    """The cepstrum the training loss envelope_spread uses (9.23): log spectrum up to 7.5 kHz, coefficients 0.27-3.3 ms.
    Inside loud stretches of 12 frames or more: how much a coefficient varies in time (raw), how much its 5-frame
    average varies (slow), and its change from one frame to the next (step). Means over coefficients, x1000. A spread
    met by flicker from frame to frame instead of by deeper formants shows as step and raw up, slow not."""
    raw, slow, step = [], [], []
    for x in waves:
        x = np.asarray(x, dtype=np.float64); loud = np.sqrt(np.convolve(x ** 2, np.ones(720) / 720, mode="same")); on = loud > 0.25 * np.percentile(loud, 95)
        s = torch.stft(torch.tensor(x, dtype=torch.float32), 2048, 256, window=torch.hann_window(2048), return_complex=True).abs().numpy().T
        cep = np.fft.irfft(np.log(np.maximum(s[:, :641], 1e-5)), axis=1)[:, 4:51]; keep = list(on[::256][:len(cep)]) + [False]; start = None
        for i, v in enumerate(keep):
            if v and start is None: start = i
            if not v and start is not None:
                if i - start >= 12:
                    c = cep[start:i]; smooth = np.stack([np.convolve(c[:, k], np.ones(5) / 5, mode="valid") for k in range(c.shape[1])], 1)
                    raw.append(c); slow.append(smooth); step.append(np.diff(c, axis=0))
                start = None
    spread = lambda parts: float(np.concatenate([p - p.mean(0) for p in parts]).std(0).mean() * 1000)
    return [round(spread(raw), 2), round(spread(slow), 2), round(float(np.sqrt((np.concatenate(step) ** 2).mean(0)).mean() * 1000), 2)]


original = M.cepstrum_response; boost = {"scale": None}


def response(causal, anticausal, fft):
    if anticausal is not None and boost["scale"] is not None:
        causal = causal * boost["scale"].to(causal.device); anticausal = anticausal * boost["anti"]
    return original(causal, anticausal, fft)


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
            clips = [dataset[k]["wave"].numpy() for k in by[voice][::max(1, len(by[voice]) // args.clips)][:args.clips]]
            recorded[voice] = measures(clips) + (envelope(clips),)
        print("SHARP", pair, "recorded", json.dumps({"peaked": recorded[voice][0], "fine": recorded[voice][1], "raw_slow_step": recorded[voice][2]}), flush=True)
        speaker = c.speakers.index(f"{voice}_{lang}")
        for b in args.boosts:
            n = torch.arange(c.cep_causal, dtype=torch.float32)
            boost["scale"] = 1 + (b - 1) * ((n - args.first) / args.first).clamp(0, 1); boost["anti"] = b if args.anti is None else args.anti
            waves = []
            for i, text in enumerate(texts[lang][:args.sentences]):
                ph = phonemize(text, lang)
                wave, lengths, _ = model.synthesize(torch.tensor([ph.ids]), torch.tensor([ph.stress]), torch.tensor([len(ph)]), torch.tensor([speaker]))
                w = wave[0, :int(lengths[0])].numpy(); w = w / max(1.0, float(np.abs(w).max()) / 0.98); waves.append(w)
                if i < args.save: sf.write(args.out / f"{voice}_{lang}_{i}_b{b:g}{"" if args.anti is None else f"a{args.anti:g}"}{args.tag}.wav", w, RATE)
            peaked, fine = measures(waves)
            print("SHARP", args.tag, pair, f"boost_{b:g}" + ("" if args.anti is None else f"_anti_{args.anti:g}"), json.dumps({"peaked_ratio": [round(a / r, 2) for a, r in zip(peaked, recorded[voice][0])], "fine_ratio": [round(a / r, 2) for a, r in zip(fine, recorded[voice][1])],
                                                                 "raw_slow_step_ratio": [round(a / r, 2) for a, r in zip(envelope(waves), recorded[voice][2])]}), flush=True)
print("SHARP_DONE")
