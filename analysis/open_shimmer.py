"""Low voices: pulse-to-pulse level change and period correlation by pitch band, the reader's recordings against the
model (rad/DNEVNIK.md 6.14, general version of cache/beat.py).  python open_shimmer.py --data D --pairs V:L ... --checkpoints N=P ..."""
import argparse, collections, json
from pathlib import Path
import numpy as np, torch, librosa
from tiny_voca.config import Config
from tiny_voca.data import AnnotatedDataset
from tiny_voca.model import TinyVoca
from tiny_voca.text import LANGUAGES, phonemize, voice_of
parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, required=True); parser.add_argument("--texts", type=Path, required=True)
parser.add_argument("--pairs", nargs="+", required=True); parser.add_argument("--checkpoints", nargs="+", required=True)
parser.add_argument("--sentences", type=int, default=20); parser.add_argument("--clips", type=int, default=30)
parser.add_argument("--plain", action="store_true", help="load the data as the internal runs did (no pause, edge or outlier options)")
args = parser.parse_args()
RATE, HOP = 24000, 256; BINS = (70, 90, 105, 125, 150, 190, 240, 400); torch.set_num_threads(4)
def corr(x, y): return float(np.dot(x, y) / (np.sqrt(np.dot(x, x) * np.dot(y, y)) + 1e-12))
def frames(wave, f0, voiced):
    out = []
    for i in range(min(len(f0), len(wave) // HOP)):
        if not voiced[i] or f0[i] < 60: continue
        T = int(round(RATE / f0[i])); a = i * HOP - 2 * T
        if a < 0 or a + 6 * T > len(wave): continue
        x = wave[a:a + 3 * T]
        if np.sqrt(np.mean(x ** 2)) < 2e-3: continue
        one = max(corr(x, wave[a + T + d:a + T + d + 3 * T]) for d in range(-4, 5))
        two = max(corr(x, wave[a + 2 * T + d:a + 2 * T + d + 3 * T]) for d in range(-6, 7))
        peaks = [np.abs(wave[a + k * T:a + (k + 1) * T]).max() for k in range(5)]
        # the period measured in the wave itself (best lag near T, refined by a parabola), for jitter
        lags = np.arange(int(T * 0.9), int(T * 1.1) + 2); cs = np.array([corr(x, wave[a + l:a + l + 3 * T]) for l in lags]); j = int(np.argmax(cs))
        shift = 0.0 if j in (0, len(lags) - 1) else 0.5 * (cs[j - 1] - cs[j + 1]) / (cs[j - 1] - 2 * cs[j] + cs[j + 1] + 1e-12)
        out.append((f0[i], float(np.mean(np.abs(np.diff(20 * np.log10(np.array(peaks) + 1e-9))))), one, float(two > one + 0.03), lags[j] + shift, i))
    return out
def texture(wave, voiced):
    """Voiced frames: how deep the formants stand in the spectrum (st. dev. of the log-mel spectrum around its tilt, dB)
    and how fast the spectrum moves (mean change between neighbouring voiced frames, dB)."""
    mel = 10 * np.log10(np.maximum(librosa.feature.melspectrogram(y=wave.astype(np.float32), sr=RATE, n_fft=1024, hop_length=HOP, n_mels=80, power=2.0), 1e-10)).T[:, 8:64]
    n = min(len(mel), len(voiced)); mel, v = mel[:n], np.asarray(voiced[:n], dtype=bool)
    if v.sum() < 20: return None
    bins = np.arange(mel.shape[1]); m = mel[v]
    fit = np.stack([np.polyval(np.polyfit(bins, row, 1), bins) for row in m])
    both = v[1:] & v[:-1]
    return float((m - fit).std(1).mean()), float(np.abs(mel[1:] - mel[:-1])[both].mean())
def table(rows):
    rows = np.array(rows); cells = {}
    for low, high in zip(BINS, BINS[1:]):
        part = rows[(rows[:, 0] >= low) & (rows[:, 0] < high)]
        if len(part) >= 40:
            near = part[1:][np.diff(part[:, 5]) == 1]; before = part[:-1][np.diff(part[:, 5]) == 1]      # neighbouring frames
            jitter = float(np.median(np.abs(near[:, 4] - before[:, 4]) / ((near[:, 4] + before[:, 4]) / 2))) * 100 if len(near) >= 20 else float("nan")
            cells[f"{low}-{high}"] = [round(float(np.median(part[:, 1])), 2), round(float(np.median(part[:, 2])), 3), round(float(part[:, 3].mean()), 3), round(jitter, 2), len(part)]
    return cells
def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True); known = list(state["config"]["speakers"])
    state["config"]["speakers"] = known + [f"{v}_{l}" for v in dict.fromkeys(voice_of(n) for n in known) for l in LANGUAGES if f"{v}_{l}" not in known]
    model = TinyVoca(Config.from_dict(state["config"])); model.load_state_dict(state["model"], strict=True); return model.eval()
texts = collections.defaultdict(list)
for row in map(json.loads, open(args.texts, encoding="utf-8")): texts[row["lang"]].append(row["text"])
c = Config.from_dict(json.load(open(args.data / "config.json")))
dataset = (AnnotatedDataset(args.data / "annotations/test.jsonl", c, cache=False, voiced_vowels=True) if args.plain else
           AnnotatedDataset(args.data / "annotations/train.jsonl", c, cache=False, voiced_vowels=True, silent_pauses=True, edge_frames=(6, 10), pitch_outliers=0.55))
by = collections.defaultdict(list)
for k, r in enumerate(dataset.rows): by[r["speaker"]].append(k)
models = [(item.split("=", 1)[0], load(item.split("=", 1)[1])) for item in args.checkpoints]
with torch.inference_mode():
    for pair in args.pairs:
        voice, lang = pair.split(":"); rows = []; tex = []
        for k in by[f"{voice}_{lang}"][::max(1, len(by[f"{voice}_{lang}"]) // args.clips)][:args.clips]:
            item = dataset[k]; p = item["prosody"]; on = ((p[:, 1] > 0.5) & (item["pitch_trusted"] > 0.5)).numpy()
            rows += frames(item["wave"].numpy().astype(np.float64), 200 * np.exp(p[:, 0].numpy()), on); tex.append(texture(item["wave"].numpy(), on))
        show = lambda tex: {"formant_depth_db": round(float(np.mean([t[0] for t in tex if t])), 2), "spectral_change_db": round(float(np.mean([t[1] for t in tex if t])), 2)}
        if rows: print("SHIMMER", pair, "recorded", json.dumps({**table(rows), **show(tex)}), flush=True)
        for name, model in models:
            speaker = model.config.speakers.index(f"{voice}_{lang}"); rows = []; tex = []
            for text in texts[lang][:args.sentences]:
                ph = phonemize(text, lang)
                wave, lengths, details = model.synthesize(torch.tensor([ph.ids]), torch.tensor([ph.stress]), torch.tensor([len(ph)]), torch.tensor([speaker]))
                p = details["prosody"][0]
                rows += frames(wave[0, :int(lengths[0])].numpy().astype(np.float64), 200 * np.exp(p[:, 0].numpy() + float(model.pitch_offset[speaker])), (p[:, 1] > 0).numpy())
                tex.append(texture(wave[0, :int(lengths[0])].numpy(), (p[:, 1] > 0).numpy()))
            print("SHIMMER", pair, name, json.dumps({**table(rows), **show(tex)}), flush=True)
print("SHIMMER_DONE")
