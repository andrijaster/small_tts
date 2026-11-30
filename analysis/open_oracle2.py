"""The vocoder alone trembles on low voices (user, 27.11.: its controls fitted to a recording do not sound like the
recording for male voices; female voices are the same). Why? The same fit with other pitch tracks and filter grids,
and measures of the tremble against the recording.  (rad/DNEVNIK.md 9.20)
python open_oracle2.py --data D --out OUT --voices V_LANG ... [--clips 2] [--steps 500]"""
import argparse, collections, json
from pathlib import Path
import numpy as np, torch, soundfile as sf
from tiny_voca.config import Config
from tiny_voca.data import AnnotatedDataset
from tiny_voca.model import SourceFilter
parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, required=True); parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--voices", nargs="+", required=True); parser.add_argument("--clips", type=int, default=2)
parser.add_argument("--steps", type=int, default=500)
args = parser.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"; RATE, HOP = 24000, 256
base = json.load(open(args.data / "config.json")); c0 = Config.from_dict(base)
dataset = AnnotatedDataset(args.data / "annotations/train.jsonl", c0, cache=False, voiced_vowels=True, silent_pauses=True, edge_frames=(6, 10), pitch_outliers=0.55)
by = collections.defaultdict(list)
for k, r in enumerate(dataset.rows):
    if 250 <= r["frames"] <= 520: by[r["speaker"]].append(k)
def corr(x, y): return float(np.dot(x, y) / (np.sqrt(np.dot(x, x) * np.dot(y, y)) + 1e-12))
def refine(wave, f0, measured):
    """The period measured in the wave itself around each frame (cross-correlation over three periods, parabola)."""
    out = f0.copy(); changed = np.zeros(len(f0), bool)
    for i in np.nonzero(measured)[0]:
        T = RATE / f0[i]; L = int(3 * T); a = i * HOP - L // 2 - int(T / 2)
        lags = np.arange(int(T * 0.93), int(T * 1.07) + 2)
        if a < 0 or a + lags[-1] + L > len(wave): continue
        x = wave[a:a + L]; cs = np.array([corr(x, wave[a + l:a + l + L]) for l in lags]); j = int(np.argmax(cs))
        if cs[j] < 0.5 or j in (0, len(lags) - 1): continue
        shift = 0.5 * (cs[j - 1] - cs[j + 1]) / (cs[j - 1] - 2 * cs[j] + cs[j + 1] - 1e-12)
        out[i] = RATE / (lags[j] + shift); changed[i] = True
    return out, changed
def smooth(f0, n=5):
    return np.exp(np.convolve(np.pad(np.log(f0), n // 2, mode="edge"), np.ones(n) / n, mode="valid"))
def spectral(a, b):
    total = 0.0
    for n in (256, 512, 1024, 2048):
        w = torch.hann_window(n, device=a.device); x = torch.stft(a, n, n // 4, window=w, return_complex=True).abs(); y = torch.stft(b, n, n // 4, window=w, return_complex=True).abs()
        total = total + (torch.log(x + 1e-4) - torch.log(y + 1e-4)).abs().mean() + (x - y).abs().mean()
    return total
def fit(wave, f0, frames, change):
    c = Config.from_dict({**base, **change}); v = SourceFilter(c).to(device); lengths = torch.tensor([frames], device=device)
    h = torch.zeros(1, frames, c.cep_causal + c.cep_anti + v.harmonic_steps, device=device); h[..., 0] = -1.5; h.requires_grad_(True)
    n = torch.zeros(1, frames, c.noise_cep + v.noise_steps, device=device); n[..., 0] = -2.5; n.requires_grad_(True)
    del v.harmonic, v.noise
    object.__setattr__(v, "harmonic", lambda hidden: h); object.__setattr__(v, "noise", lambda hidden: n)
    opt = torch.optim.Adam([h, n], lr=0.03); dummy = torch.zeros(1, frames, 1, device=device); f = torch.tensor(f0, dtype=torch.float32, device=device)[None]
    torch.manual_seed(0)
    for step in range(args.steps):
        loss = spectral(v(dummy, f, lengths), wave); opt.zero_grad(); loss.backward(); opt.step()
        if step == int(args.steps * 0.7):
            for g in opt.param_groups: g["lr"] = 0.01
    with torch.no_grad(): return v(dummy, f, lengths)[0].cpu().numpy(), float(loss)
EDGES = (0, 500, 1000, 2000, 3000, 5000, 8000)
def bands(wave):
    s = torch.stft(torch.tensor(wave, dtype=torch.float32), 512, 64, window=torch.hann_window(512), return_complex=True).abs().numpy() ** 2
    freq = np.fft.rfftfreq(512, 1 / RATE)
    return np.stack([10 * np.log10(s[(freq >= lo) & (freq < hi)].sum(0) + 1e-9) for lo, hi in zip(EDGES, EDGES[1:])])       # [bands, T at 64 samples]
def tremble(orig, made, voiced):
    """Fast error of the band levels (the error minus its 85 ms average), and how much more the band levels of the
    copy move from step to step than those of the recording; voiced, loud stretches only."""
    a, b = bands(orig), bands(made); n = min(a.shape[1], b.shape[1]); a, b = a[:, :n], b[:, :n]
    on = np.repeat(voiced, HOP // 64)[:n]; on = np.pad(on, (0, n - len(on))) & (a.max(0) > a.max() - 45)
    d = b - a; k = 33; slow = np.stack([np.convolve(np.pad(row, k // 2, mode="edge"), np.ones(k) / k, mode="valid") for row in d])
    both = on[1:] & on[:-1]
    return (round(float(np.sqrt(np.mean((d - slow)[:, on] ** 2))), 2),
            round(float(np.sqrt(np.mean(np.diff(b, axis=1)[:, both] ** 2)) / np.sqrt(np.mean(np.diff(a, axis=1)[:, both] ** 2))), 3),
            [round(float(np.sqrt(np.mean((d - slow)[j, on] ** 2))), 2) for j in range(len(d))])
VARIANTS = (("now", "pyin", {}), ("f0_smooth", "smooth", {}), ("f0_refined", "refined", {}), ("f0_refined_smooth", "refined_smooth", {}),
            ("fft1024", "pyin", {"synth_fft": 1024, "synth_hop": 256}), ("fft256", "pyin", {"synth_fft": 256, "synth_hop": 64}),
            ("refined_fft256", "refined", {"synth_fft": 256, "synth_hop": 64}))
args.out.mkdir(parents=True, exist_ok=True)
for name in args.voices:
    for number, k in enumerate(by[name][7::max(1, len(by[name]) // 9)][:args.clips]):
        item = dataset[k]; wave_np = item["wave"].numpy().astype(np.float64); wave = item["wave"].to(device)[None]; frames = item["prosody"].shape[0]
        f0 = (200 * torch.exp(item["prosody"][:, 0])).numpy().astype(np.float64).clip(50, 600)
        voiced = (item["prosody"][:, 1] > 0.5).numpy(); measured = voiced & (item["pitch_trusted"] > 0.5).numpy()
        refined, changed = refine(wave_np, f0, measured)
        tracks = {"pyin": f0, "smooth": smooth(f0), "refined": refined, "refined_smooth": smooth(refined, 3)}
        cents = 1200 * np.abs(np.log2(refined[changed] / f0[changed]))
        tag = f"{name}_{number}"; sf.write(args.out / f"{tag}_orig.wav", wave_np, RATE)
        line = {"clip": tag, "median_hz": round(float(np.median(f0[measured]))), "pyin_error_cents": [round(float(np.median(cents)), 1), round(float(np.percentile(cents, 90)), 1)],
                "refined_frames": round(float(changed.sum() / max(measured.sum(), 1)), 2)}
        for variant, track, change in VARIANTS:
            made, loss = fit(wave, tracks[track], frames, change)
            sf.write(args.out / f"{tag}_{variant}.wav", made.clip(-1, 1), RATE)
            fast, moves, per = tremble(wave_np, made.astype(np.float64), voiced)
            line[variant] = {"loss": round(loss, 2), "fast_error_db": fast, "moves": moves, "bands": per}
        print("ORACLE2", json.dumps(line), flush=True)
print("ORACLE2_DONE")
