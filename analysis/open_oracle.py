"""What is the best the vocoder itself can do with a voice? Its per-frame controls (envelope cepstra, gains, noise) are
fitted directly to a recording, with the recorded pitch, for several sizes of the envelope. No network is involved:
what stays wrong here cannot be learnt away by training longer.  (rad/DNEVNIK.md 9.20)
python oracle.py --data D --out OUT --voices V_LANG ... [--clips 2] [--steps 700]"""
import argparse, collections, json
from pathlib import Path
import numpy as np, torch, librosa, soundfile as sf
from tiny_voca.config import Config
from tiny_voca.data import AnnotatedDataset
from tiny_voca.model import SourceFilter
parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, required=True); parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--voices", nargs="+", required=True); parser.add_argument("--clips", type=int, default=2)
parser.add_argument("--steps", type=int, default=700); parser.add_argument("--plain", action="store_true")
args = parser.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"
base = json.load(open(args.data / "config.json")); c0 = Config.from_dict(base)
VARIANTS = {"now": {}, "cep200": {"cep_causal": 200}, "fft1024": {"synth_fft": 1024, "synth_hop": 256},
            "cep200_fft1024": {"cep_causal": 200, "synth_fft": 1024, "synth_hop": 256}}
dataset = (AnnotatedDataset(args.data / "annotations/test.jsonl", c0, cache=False, voiced_vowels=True) if args.plain else
           AnnotatedDataset(args.data / "annotations/train.jsonl", c0, cache=False, voiced_vowels=True, silent_pauses=True, edge_frames=(6, 10), pitch_outliers=0.55))
by = collections.defaultdict(list)
for k, r in enumerate(dataset.rows):
    if 250 <= r["frames"] <= 520: by[r["speaker"]].append(k)
def spectra(wave):
    out = []
    for n in (256, 512, 1024, 2048):
        s = torch.stft(wave, n, n // 4, window=torch.hann_window(n, device=wave.device), return_complex=True).abs()
        out.append(s)
    return out
def loss_of(a, b):
    total = 0.0
    for x, y in zip(spectra(a), spectra(b)):
        total = total + (torch.log(x + 1e-4) - torch.log(y + 1e-4)).abs().mean() + (x - y).abs().mean()
    return total
def depth(wave, voiced):
    mel = 10 * np.log10(np.maximum(librosa.feature.melspectrogram(y=wave.astype(np.float32), sr=24000, n_fft=1024, hop_length=256, n_mels=80, power=2.0), 1e-10)).T[:, 8:64]
    n = min(len(mel), len(voiced)); m = mel[:n][np.asarray(voiced[:n], dtype=bool)]; bins = np.arange(m.shape[1])
    fit = np.stack([np.polyval(np.polyfit(bins, row, 1), bins) for row in m]); return float((m - fit).std(1).mean())
args.out.mkdir(parents=True, exist_ok=True)
for name in args.voices:
    for number, k in enumerate(by[name][7::max(1, len(by[name]) // 9)][:args.clips]):
        item = dataset[k]; wave = item["wave"].to(device)[None]; frames = item["prosody"].shape[0]
        f0 = (200 * torch.exp(item["prosody"][:, 0])).to(device)[None]; lengths = torch.tensor([frames], device=device)
        voiced = (item["prosody"][:, 1] > 0.5).numpy()
        tag = f"{name}_{number}"; sf.write(args.out / f"{tag}_orig.wav", wave[0].cpu().numpy(), 24000)
        line = {"clip": tag, "seconds": round(frames * 256 / 24000, 1), "orig_depth": round(depth(wave[0].cpu().numpy(), voiced), 2)}
        for variant, change in VARIANTS.items():
            c = Config.from_dict({**base, **change}); vocoder = SourceFilter(c).to(device)
            h = torch.zeros(1, frames, c.cep_causal + c.cep_anti + vocoder.harmonic_steps, device=device); h[..., 0] = -1.5; h.requires_grad_(True)
            n = torch.zeros(1, frames, c.noise_cep + vocoder.noise_steps, device=device); n[..., 0] = -2.5; n.requires_grad_(True)
            del vocoder.harmonic, vocoder.noise
            object.__setattr__(vocoder, "harmonic", lambda hidden: h); object.__setattr__(vocoder, "noise", lambda hidden: n)
            optimiser = torch.optim.Adam([h, n], lr=0.03); dummy = torch.zeros(1, frames, 1, device=device)
            torch.manual_seed(0)
            for step in range(args.steps):
                out = vocoder(dummy, f0, lengths)
                loss = loss_of(out, wave); optimiser.zero_grad(); loss.backward(); optimiser.step()
                if step == int(args.steps * 0.7):
                    for group in optimiser.param_groups: group["lr"] = 0.01
            with torch.no_grad(): out = vocoder(dummy, f0, lengths)
            sf.write(args.out / f"{tag}_{variant}.wav", out[0].clamp(-1, 1).cpu().numpy(), 24000)
            line[variant] = {"loss": round(float(loss), 3), "depth": round(depth(out[0].cpu().numpy(), voiced), 2)}
        print("ORACLE", json.dumps(line), flush=True)
print("ORACLE_DONE")
