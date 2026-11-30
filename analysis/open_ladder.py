"""Where does the robotic sound of low voices arise? The same recorded clip through the model one stage at a time
(rad/DNEVNIK.md 9.22):
  orig    the recording
  oracle  the vocoder alone, its controls fitted to the recording (no network)
  tf      the network's acoustic decoder + vocoder with the RECORDED durations, pitch, voicing and energy
  pp      recorded durations, the network's own pitch, voicing and energy
  full    free synthesis of the same text
python open_ladder.py --data D [--plain] --checkpoint P --out OUT --voices V_LANG ..."""
import argparse, collections, json
from pathlib import Path
import numpy as np, torch, librosa, soundfile as sf
from scipy.signal import butter, hilbert, sosfiltfilt
from tiny_voca.config import Config
from tiny_voca.data import AnnotatedDataset
from tiny_voca.model import SourceFilter, TinyVoca
parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, required=True); parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True); parser.add_argument("--voices", nargs="+", required=True)
parser.add_argument("--clips", type=int, default=2); parser.add_argument("--steps", type=int, default=1500); parser.add_argument("--plain", action="store_true")
args = parser.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"
state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
m = TinyVoca(Config.from_dict(state["config"])); m.load_state_dict(state["model"], strict=True); m.eval().to(device); c = m.config
dc = Config.from_dict(json.load(open(args.data / "config.json")))
dataset = (AnnotatedDataset(args.data / "annotations/test.jsonl", dc, cache=False, voiced_vowels=True) if args.plain else
           AnnotatedDataset(args.data / "annotations/train.jsonl", dc, cache=False, voiced_vowels=True, silent_pauses=True, edge_frames=(6, 10), pitch_outliers=0.55))
by = collections.defaultdict(list)
for k, r in enumerate(dataset.rows):
    if 250 <= r["frames"] <= 520: by[r["speaker"]].append(k)
SOS = [butter(4, [lo, hi], btype="band", fs=24000, output="sos") for lo, hi in ((100, 1000), (1000, 2000), (2000, 4000), (4000, 8000))]


def peaked(x):
    """How peaked the sound is inside a pitch period, per band (9.20)."""
    x = np.asarray(x, dtype=np.float64); loud = np.sqrt(np.convolve(x ** 2, np.ones(720) / 720, mode="same")); on = loud > 0.25 * np.percentile(loud, 95); out = []
    for sos in SOS:
        env = np.convolve(np.abs(hilbert(sosfiltfilt(sos, x))), np.ones(24) / 24, mode="same")
        out.append(np.mean([env[a:a + 720].std() / (env[a:a + 720].mean() + 1e-9) for a in range(0, len(x) - 720, 360) if on[a:a + 720].mean() >= 0.95]))
    return np.array(out)


def quefrency(wave, voiced):
    """How much fine structure the spectrum of voiced frames has: r.m.s. of the cepstrum (2048 window) in the quefrency
    bands 0.25-1 ms, 1-2 ms, 2-3.3 ms and 3.3-6 ms (all below the pitch period of a low voice), x1000."""
    s = torch.stft(torch.tensor(np.asarray(wave, dtype=np.float32)), 2048, 256, window=torch.hann_window(2048), return_complex=True).abs().numpy().T
    n = min(len(s), len(voiced)); s = s[:n][np.asarray(voiced[:n], dtype=bool)]
    cep = np.fft.irfft(np.log(s + 1e-5), axis=1)
    return [round(float(np.sqrt(np.mean(cep[:, a:b] ** 2)) * 1000), 2) for a, b in ((6, 24), (24, 48), (48, 80), (80, 144))]


def depth(wave, voiced):
    mel = 10 * np.log10(np.maximum(librosa.feature.melspectrogram(y=np.asarray(wave, dtype=np.float32), sr=24000, n_fft=1024, hop_length=256, n_mels=80, power=2.0), 1e-10)).T
    n = min(len(mel), len(voiced)); v = np.asarray(voiced[:n], dtype=bool); m8 = mel[:n][:, 8:64][v]; bins = np.arange(m8.shape[1])
    fit = np.stack([np.polyval(np.polyfit(bins, row, 1), bins) for row in m8])
    return round(float((m8 - fit).std(1).mean()), 2)


def spectral(a, b):
    total = 0.0
    for n in (256, 512, 1024, 2048):
        w = torch.hann_window(n, device=a.device); x = torch.stft(a, n, n // 4, window=w, return_complex=True).abs(); y = torch.stft(b, n, n // 4, window=w, return_complex=True).abs()
        total = total + (torch.log(x + 1e-4) - torch.log(y + 1e-4)).abs().mean() + (x - y).abs().mean()
    return total


def oracle(wave, f0, lengths, frames):
    v = SourceFilter(c).to(device)
    h = torch.zeros(1, frames, c.cep_causal + c.cep_anti + v.harmonic_steps, device=device); h[..., 0] = -1.5; h.requires_grad_(True)
    n = torch.zeros(1, frames, c.noise_cep + v.noise_steps, device=device); n[..., 0] = -2.5; n.requires_grad_(True)
    del v.harmonic, v.noise
    object.__setattr__(v, "harmonic", lambda hidden: h); object.__setattr__(v, "noise", lambda hidden: n)
    opt = torch.optim.Adam([h, n], lr=0.03); dummy = torch.zeros(1, frames, 1, device=device)
    for step in range(args.steps):
        loss = spectral(v(dummy, f0, lengths), wave); opt.zero_grad(); loss.backward(); opt.step()
        if step in (int(args.steps * 0.5), int(args.steps * 0.8)):
            for g in opt.param_groups: g["lr"] *= 0.3
    with torch.no_grad():
        return v(dummy, f0, lengths), (h.detach() if True else None)


def controls_size(h):
    """R.m.s. of the lifted cepstral controls of the harmonic branch in the bands of coefficients 1-20, 20-80, 80-200."""
    lifter = 1.0 / (1.0 + torch.arange(c.cep_causal, dtype=torch.float32, device=h.device) / 4)
    lifted = (h[0, :, :c.cep_causal] * lifter)
    return [round(float(lifted[:, a:b].square().mean().sqrt()) * 1000, 2) for a, b in ((1, 20), (20, 80), (80, c.cep_causal)) if b > a]


args.out.mkdir(parents=True, exist_ok=True)
for name in args.voices:
    rows = by[name]
    for number, k in enumerate(rows[7::max(1, len(rows) // 9)][:args.clips] if len(rows) > 7 else rows[:args.clips]):
        item = dataset[k]; row = dataset.rows[k]; tag = f"{name}_{number}"
        wave = item["wave"].to(device)[None]; target = item["prosody"].to(device)[None]; frames = target.shape[1]
        tokens = item["tokens"].to(device)[None]; stress = item["stress"].to(device)[None]; durations = item["durations"].to(device)[None]
        tl = torch.tensor([tokens.shape[1]], device=device); spk = torch.tensor([c.speakers.index(row["speaker"])], device=device)
        voiced = (item["prosody"][:, 1] > 0.5).numpy(); out = {}
        fitted, h_fit = oracle(wave, m.frequency(target[..., 0]), torch.tensor([frames], device=device), frames); out["oracle"] = fitted[0]
        with torch.no_grad():
            end = m.chunk_ends(tokens, tl) if c.chunk_words else None
            hidden, mask = m.encode(tokens, stress, tl, spk, end, None)
            fr, frame_mask, flen = m.expand(hidden, durations, mask, spk, None)
            fend = m.frame_ends(durations, end, fr.shape[1]) if end is not None else None
            ph, pred = m.predict_prosody(fr, frame_mask, fend)
            acoustic = m.decode(ph, target.to(ph.dtype), frame_mask, fend, None)
            h_net = m.vocoder.harmonic(acoustic.float())
            torch.manual_seed(0)
            out["tf"] = m.vocoder(acoustic, m.frequency(target[..., 0]), flen)[0]
            torch.manual_seed(0)
            out["pp"] = m.vocoder(m.decode(ph, m.hard_prosody(pred), frame_mask, fend, None), m.frequency(pred[..., 0] + m.pitch_offset[spk][:, None]), flen)[0]
        m.to("cpu")
        with torch.no_grad():
            full, n, details = m.synthesize(tokens.cpu(), stress.cpu(), tl.cpu(), spk.cpu())
        m.to(device)
        x = wave[0].cpu().numpy(); ref = peaked(x)
        line = {"clip": tag, "text": row["text"], "seconds": round(frames * 256 / 24000, 1), "orig": {"depth": depth(x, voiced), "quefrency": quefrency(x, voiced)},
                "controls_oracle": controls_size(h_fit), "controls_network": controls_size(h_net)}
        sf.write(args.out / f"{tag}_orig.wav", x, 24000)
        for rung, w in out.items():
            y = w.clamp(-1, 1).cpu().numpy(); sf.write(args.out / f"{tag}_{rung}.wav", y, 24000)
            line[rung] = {"depth": depth(y, voiced), "peaked": [round(float(r), 2) for r in peaked(y) / ref], "quefrency": quefrency(y, voiced)}
        fw = full[0, :int(n[0])].clamp(-1, 1).numpy(); sf.write(args.out / f"{tag}_full.wav", fw, 24000); fv = (details["prosody"][0][:, 1] > 0).numpy()
        line["full"] = {"depth": depth(fw, fv), "peaked": [round(float(r), 2) for r in peaked(fw) / ref], "quefrency": quefrency(fw, fv)}
        print("LADDER", json.dumps(line, ensure_ascii=False), flush=True)
print("LADDER_DONE")
