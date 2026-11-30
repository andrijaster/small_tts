"""How good can the vocoder get on low voices? Its controls fitted to recordings (no network), for finer envelopes,
a longer filter window, more phase freedom, and a third source: noise that follows the rhythm of the voice pulses.
Scored by how peaked the copy is inside a pitch period against the recording (1.00 = the same), per band, and by the
spectral error at harmonic resolution.  (rad/DNEVNIK.md 9.21)
python open_oracle3.py --data D --out OUT --voices V_LANG ... [--clips 2] [--steps 1500]"""
import argparse, collections, json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, soundfile as sf
from scipy.signal import butter, hilbert, sosfiltfilt, stft as sstft
import tiny_voca.model as M
from tiny_voca.config import Config
from tiny_voca.data import AnnotatedDataset
parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, required=True); parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--voices", nargs="+", required=True); parser.add_argument("--clips", type=int, default=2); parser.add_argument("--steps", type=int, default=1500)
parser.add_argument("--limit", action="store_true", help="variants with harmonics only up to 3, 4, 6 kHz")
parser.add_argument("--parts", action="store_true", help="only c80 and c200, and their harmonic and noise parts apart")
args = parser.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"; RATE = 24000
base = json.load(open(args.data / "config.json")); c0 = Config.from_dict(base)
dataset = AnnotatedDataset(args.data / "annotations/train.jsonl", c0, cache=False, voiced_vowels=True, silent_pauses=True, edge_frames=(6, 10), pitch_outliers=0.55)
by = collections.defaultdict(list)
for k, r in enumerate(dataset.rows):
    if 250 <= r["frames"] <= 520: by[r["speaker"]].append(k)
BANDS = ((100, 1000), (1000, 2000), (2000, 4000), (4000, 8000)); SOS = [butter(4, [lo, hi], btype="band", fs=RATE, output="sos") for lo, hi in BANDS]
def peaked(x):
    x = np.asarray(x, dtype=np.float64); loud = np.sqrt(np.convolve(x ** 2, np.ones(720) / 720, mode="same")); on = loud > 0.25 * np.percentile(loud, 95); out = []
    for sos in SOS:
        env = np.convolve(np.abs(hilbert(sosfiltfilt(sos, x))), np.ones(24) / 24, mode="same")
        out.append(np.mean([env[a:a + 720].std() / (env[a:a + 720].mean() + 1e-9) for a in range(0, len(x) - 720, 360) if on[a:a + 720].mean() >= 0.95]))
    return np.array(out)
def fine_error(x, y):
    f, _, X = sstft(x, RATE, nperseg=2048, noverlap=1536); _, _, Y = sstft(y, RATE, nperseg=2048, noverlap=1536)
    m = (f >= 100) & (f < 4000); A = 20 * np.log10(np.abs(X[m]) + 1e-7); B = 20 * np.log10(np.abs(Y[m]) + 1e-7); on = A.max(0) > A.max() - 30; floor = A.max() - 60
    return float(np.sqrt(np.mean((np.clip(A[:, on], floor, None) - np.clip(B[:, on], floor, None)) ** 2)))
def spectral(a, b):
    total = 0.0
    for n in (256, 512, 1024, 2048):
        w = torch.hann_window(n, device=a.device); x = torch.stft(a, n, n // 4, window=w, return_complex=True).abs(); y = torch.stft(b, n, n // 4, window=w, return_complex=True).abs()
        total = total + (torch.log(x + 1e-4) - torch.log(y + 1e-4)).abs().mean() + (x - y).abs().mean()
    return total
def fit(wave, f0, frames, change, pulsed_noise=False):
    c = Config.from_dict({**base, **change}); v = M.SourceFilter(c).to(device); lengths = torch.tensor([frames], device=device)
    h = torch.zeros(1, frames, c.cep_causal + c.cep_anti + v.harmonic_steps, device=device); h[..., 0] = -1.5; h.requires_grad_(True)
    n = torch.zeros(1, frames, c.noise_cep + v.noise_steps, device=device); n[..., 0] = -2.5; n.requires_grad_(True)
    q = torch.zeros(1, frames, c.noise_cep + v.noise_steps, device=device); q[..., 0] = -3.5; q.requires_grad_(True)
    del v.harmonic, v.noise
    object.__setattr__(v, "harmonic", lambda hidden: h); object.__setattr__(v, "noise", lambda hidden: n)
    dummy = torch.zeros(1, frames, 1, device=device); samples = frames * c.hop
    if pulsed_noise:
        # the rhythm of the voice: the pulse train's power over about 1.3 ms, mean 1 -> a gate for a second noise source
        pulses = M.pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit, None)
        gate = F.avg_pool1d(pulses.square()[:, None], 31, 1, 15)[:, 0]; gate = torch.sqrt(gate / gate.mean().clamp_min(1e-8))
        sub = v._subframes(frames, lengths, v.noise_steps)
    def run():
        out = v(dummy, f0, lengths)
        if pulsed_noise:
            shape = v._take(q[..., :c.noise_cep], sub // v.noise_steps) * v.noise_lifter
            shape = torch.cat((shape[..., :1] + q[..., c.noise_cep:].flatten(1).gather(1, sub)[..., None], shape[..., 1:]), dim=-1)
            out = out + v._shape(torch.randn(1, samples, device=device) * gate, M.cepstrum_response(shape, None, c.noise_fft), c.noise_fft, c.noise_hop, v.noise_window)
        return out
    opt = torch.optim.Adam([h, n, q], lr=0.03); torch.manual_seed(0)
    for step in range(args.steps):
        loss = spectral(run(), wave); opt.zero_grad(); loss.backward(); opt.step()
        if step in (int(args.steps * 0.5), int(args.steps * 0.8)):
            for g in opt.param_groups: g["lr"] *= 0.3
    with torch.no_grad():
        if PARTS and not pulsed_noise:      # the two sources apart: the same noise sample, and no noise at all
            noise = torch.randn(1, samples, device=device); whole = v(dummy, f0, lengths, noise=noise)[0]; voiced = v(dummy, f0, lengths, noise=torch.zeros_like(noise))[0]
            return whole.cpu().numpy(), float(loss), voiced.cpu().numpy(), (whole - voiced).cpu().numpy()
        return run()[0].cpu().numpy(), float(loss)
WIDE = {"synth_fft": 1024, "synth_hop": 256}
VARIANTS = (("c80", {}, False), ("c200", {"cep_causal": 200}, False), ("c200_w1024", {"cep_causal": 200, **WIDE}, False), ("c400_w1024", {"cep_causal": 400, **WIDE}, False),
            ("c400_w1024_anti64", {"cep_causal": 400, "cep_anti": 64, **WIDE}, False), ("c400_w1024_pulsednoise", {"cep_causal": 400, **WIDE}, True),
            ("c200_pulsednoise", {"cep_causal": 200}, True))
PARTS = args.parts
if PARTS: VARIANTS = VARIANTS[:2]
if args.limit:      # harmonics only up to a frequency; above it the sound must come from noise (plain, or in the rhythm of the pulses)
    C = {"cep_causal": 200}
    VARIANTS = (("c200", C, False), ("c200_h4k", {**C, "harmonic_limit": 4000 / RATE}, False), ("c200_h4k_pulsed", {**C, "harmonic_limit": 4000 / RATE}, True),
                ("c200_h6k_pulsed", {**C, "harmonic_limit": 6000 / RATE}, True), ("c200_h3k_pulsed", {**C, "harmonic_limit": 3000 / RATE}, True))
def share(part, whole):
    """the part's share of the energy per band, loud stretches"""
    loud = np.sqrt(np.convolve(whole ** 2, np.ones(720) / 720, mode="same")); on = loud > 0.25 * np.percentile(loud, 95)
    return [round(float(np.sum(sosfiltfilt(sos, part)[on] ** 2) / (np.sum(sosfiltfilt(sos, whole)[on] ** 2) + 1e-12)), 3) for sos in SOS]
args.out.mkdir(parents=True, exist_ok=True)
for name in args.voices:
    for number, k in enumerate(by[name][7::max(1, len(by[name]) // 9)][:args.clips]):
        item = dataset[k]; x = item["wave"].numpy().astype(np.float64); wave = item["wave"].to(device)[None]; frames = item["prosody"].shape[0]
        f0 = (200 * torch.exp(item["prosody"][:, 0])).clamp(50, 600).to(device)[None]
        tag = f"{name}_{number}"; sf.write(args.out / f"{tag}_orig.wav", x, RATE); ref = peaked(x); line = {"clip": tag}
        for variant, change, pulsed in VARIANTS:
            result = fit(wave, f0, frames, change, pulsed); y, loss = result[:2]; sf.write(args.out / f"{tag}_{variant}.wav", y.clip(-1, 1), RATE)
            line[variant] = {"peaked": [round(float(r), 2) for r in peaked(y) / ref], "fine_db": round(fine_error(x, y.astype(np.float64)), 2), "loss": round(loss, 2)}
            if len(result) == 4:
                sf.write(args.out / f"{tag}_{variant}_harmonic.wav", result[2].clip(-1, 1), RATE); sf.write(args.out / f"{tag}_{variant}_noise.wav", result[3].clip(-1, 1), RATE)
                line[variant]["noise_share"] = share(result[3].astype(np.float64), y.astype(np.float64)); line[variant]["harmonic_peaked"] = [round(float(r), 2) for r in peaked(result[2]) / ref]
        print("ORACLE3", json.dumps(line), flush=True)
print("ORACLE3_DONE")
