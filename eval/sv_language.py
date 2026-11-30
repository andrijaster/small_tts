"""How much the language moves the speaker embedding the cloning test is scored with (ECAPA, not part of training).

python sv_language.py --meta META.jsonl [...] --refs refs.jsonl --annotations ANNOTATIONS/train.jsonl --output sv_language.pt

Two sets of voices that exist in several languages:
- the many voices of the cloning data (``--meta``: copies of real English speakers made by the model that generated
  the cloning data, in English and in a few other languages), scored exactly like a cloning system in
  score_clone_sv.py: every clip against a real recording of its speaker and of the other speakers;
- the two table voices of ``--annotations`` in all eight languages.
For both: the mean shift of a voice's embedding from English to each language, and what remains of the gap between
languages once those shifts are taken out of both sides (measured on voices the shifts were not fitted on).
Writes the shifts (``cloned`` where the many voices have clips, ``table`` for every language) and the report.
"""
import argparse
import collections
import json
import random
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier
from torch.nn.functional import normalize

parser = argparse.ArgumentParser()
parser.add_argument("--meta", nargs="+", type=Path, required=True)
parser.add_argument("--refs", type=Path, required=True)
parser.add_argument("--annotations", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--models", type=Path, default=Path("sv_models"))
parser.add_argument("--voices", type=int, default=300)
parser.add_argument("--clips", type=int, default=8)
parser.add_argument("--table-clips", type=int, default=120)
parser.add_argument("--shortest", type=float, default=1.5)
parser.add_argument("--home", default="en")
parser.add_argument("--threads", type=int, default=16)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
torch.set_num_threads(args.threads)
random.seed(args.seed)
encoder = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(args.models / "ecapa"), run_opts={"device": "cpu"})


def embed(wave, rate):
    wave = torch.as_tensor(wave, dtype=torch.float32)[None]
    if rate != 16000:
        wave = torchaudio.functional.resample(wave, rate, 16000)
    with torch.inference_mode():
        return normalize(encoder.encode_batch(wave)[0, 0], dim=0)


def embed_file(path):
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    return embed(wave.mean(1), rate)


def basis(vectors):
    rows = []
    for vector in vectors:
        for row in rows:
            vector = vector - (vector @ row) * row
        if float(vector.norm()) > 1e-6:
            rows.append(vector / vector.norm())
    return torch.stack(rows) if rows else torch.zeros(0, 192)


def strip(x, rows):
    return normalize(x - (x @ rows.T) @ rows, dim=-1) if len(rows) else normalize(x, dim=-1)


cosine = lambda a, b: round(float(torch.nn.functional.cosine_similarity(a, b, dim=0)), 4)
report = {}

# 1. The many voices: clips per voice and language, real recordings of the speakers.
found = collections.defaultdict(lambda: collections.defaultdict(list))
for path in args.meta:
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        if d["dur"] >= args.shortest:
            found[d["voice"]][d["lang"]].append(d["path"])
real = collections.defaultdict(list)
for line in open(args.refs, encoding="utf-8"):
    d = json.loads(line)
    real[d["speaker"]].append(d["path"])
languages = sorted({language for by in found.values() for language in by}, key=lambda l: (l != args.home, l))
voices = sorted(v for v, by in found.items() if v in real and all(len(by[l]) >= args.clips for l in languages))
random.shuffle(voices)
voices = voices[:args.voices]
truth = torch.stack([normalize(torch.stack([embed_file(p) for p in real[v]]).sum(0), dim=0) for v in voices])       # [N, D]
clips = {}                                                                                                              # language -> [N, K, D]
for language in languages:
    clips[language] = torch.stack([torch.stack([embed_file(p) for p in random.sample(found[v][language], args.clips)]) for v in voices])
    print("embedded", language, flush=True)
N = len(voices)
fit, test = torch.arange(N // 2), torch.arange(N // 2, N)
centre = {language: value.mean(1) for language, value in clips.items()}
shift_cloned = {language: (centre[language] - centre[args.home]).mean(0) for language in languages if language != args.home}
shift_fit = {language: (centre[language][fit] - centre[args.home][fit]).mean(0) for language in shift_cloned}


def score(language, chosen, rows):
    """Clips of the voices ``chosen`` in ``language`` against the real recordings of those voices."""
    scores = strip(clips[language][chosen], rows) @ strip(truth[chosen], rows).T          # [n, K, n]
    n = len(chosen)
    eye = torch.eye(n, dtype=torch.bool)[:, None, :].expand_as(scores)
    return {"to_own_speaker": round(float(scores[eye].mean()), 4), "to_other_speakers": round(float(scores[~eye].mean()), 4),
            "nearest_is_own_clip": round(float((scores.argmax(-1) == torch.arange(n)[:, None]).float().mean()), 4),
            "nearest_is_own": round(float((scores.mean(1).argmax(-1) == torch.arange(n)).float().mean()), 4)}


report["cloned"] = {"voices": N, "clips_per_language": args.clips, "languages": {}}
fitted = basis([shift_fit[language] for language in sorted(shift_fit)])
for language in languages:
    entry = {"all_voices": score(language, torch.arange(N), torch.zeros(0, 192)), "held_out": score(language, test, torch.zeros(0, 192)),
             "held_out_without_shifts": score(language, test, fitted)}
    if language != args.home:
        entry["same_voice_home_vs_here"] = round(float((normalize(centre[language], dim=-1) * normalize(centre[args.home], dim=-1)).sum(-1).mean()), 4)
        entry["shift_length"] = round(float(shift_cloned[language].norm()), 4)
    report["cloned"]["languages"][language] = entry
    print("CLONED", language, json.dumps(entry), flush=True)
half = args.clips // 2
report["cloned"]["same_voice_same_language"] = {language: round(float((normalize(clips[language][:, :half].mean(1), dim=-1) * normalize(clips[language][:, half:].mean(1), dim=-1)).sum(-1).mean()), 4)
                                                for language in languages}
report["cloned"]["shift_between_languages"] = {a: {b: cosine(shift_cloned[a], shift_cloned[b]) for b in shift_cloned if b > a} for a in shift_cloned}

# 2. The table voices.
metadata = json.loads((args.annotations.parent / "annotations.json").read_text())
rows = collections.defaultdict(list)
for line in open(args.annotations, encoding="utf-8"):
    row = json.loads(line)
    if not row["speaker"].startswith("klon_") and row["frames"] >= 280:
        rows[row["speaker"]].append(row["path"])
table = {}
for condition, paths in sorted(rows.items()):
    chosen = paths[::max(len(paths) // args.table_clips, 1)][:args.table_clips]
    table[condition] = torch.stack([embed(torch.load(Path(metadata["acoustic_root"]) / p, map_location="cpu", weights_only=True)["wave"].float(), 24000) for p in chosen])
    print("embedded", condition, flush=True)
mean = {name: value.mean(0) for name, value in table.items()}
names = sorted({name.rsplit("_", 1)[0] for name in table})
tongues = list(dict.fromkeys(name.rsplit("_", 1)[1] for name in table))
shift_table = {language: torch.stack([mean[f"{v}_{language}"] - mean[f"{v}_{args.home}"] for v in names]).mean(0) for language in tongues if language != args.home}
cloned_rows = basis([shift_cloned[language] for language in sorted(shift_cloned)])
report["table"] = {}
for name, value in table.items():
    voice, language = name.rsplit("_", 1)
    others = basis([mean[f"{o}_{language}"] - mean[f"{o}_{args.home}"] for o in names if o != voice and language != args.home])
    report["table"][name] = {label: {other: round(float((strip(value, rows_) @ strip(mean[f"{other}_{args.home}"], rows_)).mean()), 4) for other in names}
                             for label, rows_ in (("nothing", torch.zeros(0, 192)), ("without_shifts_of_cloned", cloned_rows), ("without_shift_of_other_table_voice", others))}
    print("TABLE", name, json.dumps(report["table"][name]), flush=True)
report["shift_length_table"] = {language: round(float(v.norm()), 4) for language, v in shift_table.items()}
report["shift_cloned_vs_table"] = {language: cosine(shift_cloned[language], shift_table[language]) for language in shift_cloned if language in shift_table}
report["shift_between_languages_table"] = {a: {b: cosine(shift_table[a], shift_table[b]) for b in shift_table if b > a} for a in shift_table}
if len(names) == 2:
    report["shift_one_table_voice_vs_other"] = {language: cosine(mean[f"{names[0]}_{language}"] - mean[f"{names[0]}_{args.home}"], mean[f"{names[1]}_{language}"] - mean[f"{names[1]}_{args.home}"])
                                                for language in shift_table}
torch.save({"home": args.home, "cloned": shift_cloned, "table": shift_table, "report": report}, args.output)
print("SV_LANGUAGE", json.dumps({k: v for k, v in report.items() if k != "table"}, ensure_ascii=False), flush=True)
