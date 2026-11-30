"""How the energy of every voice is spread over the spectrum, for ``train.py --voice-swap-balance``.

python scripts/voice_balance.py --voices voices.pt --annotations ANNOTATIONS/train.jsonl --config config.json \
    --output voices_balance.pt [--meta META_LANGS.jsonl ...]

Per cloned voice of ``voices.pt`` (its training clips, in the language they were recorded in) and per condition of
a table voice: the mean of ``losses.BalanceLoss.profile`` over its recordings, the energy of each of ``--bands``
groups of mel filters in dB around their mean. In training a sentence spoken once more through a cloned voice may
differ in that profile from the same sentence in its table voice by (cloned voice - table voice), both in the home
language, where both were recorded.

``--meta``: clips of the cloned voices in other languages (synthesised by a multilingual cloning system), only to check that rule: it
predicts the profile of a voice in a language as table voice there + (voice - table voice) at home. The report
gives the mean error of that in dB, next to the error without the difference of the voices.

Written: ``voices`` (names, as in voices.pt), ``home``, ``bands``, ``voice`` [V, bands] (zeros: no clips),
``table`` {condition: [bands]}, ``report``.
"""
import argparse
import collections
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf
import torch

from tiny_voca.config import Config
from tiny_voca.losses import BalanceLoss
from tiny_voca.text import LANGUAGES, language_of, voice_of

parser = argparse.ArgumentParser()
parser.add_argument("--voices", type=Path, required=True)
parser.add_argument("--annotations", type=Path, required=True)
parser.add_argument("--config", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--meta", nargs="*", type=Path, default=[])
parser.add_argument("--bands", type=int, default=10)
parser.add_argument("--clips-per-voice", type=int, default=12)
parser.add_argument("--table-clips", type=int, default=400, help="Recordings per condition of a table voice")
parser.add_argument("--check-voices", type=int, default=300, help="Voices of --meta the rule is checked on")
parser.add_argument("--check-clips", type=int, default=8, help="Clips per voice and language for the check")
parser.add_argument("--shortest", type=float, default=1.5, help="Seconds; shorter clips say little about a voice")
parser.add_argument("--threads", type=int, default=16)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
torch.set_num_threads(1)
config = Config.from_dict(json.loads(args.config.read_text()))
measure = BalanceLoss(config.sample_rate, args.bands)
book = torch.load(args.voices, map_location="cpu", weights_only=True)
names, owner, real = book["voices"], book["owner"].long(), book["reference"].bool()
clip_owner = {identifier: int(o) for identifier, o, r in zip(book["ids"], owner.tolist(), real.tolist()) if not r}
clone = book["ids"][0].split("_", 2)[0]                             # ids of clips: <voice name>_<language>_<voice>x<clip>
home = collections.Counter(identifier.split("_", 2)[1] for identifier in clip_owner).most_common(1)[0][0]
root = Path(json.loads((args.annotations.parent / "annotations.json").read_text())["acoustic_root"])
picker = random.Random(args.seed)


def of_features(path):
    wave = torch.load(root / path, map_location="cpu", weights_only=True)["wave"].float()
    return measure.profile(wave[None], torch.tensor([len(wave)]))[0]


def of_recording(path):
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = torch.from_numpy(wave.mean(1))
    if rate != config.sample_rate:
        wave = __import__("torchaudio").functional.resample(wave, rate, config.sample_rate)
    return measure.profile(wave[None], torch.tensor([len(wave)]))[0]


def mean_profiles(function, groups):
    """{key: paths} -> {key: mean profile of its clips}."""
    jobs = [(key, path) for key, paths in groups.items() for path in paths]
    with ThreadPoolExecutor(args.threads) as pool:
        found = list(pool.map(lambda job: function(job[1]), jobs))
    total = collections.defaultdict(lambda: torch.zeros(args.bands))
    for (key, _), profile in zip(jobs, found):
        total[key] += profile / len(groups[key])
    return dict(total)


# 1. The cloned voices and the table voices, from the recordings the model is trained with.
cloned, table = collections.defaultdict(list), collections.defaultdict(list)
for line in open(args.annotations, encoding="utf-8"):
    row = json.loads(line)
    if row["frames"] * config.hop < args.shortest * config.sample_rate:
        continue
    if row["id"] in clip_owner:
        cloned[clip_owner[row["id"]]].append(row["path"])
    elif voice_of(row["speaker"]) != clone:
        table[row["speaker"]].append(row["path"])
cloned = {voice: picker.sample(paths, min(args.clips_per_voice, len(paths))) for voice, paths in cloned.items()}
table = {condition: picker.sample(paths, min(args.table_clips, len(paths))) for condition, paths in sorted(table.items())}
print(json.dumps({"home": home, "voices_with_clips": len(cloned), "clips": sum(map(len, cloned.values())),
                  "table": {condition: len(paths) for condition, paths in table.items()}}), flush=True)
voice = torch.zeros(len(names), args.bands)
for number, profile in mean_profiles(of_features, cloned).items():
    voice[number] = profile
table = mean_profiles(of_features, table)
table_voices = sorted({voice_of(condition) for condition in table})
at_home = torch.stack([table[f"{name}_{home}"] for name in table_voices]).mean(0)
report = {"home": home, "voices": len(cloned), "bands": args.bands,
          "voice_differs_from_table_db": round(float((voice[sorted(cloned)] - at_home).abs().mean()), 2),
          "table_home": {name: [round(v, 1) for v in table[f"{name}_{home}"].tolist()] for name in table_voices}}

# 2. The rule, on the clips the voices have in other languages.
if args.meta:
    index = {name: number for number, name in enumerate(names)}
    listed = collections.defaultdict(list)
    for path in args.meta:
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            if d["voice"] in index and index[d["voice"]] in cloned and d["lang"] in LANGUAGES and d["lang"] != home and d["dur"] >= args.shortest:
                listed[(index[d["voice"]], d["lang"])].append(d["path"])
    chosen = set(picker.sample(sorted({v for v, _ in listed}), min(args.check_voices, len({v for v, _ in listed}))))
    groups = {key: picker.sample(paths, args.check_clips) for key, paths in sorted(listed.items()) if key[0] in chosen and len(paths) >= args.check_clips}
    heard = mean_profiles(of_recording, groups)
    report["rule"] = {}
    for language in sorted({language for _, language in heard}):
        there = [name for name in table_voices if f"{name}_{language}" in table]
        if not there:
            continue
        table_there = torch.stack([table[f"{name}_{language}"] for name in there]).mean(0)
        voices = [v for v, l in heard if l == language]
        truth = torch.stack([heard[(v, language)] for v in voices])
        with_rule = (table_there + voice[voices] - at_home - truth).abs()
        without = (table_there - truth).abs()
        report["rule"][language] = {"voices": len(voices), "error_db": round(float(with_rule.mean()), 2), "error_without_db": round(float(without.mean()), 2),
                                    "error_per_band_db": [round(v, 1) for v in with_rule.mean(0).tolist()],
                                    "without_per_band_db": [round(v, 1) for v in without.mean(0).tolist()]}
        print("RULE", language, json.dumps(report["rule"][language]), flush=True)
print("BALANCE", json.dumps({k: v for k, v in report.items() if k != "rule"}), flush=True)
torch.save({"voices": names, "home": home, "bands": args.bands, "voice": voice, "table": table, "report": report}, args.output)
print("BALANCE_DONE", args.output)
