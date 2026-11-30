"""Fine-tuned voices (scripts/finetune_voice.py) against their real speakers, with a speaker model that took no
part in training (ECAPA-TDNN): the same check as score_clone_sv.py.

python ft_sv.py --manifest ft_voice/manifest/test.jsonl --voices ft_voice/out_donor_gan_f12 [--models sv_models]
Truth of a speaker: the mean embedding of the speaker's test recordings (never used in fine-tuning). Ceiling: each
half of those recordings against the other half. Generated clips: glas_<speaker>_<minutes>min_<language>_<k>.wav.
"""
import argparse
import collections
import json
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier

parser = argparse.ArgumentParser()
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--voices", type=Path, required=True)
parser.add_argument("--models", type=Path, default=Path("sv_models"))
args = parser.parse_args()
torch.set_num_threads(8)
encoder = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(args.models / "ecapa"), run_opts={"device": "cpu"})
unit = torch.nn.functional.normalize


def embed(path):
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = torch.from_numpy(wave.mean(1))[None]
    if rate != 16000:
        wave = torchaudio.functional.resample(wave, rate, 16000)
    with torch.inference_mode():
        return unit(encoder.encode_batch(wave)[0, 0], dim=0)


real = collections.defaultdict(list)
for line in open(args.manifest, encoding="utf-8"):
    d = json.loads(line)
    real[d["voice_id"].split("_")[0]].append(embed(d["audio"]))
speakers = sorted(real)
truth = torch.stack([unit(torch.stack(real[s]).mean(0), dim=0) for s in speakers])
first = torch.stack([unit(torch.stack(real[s][0::2]).mean(0), dim=0) for s in speakers])
second = torch.stack([unit(torch.stack(real[s][1::2]).mean(0), dim=0) for s in speakers])
eye = torch.eye(len(speakers), dtype=torch.bool)
halves = first @ second.T
single = torch.stack([torch.stack([unit(torch.stack(real[s][1:]).mean(0), dim=0) @ real[s][0] for s in speakers])])
print("FT_SIM real", json.dumps({"speakers": len(speakers), "half_against_half": round(float(halves[eye].mean()), 4),
                                 "one_clip_against_rest": round(float(single.mean()), 4), "other_speaker": round(float(halves[~eye].mean()), 4)}), flush=True)
index = {s: i for i, s in enumerate(speakers)}
table = collections.defaultdict(lambda: collections.defaultdict(list))
for path in sorted(args.voices.glob("glas_*_*min_*_*.wav")):
    _, speaker, minutes, language, _ = path.stem.split("_")
    scores = truth @ embed(path)
    i = index[speaker]
    language = f"{minutes} {language}"
    table[language]["own"].append(float(scores[i]))
    table[language]["other"].append(float((scores.sum() - scores[i]) / (len(speakers) - 1)))
    table[language]["nearest"].append(float(int(scores.argmax()) == i))
    table[language]["speakers"].append(speaker)
for language, t in table.items():
    print("FT_SIM", language, json.dumps({"clips": len(t["own"]), "voices": len(set(t["speakers"])), "to_own_speaker": round(sum(t["own"]) / len(t["own"]), 4),
                                         "to_other_speakers": round(sum(t["other"]) / len(t["other"]), 4),
                                         "clip_nearest_is_own": round(sum(t["nearest"]) / len(t["nearest"]), 3)}), flush=True)
print("FT_SIM_DONE")
