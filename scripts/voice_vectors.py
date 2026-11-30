"""Speaker embeddings of the clips of cloned voices and of the recordings they were copied from.

python scripts/voice_vectors.py --manifest MANIFEST/train.jsonl [...] --references REFS.jsonl [--table MANIFEST ...] --output voices.pt
Writes what ``tiny_voca.data.VoiceBook`` reads: ``ids`` (manifest ids; ``ref:<voice>:<clip>`` for recordings of the
real speaker), ``owner`` (voice of each row), ``reference`` (real recording or not), ``vectors`` [N, D] float16,
``voices`` (names). Clips are embedded in batches of nearly equal length, each cut to the shortest of its batch.
"""
import argparse
import json
from pathlib import Path

import soundfile as sf
import torch

from tiny_voca.voice import VoiceEncoder

parser = argparse.ArgumentParser()
parser.add_argument("--manifest", nargs="+", type=Path, required=True)
parser.add_argument("--references", type=Path, help="refs.jsonl of code/libri_refs.py")
parser.add_argument("--table", nargs="*", type=Path, default=[], help="Manifests of table voices whose clips go into the book too: real "
                    "readers, so that the embedding path is trained in their languages (the voice is the condition without its language)")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--device", default="cuda")
parser.add_argument("--batch", type=int, default=64)
parser.add_argument("--seconds", type=float, default=12.0)
args = parser.parse_args()
items = []          # (id, voice, reference, path)
for path in args.manifest:
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        items.append((d["id"], d["id"].split("_", 2)[2].split("x")[0], False, d["audio"]))
for path in args.table:
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        items.append((d["id"], d["voice_id"].rsplit("_", 1)[0], False, d["audio"]))
names = sorted({voice for _, voice, _, _ in items})
if args.references:
    known = set(names)
    for line in open(args.references, encoding="utf-8"):
        d = json.loads(line)
        if d["speaker"] in known:
            items.append((f"ref:{d['speaker']}:{d['clip']}", d["speaker"], True, d["path"]))
encoder = VoiceEncoder(args.device)
waves = []
for _, _, _, path in items:
    info = sf.info(path)
    waves.append((info.frames / info.samplerate, info.samplerate))
vectors = torch.zeros(len(items), encoder.size, dtype=torch.float16)
for rate in sorted({rate for _, rate in waves}):
    order = sorted((k for k in range(len(items)) if waves[k][1] == rate), key=lambda k: waves[k][0])
    for start in range(0, len(order), args.batch):
        chosen = order[start:start + args.batch]
        loaded = [sf.read(items[k][3], dtype="float32")[0] for k in chosen]
        loaded = [wave if wave.ndim == 1 else wave.mean(1) for wave in loaded]
        size = min(min(len(wave) for wave in loaded), int(args.seconds * rate))
        vectors[chosen] = encoder.embed(torch.stack([torch.from_numpy(wave[:size]) for wave in loaded]), rate).cpu().to(torch.float16)
        if start % (args.batch * 200) == 0:
            print(f"{rate} Hz: {start}/{len(order)}", flush=True)
index = {name: number for number, name in enumerate(names)}
torch.save({"ids": [item[0] for item in items], "voices": names, "owner": torch.tensor([index[item[1]] for item in items]),
            "reference": torch.tensor([item[2] for item in items]), "vectors": vectors}, args.output)
own = torch.tensor([index[item[1]] for item in items]); real = torch.tensor([item[2] for item in items]); v = vectors.float()
centroid = torch.nn.functional.normalize(torch.zeros(len(names), encoder.size).index_add_(0, own[~real], v[~real]), dim=-1)
print("VOICE_VECTORS", json.dumps({"voices": len(names), "clips": int((~real).sum()), "references": int(real.sum()),
      "clip_to_own_voice": round(float((v[~real] * centroid[own[~real]]).sum(-1).mean()), 4),
      "reference_to_own_voice": round(float((v[real] * centroid[own[real]]).sum(-1).mean()), 4) if bool(real.any()) else None,
      "voice_to_other_voice": round(float((centroid @ centroid.T).fill_diagonal_(0).sum() / max(len(names) * (len(names) - 1), 1)), 4)}))
