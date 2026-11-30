"""Cut what a synthetic clip says after its sentence.

python scripts/trim_tails.py ANNOTATIONS [--audible-db 30] [--keep-frames 12]
Clips made by a large TTS model often go on after the text: a pause and then a short sound (a breath, the start of
another word), or they stop at full level. The alignment puts everything from the first silent frame after the
last phoneme on the end token, so the small model would learn to make those sounds. For every row of the
annotation folder: the frames after the last phoneme are kept while they are quiet (at most --keep-frames);
when something audible follows a pause of at least --pause-frames (two frames within --audible-db of the clip's loudest frame), the clip is cut
there, in the feature file and in the row. A clip whose last sample is far from zero gets a short fade.
Rows are marked (``tail``), so a second run changes nothing.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tiny_voca.align import frame_energy_db
from tiny_voca.config import Config
from tiny_voca.text import PHONE_IDS

parser = argparse.ArgumentParser()
parser.add_argument("annotations", type=Path)
parser.add_argument("--config", type=Path, required=True)
parser.add_argument("--audible-db", type=float, default=30.0)
parser.add_argument("--keep-frames", type=int, default=12)
parser.add_argument("--pause-frames", type=int, default=10, help="Quiet frames (about 107 ms) that must lie between the sentence and the sound")
args = parser.parse_args()
c = Config.from_dict(json.loads(args.config.read_text()))
root = Path(json.loads((args.annotations / "annotations.json").read_text())["acoustic_root"])
total = {"rows": 0, "cut": 0, "frames_removed": 0, "faded": 0, "ended_loud": 0}
for split in ("train", "validation", "test"):
    path = args.annotations / f"{split}.jsonl"
    if not path.exists():
        continue
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    for row in rows:
        total["rows"] += 1
        if "tail" in row:
            continue
        file = root / row["path"]
        stored = torch.load(file, map_location="cpu", weights_only=True)
        wave = stored["wave"].numpy().copy()
        last = max(k for k, token in enumerate(row["tokens"]) if token in PHONE_IDS)
        end = int(sum(row["durations"][:last + 1]))
        level = frame_energy_db(wave, c.hop)
        audible = level > level.max() - args.audible_db
        after = audible[end:]
        quiet = int(np.argmax(after)) if after.any() else len(after)        # quiet frames right after the last phoneme
        removed, keep = 0, len(after)
        # Something audible after a real pause. A shorter gap is left alone: it is the closure before the release
        # of a final stop (the end token starts at the first silent frame after the middle of the last phoneme).
        if quiet >= args.pause_frames and after[quiet:].sum() >= 2:
            keep = min(quiet, args.keep_frames)
            removed = len(after) - keep
        total["ended_loud"] += bool(audible[-2:].any())
        fade = removed > 0 or abs(float(wave[-1])) > 0.05 * float(np.abs(wave).max() + 1e-9)
        if removed or fade:
            frames = end + keep
            wave = wave[:frames * c.hop]
            size = min(192, len(wave))
            wave[-size:] *= np.linspace(1.0, 0.0, size, dtype=wave.dtype)
            stored = {**stored, "wave": torch.from_numpy(wave), "mel": stored["mel"][:frames].clone(), "prosody": stored["prosody"][:frames].clone()}
            temporary = file.with_suffix(".tmp")
            torch.save(stored, temporary)
            temporary.replace(file)
            if removed:
                durations = list(row["durations"][:last + 1]) + [0] * (len(row["tokens"]) - last - 1)
                durations[-1] = keep
                row.update(durations=durations, frames=frames)
                total["cut"] += 1
                total["frames_removed"] += removed
            total["faded"] += 1
        row["tail"] = removed
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(path)
total["seconds_removed_per_cut"] = round(total["frames_removed"] * c.hop / c.sample_rate / max(total["cut"], 1), 3)
print("TRIM_TAILS", json.dumps(total))
