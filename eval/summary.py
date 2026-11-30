"""Short tables from the score files of the comparison (scores.json of out, out_clone, out_ft)."""
import json
import sys
from pathlib import Path

import numpy as np

C = Path(sys.argv[1])
L = ["sr", "en", "fr", "zh", "de", "es", "ru", "ar"]
s = json.loads((C / "out_ft/scores.json").read_text())
for run in ("tr10", "tr0"):
    names = [n for n in s if n.startswith(f"ft_{run}_")]
    print(run, len(names), "voices")
    for key in ("wer", "wer_capped", "exact"):
        print("  ", key, " ".join(f"{l} {100 * np.mean([s[n]['languages'][l][key] for n in names]):.1f}" for l in L))
    worst = sorted((round(float(np.mean([s[n]["languages"][l]["wer_capped"] for l in L])), 4), n) for n in names)
    print("   best/worst voice:", worst[0], worst[-1])
for folder in ("out", "out_clone"):
    o = json.loads((C / folder / "scores.json").read_text())
    for n in o:
        for key in ("wer", "wer_capped"):
            print(n, key, " ".join(f"{l} {100 * v[key]:.1f}" for l, v in o[n]["languages"].items() if key in v))
