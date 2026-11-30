#!/bin/bash
#SBATCH --job-name=open-prep
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=48
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Training data of the model on freely licensed recordings, part 1 (what is on disk): FLEURS-R readers of the eight
# languages (found by open_readers.py; the test split is kept out for evaluation), the Serbian single reader and
# ClArTTS -> manifest, features, forced alignment in $V/open1 (the tiny_voca package).
#   sbatch open_prep.sbatch            MIN_CLIPS=100 readers with fewer clips are left out
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
set -euo pipefail
D=$B/data/open; WORK=${WORK:-$V/open1}; LONGEST=${LONGEST:-12}; MIN_CLIPS=${MIN_CLIPS:-100}
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
mkdir -p $WORK
python $R/recipes/data/open_meta.py sr_single $D/sr_single --longest $LONGEST --output $WORK/meta_sr_single.jsonl
python $R/recipes/data/open_meta.py clartts $D/clartts --longest $LONGEST --output $WORK/meta_clartts.jsonl
python - $D/fleurs_r_readers.jsonl $WORK/meta_fleurs_r.jsonl $LONGEST $MIN_CLIPS <<'PY'
import collections, json, sys
longest, least = float(sys.argv[3]), int(sys.argv[4])
kept, hours = [], collections.Counter()
for line in open(sys.argv[1], encoding="utf-8"):
    row = json.loads(line)
    if "/audio/test/" in row["path"] or row["reader_clips"] < least or not 1.5 <= row["dur"] <= longest:
        continue
    row["voice"] = row["voice"].replace("fleurs_r_", f"fleurs_{row['lang']}_")      # readers are numbered per language
    kept.append(row)
    hours[row["lang"], row["voice"]] += row["dur"] / 3600
with open(sys.argv[2], "w", encoding="utf-8") as out:
    for row in kept:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
by = collections.defaultdict(list)
for (language, voice), value in hours.items():
    by[language].append(round(value, 2))
print("FLEURS_READERS", json.dumps({language: {"readers": len(v), "hours": round(sum(v), 1), "each": sorted(v, reverse=True)} for language, v in by.items()}))
PY
python - $WORK/config.json $WORK/meta_*.jsonl <<'PY'
import json, sys
from tiny_voca.config import Config
speakers = sorted({f"{row['voice']}_{row['lang']}" for path in sys.argv[2:] for row in map(json.loads, open(path, encoding="utf-8"))})
json.dump(Config(speakers=tuple(speakers), shared_voice=True, stress_levels=13).to_dict(), open(sys.argv[1], "w"))
print("CONDITIONS", len(speakers))
PY
python -m tiny_voca.manifest --meta $WORK/meta_*.jsonl --output $WORK/manifest --config $WORK/config.json --seed open-1 \
  --validation-per-language 40 --test-per-language 20 > $WORK/manifest.log
for split in train validation test; do
  python -m tiny_voca.prepare --inputs $WORK/manifest/$split.jsonl --split $split --output $WORK/features --config $WORK/config.json \
    --workers ${SLURM_CPUS_PER_TASK:-8} --peak 0.95 --resume | tail -1
done
python -m tiny_voca.annotate --features $WORK/features --output $WORK/annotations --config $WORK/config.json --dataset-revision open-1 --resume > $WORK/annotate.log 2>&1 || { tail -20 $WORK/annotate.log; exit 1; }
python - $WORK/annotations/summary.json <<'PY'
import collections, json, sys
s = json.load(open(sys.argv[1]))
total = collections.defaultdict(lambda: [0, 0, 0])
for name, value in s["languages"].items():
    if value["clips"]:
        print("ALIGNMENT", name, json.dumps(value))
        t = total[name.rsplit("_", 1)[-1]]
        t[0] += value["clips"]; t[1] += value["accepted"]; t[2] += 1
for language, (clips, accepted, voices) in total.items():
    print("LANGUAGE", language, json.dumps({"voices": voices, "clips": clips, "accepted": accepted, "rejected_fraction": round(1 - accepted / clips, 3)}))
print("SPLITS", json.dumps({k: {"accepted": v["accepted"], "rejected": v["rejected"], "hours": v["accepted_hours"], "reasons": v["rejection_reasons"]} for k, v in s["splits"].items()}))
PY
echo OPEN_PREP_DONE
