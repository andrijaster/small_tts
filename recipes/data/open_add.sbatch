#!/bin/bash
#SBATCH --job-name=open-add
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# More freely licensed corpora on top of an annotated set: the corpora SETS (open_meta.py, every reader a voice) go
# through manifest -> features -> forced alignment in $WORK/new and are joined with the annotations of OLD.
#   SETS="ljspeech thorsten siwis" OLD=$V/open1 WORK=$V/open2 sbatch open_add.sbatch
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
set -euo pipefail
D=$B/data/open; SETS=${SETS:-ljspeech thorsten siwis}; OLD=${OLD:-$V/open1}; WORK=${WORK:-$V/open2}; NEW=$WORK/new; LONGEST=${LONGEST:-20}
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
mkdir -p $NEW
for name in $SETS; do
  python $R/recipes/data/open_meta.py $name $D/$name --longest $LONGEST --output $NEW/meta_$name.jsonl
done
python - $OLD/config.json $NEW/config.json $WORK/config.json $NEW/meta_*.jsonl <<'PY'
import json, sys
from tiny_voca.config import Config
old = json.load(open(sys.argv[1]))
new = sorted({f"{row['voice']}_{row['lang']}" for path in sys.argv[4:] for row in map(json.loads, open(path, encoding="utf-8"))})
json.dump(Config.from_dict({**old, "speakers": new}).to_dict(), open(sys.argv[2], "w"))
json.dump(Config.from_dict({**old, "speakers": list(old["speakers"]) + new}).to_dict(), open(sys.argv[3], "w"))
print("CONDITIONS", len(old["speakers"]), "+", new)
PY
python -m tiny_voca.manifest --meta $NEW/meta_*.jsonl --output $NEW/manifest --config $NEW/config.json --seed open-1 \
  --validation-per-language 40 --test-per-language 20 > $NEW/manifest.log
for split in train validation test; do
  python -m tiny_voca.prepare --inputs $NEW/manifest/$split.jsonl --split $split --output $NEW/features --config $NEW/config.json \
    --workers ${SLURM_CPUS_PER_TASK:-8} --peak 0.95 --resume | tail -1
done
python -m tiny_voca.annotate --features $NEW/features --output $NEW/annotations --config $NEW/config.json --dataset-revision open-1 --resume > $NEW/annotate.log 2>&1 || { tail -20 $NEW/annotate.log; exit 1; }
python - $NEW/annotations/summary.json <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
for name, value in s["languages"].items():
    if value["clips"]:
        print("ALIGNMENT", name, json.dumps(value))
print("SPLITS", json.dumps({k: {"accepted": v["accepted"], "rejected": v["rejected"], "hours": v["accepted_hours"], "reasons": v["rejection_reasons"]} for k, v in s["splits"].items()}))
PY
python $R/scripts/merge_annotations.py --config $WORK/config.json --output $WORK/annotations --root $V $OLD/annotations $NEW/annotations | cut -c1-600
mkdir -p $WORK/manifest; cat $OLD/manifest/train.jsonl $NEW/manifest/train.jsonl > $WORK/manifest/train.jsonl
echo OPEN_ADD_DONE
