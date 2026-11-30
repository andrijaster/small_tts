#!/bin/bash
#SBATCH --job-name=open-align
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# How much of the freely licensed recordings does our pipeline accept? A sample of every corpus under $B/data/open
# goes through manifest -> features -> forced alignment (the tiny_voca package), one condition per corpus and language,
# and the share of clips the aligner rejects is printed per condition.
#   CLIPS=300 SETS="libritts_r fleurs_r sr_single clartts" WORK=$V/open_align sbatch open_align.sbatch
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
set -euo pipefail
CLIPS=${CLIPS:-300}; LONGEST=${LONGEST:-12}; D=$B/data/open; WORK=${WORK:-$V/open_align}
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
rm -rf $WORK; mkdir -p $WORK
for name in ${SETS:-libritts_r fleurs_r sr_single clartts}; do
  case $name in libritts_r) more="--splits train-clean-100 --per-voice 2";; *) more="";; esac
  python $R/recipes/data/open_meta.py $name $D/$name $more --single-voice --longest $LONGEST --output $WORK/meta_$name.jsonl
done
python - $WORK/config.json $WORK/meta_*.jsonl <<'PY'
import json, sys
from tiny_voca.config import Config
speakers = sorted({f"{row['voice']}_{row['lang']}" for path in sys.argv[2:] for row in map(json.loads, open(path, encoding="utf-8"))})
json.dump(Config(speakers=tuple(speakers), shared_voice=True, stress_levels=13).to_dict(), open(sys.argv[1], "w"))
print("CONDITIONS", speakers)
PY
python -m tiny_voca.manifest --meta $WORK/meta_*.jsonl --output $WORK/manifest --config $WORK/config.json --seed open-1 \
  --limit-per-language $CLIPS --validation-per-language 4 --test-per-language 2 | cut -c1-2000
for split in train validation test; do
  python -m tiny_voca.prepare --inputs $WORK/manifest/$split.jsonl --split $split --output $WORK/features --config $WORK/config.json \
    --workers ${SLURM_CPUS_PER_TASK:-8} --peak 0.95 --resume
done
python -m tiny_voca.annotate --features $WORK/features --output $WORK/annotations --config $WORK/config.json --dataset-revision open-test --resume
python - $WORK/annotations/summary.json <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
for name, value in s["languages"].items():
    if value["clips"]:
        print("ALIGNMENT", name, json.dumps(value))
print("REJECTIONS", json.dumps({k: v["rejection_reasons"] for k, v in s["splits"].items()}))
PY
echo OPEN_ALIGN_DONE
