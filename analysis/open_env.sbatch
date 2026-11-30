#!/bin/bash
#SBATCH --job-name=open-env
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Envelope contrast of the runs RUNS (names under $V, checkpoint CKPT) against recordings (open_sharpen.py, no boost).
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1 PYTHONPATH=${PYTHONPATH:-}:$B/compare/pydeps
for run in $RUNS; do
  echo "RUN $run"
  CUDA_VISIBLE_DEVICES= python $R/analysis/open_sharpen.py --data $V/open2 --checkpoint $V/$run/model/${CKPT:-inference.pt} --texts $R/eval/texts.jsonl --out $V/listen3/env_$run \
    --tag _$run --boosts ${BOOSTS:-1} ${MORE:-} --pairs fleurs_en_m03:en thorsten_m1:en thorsten_m1:de fleurs_ru_m01:ru clartts_m1:ar ljspeech_f1:en sr_single_f1:sr 2>&1 | grep -E "^SHARP|Error|Traceback" &
done
wait
