#!/bin/bash
#SBATCH --job-name=open-eval
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Does a table voice carry over to languages it has no recordings in? For the models RUNS (folders under $V): the
# voices CROSS read the common test sentences of all eight languages (open_say.py), scored with the usual recogniser.
#   RUNS="open1_s open1_n" CROSS="sr_single_f1 fleurs_de_f01 clartts_m1" sbatch open_eval.sbatch
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
set -uo pipefail
CMP=$B/compare
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv PYTHONPATH=${PYTHONPATH:-}:$CMP/pydeps HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
for run in ${RUNS:-open1_s open1_n}; do
  OUT=$V/$run/out; mkdir -p $OUT; names=""
  for voice in ${CROSS:-sr_single_f1 fleurs_de_f01 clartts_m1}; do
    name=${run}_x_$voice; names="$names $name"
    CUDA_VISIBLE_DEVICES= python $R/eval/open_say.py --checkpoint $V/$run/model/inference.pt --name $name --texts $R/eval/texts.jsonl --output $OUT \
      --limit ${LIMIT:-40} --voices all=$voice 2>&1 | grep -E "^READ|^RUN_DONE|^FAILED|Error" | head -20 &
  done
  wait
  python $R/eval/score.py --texts $R/eval/texts.jsonl --output $OUT --systems $names 2>&1 | grep -E "^SCORE|Error|Traceback" || echo "FAILED score"
  grep -q '"chunk_words": [1-9]' $V/$run/config.json && { python $R/scripts/stream_check.py $V/$run/model/inference.pt 2>&1 | grep -v -i warning | tail -6 || echo "FAILED stream_check"; }
done
echo OPEN_EVAL_DONE
