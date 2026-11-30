#!/bin/bash
#SBATCH --job-name=cmp-ft
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Pronunciation of the fine-tuned voices: every voice written by scripts/finetune_voice.py (glas_<speaker>.pt, the
# model after fine-tuning on all recordings of the speaker) reads the same 800 sentences as the other systems
# (compare/texts.jsonl), and the same recogniser scores them (score.py). The table voices of the base model on the
# same sentences are in $C/out (written by cmp_small.sbatch).
#   RUNS="tr10 tr0" sbatch cmp_ft.sbatch        -> $C/out_ft/ft_<run>_<speaker>
B=${VOCA_WORK:?set VOCA_WORK to the working directory}; R=${VOCA_REPO:?set VOCA_REPO to this repository}; C=$B/compare; OUT=${OUT:-$C/out_ft}
set -uo pipefail
mkdir -p $OUT
source $R/recipes/env.sh
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv PYTHONPATH=$PYTHONPATH:$C/pydeps HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
SYSTEMS=""
for run in ${RUNS:-tr10 tr0}; do
  for checkpoint in $V/ft_voice/out_donor_gan_f12k_$run/glas_*.pt; do
    speaker=$(basename $checkpoint .pt); speaker=${speaker#glas_}
    SYSTEMS="$SYSTEMS ft_${run}_$speaker"
    [ -e $OUT/ft_${run}_$speaker/meta.json ] && continue
    echo "$checkpoint ft_$run $speaker"
  done
done > $OUT/todo.txt
xargs -P 12 -L 1 bash -c 'python '$C'/run_ours.py --checkpoint $0 --name ${1}_$2 --voice $2 --texts '$C'/texts.jsonl --output '$OUT' --threads 1 > '$OUT'/$1_$2.log 2>&1 || echo "FAILED $1 $2"' < $OUT/todo.txt
python $R/eval/score.py --texts $R/eval/texts.jsonl --output $OUT --systems $SYSTEMS --reuse || echo "FAILED score"
echo CMP_FT_DONE
