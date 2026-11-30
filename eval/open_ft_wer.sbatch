#!/bin/bash
#SBATCH --job-name=open_ft_wer
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Pronunciation of the voices fine-tuned on the released model (recipes/train/open_ft.sbatch): every glas_<speaker>.pt
# (the model after fine-tuning on all recordings of the speaker) reads the 800 common sentences, and the recogniser
# of the other tables scores them.
#   DIRS="out_open2_ep_tr1.0 out_open2_ep" sbatch open_ft_wer.sbatch        -> $C/out_ft_open/<dir>_<speaker>
B=${VOCA_WORK:?set VOCA_WORK to the working directory}; R=${VOCA_REPO:?set VOCA_REPO to this repository}; C=$B/compare; OUT=${OUT:-$C/out_ft_open}
set -uo pipefail
mkdir -p $OUT
source $R/recipes/env.sh
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv PYTHONPATH=$PYTHONPATH:$C/pydeps HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
SYSTEMS=""
for run in ${DIRS:-out_open2_ep_tr1.0 out_open2_ep}; do
  for checkpoint in $V/ft_voice/$run/glas_*.pt; do
    speaker=$(basename $checkpoint .pt); speaker=${speaker#glas_}
    SYSTEMS="$SYSTEMS ${run}_$speaker"
    [ -e $OUT/${run}_$speaker/meta.json ] && continue
    echo "$checkpoint $run $speaker"
  done
done > $OUT/todo.txt
xargs -P 12 -L 1 bash -c 'python '$R'/eval/run_ours.py --checkpoint $0 --name ${1}_$2 --voice $2 --texts '$R'/eval/texts.jsonl --output '$OUT' --threads 1 > '$OUT'/$1_$2.log 2>&1 || echo "FAILED $1 $2"' < $OUT/todo.txt
python $R/eval/score.py --texts $R/eval/texts.jsonl --output $OUT --systems $SYSTEMS --reuse || echo "FAILED score"
echo OPEN_FT_WER_DONE
