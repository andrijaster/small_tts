#!/bin/bash
#SBATCH --job-name=open-eval100
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# The full check of open_train.sbatch for models that were trained without it: for every run of RUNS the native
# voices and the voices CROSS read LIMIT common sentences per language; recognition error, similarity to the readers'
# recordings, and the paired difference of the native row to the run AGAINST (open_ci.py).
#   RUNS="open2_c200 open2_e5" AGAINST=open2_ep DATA=$V/open2 sbatch open_eval100.sbatch     -> $V/<run>/out100
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
set -uo pipefail
DATA=${DATA:-$V/open2}; CMP=$B/compare; AGAINST=${AGAINST:-open2_ep}; CROSS=${CROSS:-thorsten_m1 ljspeech_f1 sr_single_f1}
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv PYTHONPATH=${PYTHONPATH:-}:$CMP/pydeps HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
eval "$(sed -n '/^NATIVE=\$(python/,/^)/p' $R/recipes/train/open_train.sbatch)"
echo "NATIVE $NATIVE"
for run in ${RUNS:-open2_c200 open2_e5}; do
  OUT=$V/$run/out100; mkdir -p $OUT; names="${run}_native"; pairs=""
  CUDA_VISIBLE_DEVICES= python $R/eval/open_say.py --checkpoint $V/$run/model/inference.pt --name ${run}_native --texts $R/eval/texts.jsonl --output $OUT --limit ${LIMIT:-100} --voices $NATIVE 2>&1 | grep -E "^FAILED|Error" | head -5 &
  for voice in $CROSS; do
    names="$names ${run}_x_$voice"; pairs="$pairs ${run}_x_$voice=$voice"
    CUDA_VISIBLE_DEVICES= python $R/eval/open_say.py --checkpoint $V/$run/model/inference.pt --name ${run}_x_$voice --texts $R/eval/texts.jsonl --output $OUT --limit ${LIMIT:-100} --voices all=$voice 2>&1 | grep -E "^FAILED|Error" | head -5 &
  done
  wait
  python $R/eval/score.py --texts $R/eval/texts.jsonl --output $OUT --systems $names 2>&1 | grep -E "^SCORE|Error|Traceback" || echo "FAILED score"
  python $R/eval/open_ci.py --texts $R/eval/texts.jsonl --systems $OUT:${run}_native --against $V/$AGAINST/out:${AGAINST}_native 2>&1 | grep -E "^CI|Error|Traceback" | sed "s/^CI/CI_VS_$AGAINST/"
  ( cd $CMP; $CMP/venv_small/bin/python $R/eval/open_voice_sim.py --manifest $DATA/manifest/train.jsonl --output $OUT --models $CMP/sv_models --threads 8 --systems $pairs 2>&1 | grep -E "^VOICE|Error|Traceback" || echo "FAILED voice_sim" )
done
echo OPEN_EVAL100_DONE
