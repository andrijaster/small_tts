#!/bin/bash
#SBATCH --job-name=cmp-clone
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Comparison of voice cloning: every system clones the same 60 speakers it has never heard (one recording each) and
# reads the same sentences in every language it supports (compare/clone_set.jsonl). Then: word error rate with
# Whisper large-v3 and speaker similarity with a model none of the systems was trained with (ECAPA-TDNN).
#   sbatch cmp_clone.sbatch       (models are downloaded first on the login node: run_clone_*.py --download)
B=${VOCA_WORK:?set VOCA_WORK to the working directory}; R=${VOCA_REPO:?set VOCA_REPO to this repository}; C=$B/compare; OUT=${OUT:-$C/out_clone}
set -uo pipefail
mkdir -p $OUT
export HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1 TTS_HOME=$B/cache/tts COQUI_TOS_AGREED=1
DONE=""
for system in ${SYSTEMS:-xtts omni}; do
  case $system in xtts) name=xtts_v2;; omni) name=omnivoice;; esac
  $C/venv_$system/bin/python $C/run_clone_$system.py --set $B/compare/clone_set.jsonl --output $OUT ${LIMIT:+--limit $LIMIT} 2>&1 | grep -E "^(RUN_DONE|FAILED|OMNI|DOWNLOADED)|Error|Traceback" | cut -c1-300
  [ -e $OUT/$name/times.jsonl ] && DONE="$DONE $name" || echo "FAILED $system"
done
CORE=$(taskset -cp $$ | sed 's/.*: //; s/[,-].*//')
( set +u; source $R/recipes/env.sh
  export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv PYTHONPATH=$PYTHONPATH:$C/pydeps
  for run in ${OURS:-run8c run8cf}; do
    [ -e $V/$run/model/inference.pt ] || continue
    taskset -c $CORE python $R/eval/run_clone_ours.py --checkpoint $V/$run/model/inference.pt --name ours_$run --set $B/compare/clone_set.jsonl --output $OUT ${LIMIT:+--limit $LIMIT} || echo "FAILED ours $run"
    DONE="$DONE ours_$run"
  done
  python $R/eval/score.py --texts $B/compare/clone_set.jsonl --output $OUT --systems $DONE || echo "FAILED score"
  echo "$DONE" > $OUT/systems.txt )
unset HF_HUB_OFFLINE
HF_HUB_OFFLINE=1 $C/venv_small/bin/python $R/eval/score_clone_sv.py --set $B/compare/clone_set.jsonl --output $OUT --models $C/sv_models --systems $(cat $OUT/systems.txt) 2>&1 | grep -E "^SIM|Error|Traceback" || echo "FAILED similarity"
echo CMP_CLONE_DONE
