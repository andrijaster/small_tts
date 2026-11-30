#!/bin/bash
#SBATCH --job-name=cmp-pitchfix
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Pitch offsets per language for cloned voices, measured on speakers of the training split (clone_pitch_fix.py),
# then the usual cloning test on the 60 unseen speakers: Whisper, ECAPA similarity and pitch level.
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
set -uo pipefail
CMP=$B/compare; RUN=${RUN:-run8cf}; NEW=$V/${RUN}_po/model/inference.pt; OUT=${OUT:-$CMP/out_clone_po}; NAME=ours_${RUN}_po
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv PYTHONPATH=${PYTHONPATH:-}:$CMP/pydeps HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
mkdir -p $OUT
python $R/eval/clone_pitch_fix.py --checkpoint $V/$RUN/model/inference.pt --references $B/data/libri_refs/refs.jsonl --output $NEW --workers 16 2>&1 | grep -v -i warning
CORE=$(taskset -cp $$ | sed 's/.*: //; s/[,-].*//')
taskset -c $CORE python $R/eval/run_clone_ours.py --checkpoint $NEW --name $NAME --set $B/compare/clone_set.jsonl --output $OUT || echo "FAILED run_clone_ours"
python $R/eval/score.py --texts $B/compare/clone_set.jsonl --output $OUT --systems $NAME | grep -v "^   " || echo "FAILED score"
$CMP/venv_small/bin/python $R/eval/score_clone_sv.py --set $B/compare/clone_set.jsonl --output $OUT --models $CMP/sv_models --systems $NAME 2>&1 | grep -E "^SIM|Error|Traceback" || echo "FAILED similarity"
python $R/eval/clone_pitch.py --set $B/compare/clone_set.jsonl --output $OUT --systems $NAME --workers 16 2>&1 | grep -v -i warning
echo CMP_PITCHFIX_DONE
