#!/bin/bash
#SBATCH --job-name=cmp-small
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Comparison with small processor TTS systems: every system reads the same 800 sentences (compare/texts.jsonl) on
# ONE processor core; then one recogniser (Whisper large-v3, on the graphics card) scores all of them.
#   sbatch cmp_small.sbatch        (models of the baselines must be downloaded first: run_small.py --download)
B=${VOCA_WORK:?set VOCA_WORK to the working directory}; R=${VOCA_REPO:?set VOCA_REPO to this repository}; C=$B/compare; OUT=${OUT:-$C/out}; E=$C/venv_small
set -uo pipefail
mkdir -p $OUT
CORE=$(taskset -cp $$ | sed 's/.*: //; s/[,-].*//')
echo "CPU $(lscpu | grep 'Model name' | sed 's/.*: *//') core $CORE"
export HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
for system in ${SYSTEMS:-piper kokoro}; do
  taskset -c $CORE $E/bin/python $R/eval/run_small.py --system $system --texts $R/eval/texts.jsonl --output $OUT --threads 1 ${LIMIT:+--limit $LIMIT} 2>&1 | grep -v -i warning || echo "FAILED $system"
done
source $R/recipes/env.sh
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv PYTHONPATH=$PYTHONPATH:$C/pydeps
OURS=""
for voice in ${VOICES:?set VOICES to the voices of the model that read the test}; do
  taskset -c $CORE python $R/eval/run_ours.py --checkpoint ${CHECKPOINT:?set CHECKPOINT to an exported model} --name ${NAME:-ours}_$voice --voice $voice \
    --texts $R/eval/texts.jsonl --output $OUT --threads 1 ${LIMIT:+--limit $LIMIT} || echo "FAILED ours $voice"
  OURS="$OURS ${NAME:-ours}_$voice"
done
python $R/eval/score.py --texts $R/eval/texts.jsonl --output $OUT --systems ${SYSTEMS:-piper kokoro} $OURS || echo "FAILED score"
echo CMP_SMALL_DONE
