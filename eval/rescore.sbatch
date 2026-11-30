#!/bin/bash
#SBATCH --job-name=cmp-rescore
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# All systems of the comparison scored again with the current score.py (adds the capped error rate and keeps the
# transcripts); speed numbers are read from the stored times and do not change.
B=${VOCA_WORK:?set VOCA_WORK to the working directory}; R=${VOCA_REPO:?set VOCA_REPO to this repository}; C=$B/compare
set -uo pipefail
source $R/recipes/env.sh
export PYTHONPATH=$PYTHONPATH:$C/pydeps HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
for copy in out out_clone; do cp -n $C/$copy/scores.json $C/$copy/scores_before_capped.json; done
python $R/eval/score.py --texts $R/eval/texts.jsonl --output $C/out --reuse --systems $(cd $C/out && ls -d */ | tr -d /) || echo "FAILED score out"
python $R/eval/score.py --texts $B/compare/clone_set.jsonl --output $C/out_clone --reuse --systems $(cat $C/out_clone/systems.txt) || echo "FAILED score out_clone"
echo CMP_RESCORE_DONE
