#!/bin/bash
#SBATCH --job-name=open-readers
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# FLEURS-R has no reader labels: all clips of the 8 languages (train, dev, test; any length from 1.5 to 30 s) are
# grouped by voice (open_readers.py) -> $B/data/open/fleurs_r_readers.jsonl
B=${VOCA_WORK:?set VOCA_WORK to the working directory}; R=${VOCA_REPO:?set VOCA_REPO to this repository}; D=$B/data/open; PY=$B/compare/venv_small/bin/python
export HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
$PY $R/recipes/data/open_meta.py fleurs_r $D/fleurs_r --splits train dev test --longest 30 --output $D/fleurs_r_meta.jsonl
$PY $R/recipes/data/open_readers.py --meta $D/fleurs_r_meta.jsonl --output $D/fleurs_r_readers.jsonl --models $B/compare/sv_models --threads 16 2>&1 | grep -E "^READERS|^EMBEDDED|^OPEN_|Error|Traceback|  File"
echo OPEN_READERS_END
