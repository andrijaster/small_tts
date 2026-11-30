#!/bin/bash
#SBATCH --job-name=ft_against
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Fine-tuned voices and zero-shot cloning on one scale (eval/ft_against_clone.py), with both speaker networks.
# Runs on the processor: sbatch --gres=none ft_against_clone.sbatch
#   RUN=open2_ep CLONE=open2c_a
set -u
R=${VOCA_REPO:?}; W=${VOCA_WORK:?}; V=$W/voca; C=$W/compare; RUN=${RUN:-open2_ep}; CLONE=${CLONE:-open2c_a}
for model in resnet ecapa; do
  HF_HUB_OFFLINE=1 $C/venv_small/bin/python $R/eval/ft_against_clone.py --model $model --models $C/sv_models \
    --manifest $V/ft_voice/manifest/test.jsonl --set $C/clone_set.jsonl --output $C/ft_against_$model.json \
    --voices transfer=$V/ft_voice/out_${RUN}_tr1.0 plain=$V/ft_voice/out_$RUN \
    --cloned ours=$V/$CLONE/out_clone/ours_$CLONE xtts=$C/out_clone/xtts_v2 omnivoice=$C/out_clone/omnivoice 2>&1 | grep -E "^AGAINST|Error|Traceback"
done
echo FT_AGAINST_DONE
