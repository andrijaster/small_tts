#!/bin/bash
#SBATCH --partition=defq
#SBATCH --job-name=open_ci
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Confidence intervals for the tables of the paper (9.24): recognition error (open_ci.py, from kept transcripts)
# and voice similarity (open_voice_sim.py, clips resampled).  RUN=open2_ep DATA=$V/open2 sbatch --gres=none open_ci.sbatch
B=${VOCA_WORK:?set VOCA_WORK to the working directory}; R=${VOCA_REPO:?set VOCA_REPO to this repository}; V=$B/voca; CMP=$B/compare
RUN=${RUN:-open2_ep}; DATA=${DATA:-$V/open2}; OUT=$V/$RUN/out
source $R/recipes/env.sh
export HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1 PYTHONPATH=$PYTHONPATH:$CMP/pydeps
names="${RUN}_native ${RUN}_x_thorsten_m1 ${RUN}_x_ljspeech_f1 ${RUN}_x_sr_single_f1"
python $R/eval/open_ci.py --texts $R/eval/texts.jsonl --output $OUT --systems $names --against ${RUN}_native 2>&1 | grep -E "^CI|Error|Traceback" || echo "FAILED ci"
cd $CMP
$CMP/venv_small/bin/python $R/eval/open_voice_sim.py --manifest $DATA/manifest/train.jsonl --output $OUT --models $CMP/sv_models --threads 8 \
  --systems ${RUN}_x_thorsten_m1=thorsten_m1 ${RUN}_x_ljspeech_f1=ljspeech_f1 ${RUN}_x_sr_single_f1=sr_single_f1 2>&1 | grep -E "^VOICE|Error|Traceback" || echo "FAILED voice_sim"
