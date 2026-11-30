#!/bin/bash
#SBATCH --job-name=open-stream
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Streaming of the model on free recordings (RUN under $V): the checkpoint with every voice in every language
# (open_export.py), stream = whole utterance (stream_check.py), then the common test sentences word by word on ONE
# processor core with the voices VOICES: speed and time to first audio (run_ours.py, score.py).
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
set -uo pipefail
RUN=${RUN:-open2_ep}; W=$V/$RUN; CMP=$B/compare; OUT=$W/out_stream; mkdir -p $OUT
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv PYTHONPATH=${PYTHONPATH:-}:$CMP/pydeps HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
python $R/recipes/train/open_export.py $W/model/inference.pt $W/model/inference_all.pt
for voice in ${VOICES:-thorsten_m1 ljspeech_f1}; do
  CUDA_VISIBLE_DEVICES= python $R/scripts/stream_check.py $W/model/inference_all.pt $voice 2>&1 | grep -E "^largest|^first piece|STREAM_CHECK|Error|Traceback" | sed "s/^/STREAM $voice /"
done
CORE=$(taskset -cp $$ | sed 's/.*: //; s/[,-].*//'); names=""
for voice in ${VOICES:-thorsten_m1 ljspeech_f1}; do
  names="$names ${RUN}_stream_$voice"
  CUDA_VISIBLE_DEVICES= taskset -c $CORE python $R/eval/run_ours.py --checkpoint $W/model/inference_all.pt --name ${RUN}_stream_$voice --voice $voice --texts $R/eval/texts.jsonl --output $OUT --threads 1 --limit ${LIMIT:-40} 2>&1 | grep -E "^READ|^RUN_DONE|FAILED|Error|Traceback" | tail -12
done
python $R/eval/score.py --texts $R/eval/texts.jsonl --output $OUT --systems $names 2>&1 | grep -E "^SCORE|Error|Traceback" || echo "FAILED score"
echo OPEN_STREAM_DONE
