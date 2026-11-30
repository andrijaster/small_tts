#!/bin/bash
#SBATCH --job-name=open-train
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# The model on freely licensed recordings, FROM SCRATCH (no weights of the internal models): the annotations of
# open_prep.sbatch / open_add.sbatch ($DATA), every reader a table voice in his or her own language, no voice loss.
#   NAME=open1_s DATA=$V/open1 CHUNK=3 STEPS=60000 sbatch open_train.sbatch       streaming from the first step
#   NAME=open1_n DATA=$V/open1 CHUNK=0 sbatch open_train.sbatch                   whole sentences
#   NAME=open1_s180 FROM=$V/open1_s STEPS=180000 ...                               the run FROM continued in a new folder
#   NAME=open1_s180f INIT=$V/open1_s180 STEPS=10000 ...                             a new run from the weights of INIT, STEPS more
# TRAIN_MORE="--silent-pauses --trim-edges 6 10": pauses unvoiced and the silence at the ends of the clips cut (9.9).
# CEP=200: a finer harmonic envelope (cep_causal; 80 is too coarse for low voices, 9.20); with INIT, the checkpoint must be
# widened first (open_widen.py).
# PITCH_FILTER (default 7; 0 = the first runs open1_s, open1_n, open1_s180, open2_s): the pitch filter inside the
# model, the same in training and in use (rad/DNEVNIK.md 6.16); FROM keeps the setting of the run it continues.
# After training (EVAL=0 skips it): the common test sentences (compare/texts.jsonl, LIMIT per language) are read by
# the native voice with the most clips of each language and by the voices CROSS in all eight languages; scored with
# the usual recogniser, and the voices compared with their recordings (open_voice_sim.py).
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
set -uo pipefail
NAME=${NAME:-open1_s}; CHUNK=${CHUNK:-3}; STEPS=${STEPS:-60000}; DATA=${DATA:-$V/open1}; WORK=$V/$NAME; RUN=$WORK/model; CMP=$B/compare
CROSS=${CROSS:-sr_single_f1 fleurs_de_f01 clartts_m1}
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv PYTHONPATH=${PYTHONPATH:-}:$CMP/pydeps HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
mkdir -p $RUN
python -c "import json,sys; c=json.load(open(sys.argv[1])); c['chunk_words']=int(sys.argv[3]); c['pitch_filter']=int(sys.argv[4]); c['cep_causal']=int(sys.argv[5]) or c['cep_causal']; json.dump(c, open(sys.argv[2], 'w'))" $DATA/config.json $WORK/config.json $CHUNK ${PITCH_FILTER:-7} ${CEP:-0}
[ -n "${FROM:-}" ] && [ ! -e $RUN/last.pt ] && cp $FROM/model/last.pt $RUN/last.pt
step_of() { python -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=True)['step'])" "$1" 2>/dev/null || echo 0; }
START=""
if [ -e $RUN/last.pt ]; then START="--resume $RUN/last.pt"
elif [ -n "${INIT:-}" ]; then START="--init-from $INIT/model/last.pt"; fi
[ -n "${INIT:-}" ] && STEPS=$(( $(step_of $INIT/model/last.pt) + STEPS ))
if [ "$(step_of $RUN/inference.pt)" -lt "$STEPS" ]; then
  python -m tiny_voca.train --train $DATA/annotations/train.jsonl --validation $DATA/annotations/validation.jsonl --config $WORK/config.json \
    --output $RUN --steps $STEPS --batch-frames 9000 --max-batch 32 --gan-ratio 0.7 --teacher-final 0 --gan-start 8000 --validation-size 96 \
    --max-seconds 79200 ${TRAIN_MORE:-} $START >> $WORK/train.log 2>&1 || { echo "FAILED train"; tail -30 $WORK/train.log; }
  tail -1 $WORK/train.log | cut -c1-700
fi
[ "$(step_of $RUN/inference.pt)" -ge "$STEPS" ] || { echo "training stopped at step $(step_of $RUN/inference.pt) of $STEPS"; exit 1; }
[ "${EVAL:-1}" = 0 ] && { echo OPEN_TRAIN_DONE $NAME; exit 0; }
OUT=$WORK/out; mkdir -p $OUT
NATIVE=$(python - $DATA/annotations/train.jsonl <<'PY'
import collections, json, sys
clips = collections.Counter(json.loads(line)["speaker"] for line in open(sys.argv[1], encoding="utf-8"))
best = {}
for name, count in clips.items():
    voice, language = name.rsplit("_", 1)
    if count > best.get(language, ("", 0))[1]:
        best[language] = (voice, count)
print(" ".join(f"{language}={voice}" for language, (voice, _) in sorted(best.items())))
PY
)
echo "NATIVE $NATIVE"
names="${NAME}_native"; pairs=""
CUDA_VISIBLE_DEVICES= python $R/eval/open_say.py --checkpoint $RUN/inference.pt --name ${NAME}_native --texts $R/eval/texts.jsonl --output $OUT --limit ${LIMIT:-40} --voices $NATIVE 2>&1 | grep -E "^FAILED|Error" | head -5 &
for voice in $CROSS; do
  names="$names ${NAME}_x_$voice"; pairs="$pairs ${NAME}_x_$voice=$voice"
  CUDA_VISIBLE_DEVICES= python $R/eval/open_say.py --checkpoint $RUN/inference.pt --name ${NAME}_x_$voice --texts $R/eval/texts.jsonl --output $OUT --limit ${LIMIT:-40} --voices all=$voice 2>&1 | grep -E "^FAILED|Error" | head -5 &
done
wait
python $R/eval/score.py --texts $R/eval/texts.jsonl --output $OUT --systems $names 2>&1 | grep -E "^SCORE|Error|Traceback" || echo "FAILED score"
$CMP/venv_small/bin/python $R/eval/open_voice_sim.py --manifest $DATA/manifest/train.jsonl --output $OUT --models $CMP/sv_models --threads 12 --systems $pairs 2>&1 | grep -E "^VOICE|Error|Traceback" || echo "FAILED voice_sim"
echo OPEN_TRAIN_DONE $NAME
