#!/bin/bash
#SBATCH --job-name=open-voices-all
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Every table voice in every language: each voice of the model RUN reads LIMIT common sentences in each of the eight
# languages (the sentences after the first SKIP, which were looked at while the model was developed); recognition
# error (score.py) and similarity to the reader's recordings (open_voice_sim.py).
#   RUN=open2_ep DATA=$V/open2 [LIMIT=30 SKIP=40] sbatch open_voices_all.sbatch   -> $V/<RUN>/out_voices_all, lines SCORE, VOICE
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
set -uo pipefail
RUN=${RUN:-open2_ep}; DATA=${DATA:-$V/open2}; W=$V/$RUN; CMP=$B/compare; OUT=$W/out_voices_all; mkdir -p $OUT
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv PYTHONPATH=${PYTHONPATH:-}:$CMP/pydeps HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
python - $DATA/annotations/train.jsonl > $OUT/voices.txt <<'PY'
import json, sys
names = dict.fromkeys(json.loads(line)["speaker"] for line in open(sys.argv[1], encoding="utf-8"))
for name in names:
    print(*name.rsplit("_", 1))
PY
names=""; pairs=""
while read voice lang; do
  names="$names pv_$voice"; pairs="$pairs pv_$voice=$voice"
  [ -e $OUT/pv_$voice/meta.json ] || echo "$voice"
done < $OUT/voices.txt > $OUT/todo.txt
xargs -P ${SLURM_CPUS_PER_TASK:-8} -L 1 bash -c 'CUDA_VISIBLE_DEVICES= python '$R'/eval/open_say.py --checkpoint '$W'/model/inference.pt --name pv_$0 --texts '$R'/eval/texts.jsonl --output '$OUT' --skip '${SKIP:-40}' --limit '${LIMIT:-30}' --voices all=$0 --threads 1 > '$OUT'/pv_$0.log 2>&1 || echo "FAILED $0"' < $OUT/todo.txt
echo "SAID $(find $OUT -name '*.wav' | wc -l) clips"
python $R/eval/score.py --texts $R/eval/texts.jsonl --output $OUT --systems $names --reuse 2>&1 | grep -E "^SCORE|Error|Traceback" || echo "FAILED score"
cd $CMP
$CMP/venv_small/bin/python $R/eval/open_voice_sim.py --manifest $DATA/manifest/train.jsonl --output $OUT --models $CMP/sv_models --threads ${SLURM_CPUS_PER_TASK:-8} --systems $pairs 2>&1 | grep -E "^VOICE|Error|Traceback" || echo "FAILED voice_sim"
echo OPEN_VOICES_ALL_DONE
