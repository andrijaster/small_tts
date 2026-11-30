#!/bin/bash
#SBATCH --job-name=open-voices
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# How does a table voice depend on the amount of its recordings? Every voice of the model RUN reads LIMIT common
# sentences in its own language; recognition error (score.py) and similarity to the reader's recordings
# (open_voice_sim.py), printed with the hours of speech the voice has in training (DATA).
#   RUN=open2_ep DATA=$V/open2 [LIMIT=30] sbatch open_voices.sbatch      -> $V/<RUN>/out_voices, lines HOURS, SCORE, VOICE
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
set -uo pipefail
RUN=${RUN:-open2_ep}; DATA=${DATA:-$V/open2}; W=$V/$RUN; CMP=$B/compare; OUT=$W/out_voices; mkdir -p $OUT
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv PYTHONPATH=${PYTHONPATH:-}:$CMP/pydeps HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
python - $DATA/annotations/train.jsonl > $OUT/voices.txt <<'PY'
import collections, json, sys
hours, clips = collections.Counter(), collections.Counter()
for line in open(sys.argv[1], encoding="utf-8"):
    row = json.loads(line); hours[row["speaker"]] += row["frames"] * 256 / 24000 / 3600; clips[row["speaker"]] += 1
for name in hours:
    voice, language = name.rsplit("_", 1)
    print(voice, language, round(hours[name], 3), clips[name])
PY
sed "s/^/HOURS /" $OUT/voices.txt
names=""; pairs=""
while read voice lang hours clips; do
  names="$names pv_$voice"; pairs="$pairs pv_$voice=$voice"
  [ -e $OUT/pv_$voice/meta.json ] || echo "$voice $lang"
done < $OUT/voices.txt > $OUT/todo.txt
xargs -P ${SLURM_CPUS_PER_TASK:-8} -L 1 bash -c 'CUDA_VISIBLE_DEVICES= python '$R'/eval/open_say.py --checkpoint '$W'/model/inference.pt --name pv_$0 --texts '$CMP'/texts.jsonl --output '$OUT' --limit '${LIMIT:-30}' --voices $1=$0 --threads 1 > '$OUT'/pv_$0.log 2>&1 || echo "FAILED $0"' < $OUT/todo.txt
python $R/eval/score.py --texts $R/eval/texts.jsonl --output $OUT --systems $names --reuse 2>&1 | grep -E "^SCORE|Error|Traceback" || echo "FAILED score"
cd $CMP
$CMP/venv_small/bin/python $R/eval/open_voice_sim.py --manifest $DATA/manifest/train.jsonl --output $OUT --models $CMP/sv_models --threads ${SLURM_CPUS_PER_TASK:-8} --systems $pairs 2>&1 | grep -E "^VOICE|Error|Traceback" || echo "FAILED voice_sim"
echo OPEN_VOICES_DONE
