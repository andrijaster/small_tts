#!/bin/bash
#SBATCH --job-name=clone_pair
#SBATCH --partition=defq
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# The cloning model trained further with a similarity loss on its own output (NEW) against the plain one (OLD),
# paired on the same test: speaker similarity by reader, predicted naturalness, recognition error.
#   OLD=open2c_a NEW=open2c_b sbatch --gres=none eval/clone_pair.sbatch
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
CMP=$B/compare; U=$CMP/utmos; export PYTHONUNBUFFERED=1 TORCH_HOME=$U/hub
OLD=${OLD:-open2c_a}; NEW=${NEW:-open2c_b}; PY=$CMP/venv_small/bin/python
A=$V/$OLD/out_clone/ours_$OLD; N=$V/$NEW/out_clone/ours_$NEW
cd $CMP
for model in resnet ecapa; do
  $PY $R/eval/clone_pair.py --set $CMP/clone_set.jsonl --models $CMP/sv_models --model $model --threads 16 --systems old=$A new=$N --against old 2>&1 | grep -E "^PAIR|Error|Traceback"
done
$PY $R/eval/utmos.py --repo $U/SpeechMOS --output $U/clone_$NEW.json --against old --systems old=$A new=$N 2>&1 | grep -E "^UTMOS|Error|Traceback"
export HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1 PYTHONPATH=$PYTHONPATH:$CMP/pydeps
for extra in "" "--capped"; do
  echo "== recognition error $extra"
  python $R/eval/open_ci.py --texts $CMP/clone_set.jsonl $extra --systems $V/$NEW/out_clone:ours_$NEW $V/$OLD/out_clone:ours_$OLD --against $V/$OLD/out_clone:ours_$OLD 2>&1 | grep -E "^CI|Error|Traceback"
done
echo CLONE_PAIR_DONE
