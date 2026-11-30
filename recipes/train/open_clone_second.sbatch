#!/bin/bash
#SBATCH --job-name=open-clone-second
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=10:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# The cloning model with the voice pulled to itself in the languages the voice never recorded. A sentence of a table
# voice is spoken once more through a cloned voice (--voice-swap), and that speech is pulled to the cloned voice as its
# own recordings have it by TWO frozen speaker networks: the one the voice is given as (WavLM x-vector) and an
# unrelated one (ECAPA-TDNN). One judge alone is satisfied without the voice changing for a third network; two are
# not. A frozen phoneme recogniser holds the content of the swapped sentence and a fence on the spectral balance
# keeps the gradient of the judges from turning into noise. The targets come from scripts/home_targets.py: every
# voice was recorded in one language, so its centre in that language stands in all eight.
# SWAP is the gradient of the first judge on the swapped speech as a fraction of the reconstruction gradient, SECOND
# that of the second judge:
#   NAME=open2c_d SWAP=0.3 sbatch open_clone_second.sbatch       the pulled model of the paper
#   NAME=open2c_c SWAP=1.0 sbatch open_clone_second.sbatch       pulled harder: more similar, less intelligible
# BASE is the plain cloning model (open_clone.sbatch), DATA its folder; the run is scored as there, by a third
# network (ResNet) that judged nothing in training.
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
CMP=$B/compare; D=${DATA:-$V/open2c}; BASE=${BASE:-$V/open2c_a}
export EXTRA_PYTHONPATH=${SPEECHBRAIN:-$V/pydeps_sb}           # speechbrain, for the second judge
export PYTHONPATH=$PYTHONPATH:$EXTRA_PYTHONPATH HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
[ -e $D/voices_home_ecapa.pt ] || python $R/scripts/home_targets.py --voices $D/voices.pt \
  --manifest $D/new/manifest/train.jsonl $D/new/manifest/validation.jsonl $D/new/manifest/test.jsonl \
  --table ${OLD:-$V/open2}/manifest/train.jsonl --judge-model $CMP/sv_models/ecapa \
  --output $D/voices_home.pt --output-second $D/voices_home_ecapa.pt 2>&1 | grep -E "^HOME_TARGETS|Error|Traceback"
[ -e $D/voices_home_ecapa.pt ] || { echo "FAILED targets"; exit 1; }
[ -n "${TARGETS_ONLY:-}" ] && { echo TARGETS_DONE; exit 0; }
export TRAIN_MORE="--silent-pauses --trim-edges 6 10 --pitch-outliers 0.55 --weights {\"pitch_spread\":0,\"pitch_swing\":2,\"envelope_spread\":5,\"pulse_shape\":10} --lr-half-life 300000 --voice-anchor own --voice-ratio 0.3 --voice-swap ${SWAP:-0.3} --voice-swap-content 2.0 --voice-swap-balance 1.0 --voice-swap-balance-from $BASE/model/last.pt --voice-swap-balance-margin 2.0 --voice-swap-targets $D/voices_home.pt --voice-swap-second $D/voices_home_ecapa.pt --voice-swap-second-model $CMP/sv_models/ecapa --voice-swap-second-ratio ${SECOND:-0.3}"
export DATA=$D OLD=${OLD:-$V/open2} NAME=${NAME:?} BASE STEPS=${STEPS:-10000} VOICE_HIDDEN=176
exec bash $R/recipes/train/open_clone.sbatch
