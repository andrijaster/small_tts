#!/bin/bash
#SBATCH --job-name=open-ft
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=100G
#SBATCH --time=10:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# A new voice from recordings in ONE language, on the model trained on free recordings (RUN under $V): 12 English
# readers of LibriTTS-R that the model has not seen ($V/ft_voice: manifest, features, alignment; libri_speakers.py),
# each with 10 s, 30 s, 1 min and all of their recordings. Rhythm and intonation come from the table voice nearest
# in pitch; the acoustic layers and the vocoder learn the speaker, with the discriminators of the main training
# (scripts/finetune_voice.py --mode donor). TRANSFER: texts of the table voices (DATA) in the other languages are
# spoken with the new voice and pulled to the speaker's embedding. Then the voices against their real speakers
# with a speaker model that took no part in training (ft_sv.py).
# The checkpoint must name every voice in every language (inference_all.pt of open_export.py): the table voices are
# measured in all languages next to the new ones.
#   RUN=open2_ep DATA=$V/open2 [TRANSFER=1.0] sbatch open_ft.sbatch      -> $V/ft_voice/out_<RUN>[_tr<TRANSFER>]
#   SPEAKERS=1 STEPS=3 MINUTES=0.17 DEVICE=cpu TAG=_smoke sbatch --gres=none open_ft.sbatch
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
set -uo pipefail
RUN=${RUN:-open2_ep}; DATA=${DATA:-$V/open2}; FT=$V/ft_voice; CMP=$B/compare
OUT=$FT/out_${RUN}${TRANSFER:+_tr$TRANSFER}${TAG:-}
[ -e $FT/annotations/annotations.json ] || { echo "no annotated speakers in $FT"; exit 1; }
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
python $R/scripts/finetune_voice.py --checkpoint $V/$RUN/model/${CKPT:-inference_all.pt} --annotations $FT/annotations --config $FT/config.json \
  --output $OUT --minutes ${MINUTES:-0.17 0.5 1 0} --steps ${STEPS:-1000} --mode ${MODE:-donor} --critics $V/$RUN/model/last.pt \
  --gan-ratio ${GAN:-0.7} ${TRANSFER:+--transfer $DATA/annotations --transfer-config $DATA/config.json --transfer-ratio $TRANSFER} \
  ${SPEAKERS:+--speakers $SPEAKERS} --keep 12 --keep-all --device ${DEVICE:-cuda} 2>&1 | grep -vE "Warning|warn" | cut -c1-400 | tail -${LINES_KEPT:-80}
$CMP/venv_small/bin/python $R/eval/ft_sv.py --manifest $FT/manifest/test.jsonl --voices $OUT --models $CMP/sv_models 2>&1 | grep -vE "Warning|warn" | cut -c1-600 | tail -40
echo OPEN_FT_DONE $OUT
