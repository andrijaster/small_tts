#!/bin/bash
#SBATCH --job-name=open-listen
#SBATCH --partition=defq
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# The same sentences and the same voices from several models, for a listening page (rad/DNEVNIK.md 9.12).
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=
OUT=${OUT:-$V/listen2}; mkdir -p $OUT
NATIVE="sr=sr_single_f1 en=fleurs_en_m03 fr=fleurs_fr_f01 zh=fleurs_zh_f01 de=fleurs_de_f01 es=fleurs_es_f01 ru=fleurs_ru_m01 ar=clartts_m1"
ALT="sr=fleurs_sr_f04 en=fleurs_en_f04 fr=fleurs_fr_m01 zh=fleurs_zh_m05 de=fleurs_de_m01 es=fleurs_es_m03 ru=fleurs_ru_f01 ar=fleurs_ar_f01"
for model in ${MODELS:-open1_s open1_s180f open1_p}; do
  say() { python $R/eval/open_say.py --checkpoint $V/$model/model/inference.pt --texts $R/eval/texts.jsonl --output $OUT --threads 2 "$@" 2>&1 | grep -E "^FAILED|Error|^RUN_DONE"; }
  say --name ${model}_native --limit 3 --voices $NATIVE &
  say --name ${model}_alt --limit 3 --voices $ALT &
  say --name ${model}_x_sr --limit 3 --voices all=sr_single_f1 &
done
wait
du -sh $OUT | cut -f1
echo OPEN_LISTEN_DONE
