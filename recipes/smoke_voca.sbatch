#!/bin/bash
#SBATCH --job-name=cli_smoke
#SBATCH --partition=defq
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/slurm-%x-%j.out
# The voca command end to end on a handful of clips (LJSpeech and Thorsten), on the processor.
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
set -uo pipefail
T=$B/cache/cli_smoke; rm -rf "${T:?}"; mkdir -p $T; cd $T
export HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1 TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv CUDA_VISIBLE_DEVICES=
voca() { python -m tiny_voca.cli "$@"; }
voca check
voca presets
ls $B/data/open | tr "\n" " "; echo
LJ=$(find $B/data/open/ljspeech -name metadata.csv | head -1); echo "LJ $LJ"
mkdir -p $T/lj; head -60 $LJ > $T/lj/metadata.csv
voca meta --wavs $(dirname $LJ) --transcripts $T/lj/metadata.csv --lang en --voice anna --out $T/anna.jsonl
head -c 300 $T/anna.jsonl; echo
voca data --meta $T/anna.jsonl --out $T/data --workers 6 --device cpu
voca train --data $T/data --out $T/run --preset smoke --device cpu
voca speak --run $T/run --voice anna --lang en --text "This is a test of the whole way." --out $T/hello.wav
voca speak --run $T/run --voice anna --lang de --text "Guten Tag." --out $T/hallo.wav
ls -la $T/*.wav $T/run/model | cut -c25-120
echo CLI_SMOKE_DONE
