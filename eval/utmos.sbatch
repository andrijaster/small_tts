#!/bin/bash
#SBATCH --job-name=utmos
#SBATCH --partition=defq
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Predicted naturalness (eval/utmos.py) of the released model, of the two models before it (the repair of the robotic
# quality), of the from-scratch twins with and without streaming, of the small systems and of the cloning systems.
# Once: git clone --depth 1 --branch v1.2.0 https://github.com/tarepan/SpeechMOS $VOCA_WORK/compare/utmos/SpeechMOS
#   sbatch --gres=none eval/utmos.sbatch
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
set -uo pipefail
CMP=$B/compare; U=$CMP/utmos; export TORCH_HOME=$U/hub
PY=$CMP/venv_small/bin/python
NATIVE="ar=clartts_m1 de=thorsten_m1 en=ljspeech_f1 es=fleurs_es_f01 fr=siwis_f1 ru=fleurs_ru_m01 sr=sr_single_f1 zh=fleurs_zh_f01"
echo "== models, native voices"
$PY $R/eval/utmos.py --repo $U/SpeechMOS --output $U/native.json --against open2_ep --real $V/open2/manifest/train.jsonl --native "$NATIVE" --systems \
  open2_ep=$V/open2_ep/out/open2_ep_native open2_c200=$V/open2_c200/out100/open2_c200_native open2_e5=$V/open2_e5/out100/open2_e5_native \
  open2_fs=$V/open2_fs/out/open2_fs_native open2_fs_n=$V/open2_fs_n/out/open2_fs_n_native \
  piper=$CMP/out/piper mms=$CMP/out/mms kokoro=$CMP/out/kokoro 2>&1 | grep -E "^UTMOS|Error|Traceback"
for voice in thorsten_m1 ljspeech_f1 sr_single_f1; do
  echo "== one voice in all languages: $voice"
  $PY $R/eval/utmos.py --repo $U/SpeechMOS --output $U/x_$voice.json --against open2_ep --systems open2_ep=$V/open2_ep/out/open2_ep_x_$voice \
    open2_c200=$V/open2_c200/out100/open2_c200_x_$voice open2_e5=$V/open2_e5/out100/open2_e5_x_$voice 2>&1 | grep -E "^UTMOS|Error|Traceback"
done
echo "== cloning"
$PY $R/eval/utmos.py --repo $U/SpeechMOS --output $U/clone.json --against ours --systems ours=$V/${CLONE:-open2c_a}/out_clone/ours_${CLONE:-open2c_a} \
  xtts=$CMP/out_clone/xtts_v2 omnivoice=$CMP/out_clone/omnivoice 2>&1 | grep -E "^UTMOS|Error|Traceback"
echo UTMOS_ALL_DONE
