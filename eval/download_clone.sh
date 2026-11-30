#!/bin/bash
B=${VOCA_WORK:?set VOCA_WORK to the working directory}; R=${VOCA_REPO:?set VOCA_REPO to this repository}; C=$B/compare; cd $C
export HF_HOME=$B/cache/hf TTS_HOME=$B/cache/tts COQUI_TOS_AGREED=1
$C/venv_xtts/bin/python run_clone_xtts.py --set clone_set.jsonl --output out_clone --download 2>&1 | tail -3
$C/venv_omni/bin/python run_clone_omni.py --set clone_set.jsonl --output out_clone --download 2>&1 | tail -4
$C/venv_small/bin/python score_clone_sv.py --set clone_set.jsonl --output $C/out_sv_test --models $C/sv_models 2>&1 | tail -3
echo DOWNLOAD_CLONE_DONE
