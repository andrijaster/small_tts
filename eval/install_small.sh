#!/bin/bash
# Environment for the baseline systems of the comparison (small CPU TTS + measuring tools).
B=${VOCA_WORK:?set VOCA_WORK to the working directory}; R=${VOCA_REPO:?set VOCA_REPO to this repository}
source $B/code/env.sh
set -euo pipefail
E=$B/compare/venv_small
[ -e $E/bin/python ] || $B/bin/uv venv $E --python 3.12
$B/bin/uv pip install --python $E/bin/python torch torchaudio transformers accelerate kokoro "misaki[en,zh]" piper-tts speechbrain jiwer soundfile onnxruntime librosa uroman sentencepiece huggingface_hub
$E/bin/python -c "import torch, kokoro, piper, speechbrain, transformers; print(\"CMP_ENV_OK\", torch.__version__, transformers.__version__)"
