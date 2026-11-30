#!/bin/bash
# Environments of the cloning baselines (one each: their requirements differ). torch as in the main environment.
B=${VOCA_WORK:?set VOCA_WORK to the working directory}; R=${VOCA_REPO:?set VOCA_REPO to this repository}; C=$B/compare
export HF_HOME=$B/cache/hf UV_CACHE_DIR=${UV_CACHE_DIR:-$B/cache/uv}
for name in xtts:coqui-tts omni:omnivoice; do
  E=$C/venv_${name%%:*}; pkg=${name##*:}
  [ -e $E/bin/python ] || $B/bin/uv venv $E --python 3.12
  $B/bin/uv pip install --python $E/bin/python torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -2
  $B/bin/uv pip install --python $E/bin/python $pkg soundfile pip --extra-index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -4
  $E/bin/python -c "import torch, importlib.metadata as m; print(\"CLONE_ENV\", \"$pkg\", m.version(\"$pkg\"), torch.__version__)" 2>&1 | tail -1
done
echo INSTALL_CLONE_DONE
