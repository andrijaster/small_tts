# Sourced by every job.
#   VOCA_REPO  this repository (code)
#   VOCA_WORK  the working directory: data, models (voca/<run>), logs, caches, the Python environment (venv)
#   VOCA_HOME  optional: a HOME for the job (clusters whose home directory is small or read-only)
export R=${VOCA_REPO:?set VOCA_REPO to this repository} B=${VOCA_WORK:?set VOCA_WORK to the working directory}
[ -n "${VOCA_HOME:-}" ] && export HOME=$VOCA_HOME
export V=$B/voca HF_HOME=$B/cache/hf PYTHONPATH=$R/src PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export TINY_VOCA_FRONTEND=own                 # English phonemes from dizione (no eSpeak)
export DIZIONE_DATA=$V/weights/phonemizer     # from the Hugging Face repository n4ze3m/tiny-voca
export NUMBA_CACHE_DIR=$B/cache/numba
export TINY_VOCA_DEPS=$V/pydeps_fr:$V/pydeps:$V/pydeps_l8   # front-end packages of the other languages, installed aside
[ -e $B/venv/bin/activate ] && source $B/venv/bin/activate
mkdir -p $V $B/logs
cd $V
