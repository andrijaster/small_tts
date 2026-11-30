#!/bin/bash
#SBATCH --job-name=open-dl
#SBATCH --partition=defq
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Freely licensed corpora for the model that can be published -> $B/data/open/<name> (see rad/DNEVNIK.md 9.1).
#   SETS="fleurs_r sr_single clartts asc" sbatch open_download.sbatch
B=${VOCA_WORK:?set VOCA_WORK to the working directory}; R=${VOCA_REPO:?set VOCA_REPO to this repository}; D=$B/data/open; PY=$B/compare/venv_small/bin/python
unset HF_HUB_OFFLINE; export HF_HOME=$D/.hf_cache HF_HUB_DISABLE_TELEMETRY=1
hf() {  # repository, folder, patterns...
  local repo=$1 folder=$2; shift 2
  $PY - "$repo" "$D/$folder" "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], repo_type="dataset", local_dir=sys.argv[2], allow_patterns=sys.argv[3:] or None, max_workers=8)
PY
}
for name in ${SETS:-fleurs_r sr_single clartts asc}; do
  [ -e $D/$name.done ] && continue
  mkdir -p $D/$name
  case $name in
    fleurs_r)   # google/fleurs-r, CC BY 4.0, 24 kHz (restored from the 16 kHz FLEURS recordings)
      hf google/fleurs-r fleurs_r $(for l in sr_rs en_us fr_fr cmn_hans_cn de_de es_419 ru_ru ar_eg; do echo "data/$l/*"; done) README.md || continue
      for f in $D/fleurs_r/data/*/audio/*.tar.gz; do mkdir -p ${f%.tar.gz} && tar xzf $f -C ${f%.tar.gz} && rm $f; done;;
    sr_single)  # daremc86/serbian_common_voice, CC BY 4.0, one female voice, 22.05 kHz
      hf daremc86/serbian_common_voice sr_single || continue;;
    clartts)    # MBZUAI/ClArTTS, CC BY 4.0, one male voice, Classical Arabic, 40.1 kHz
      hf MBZUAI/ClArTTS clartts || continue;;
    asc)        # Arabic Speech Corpus (Halabi 2016), one male voice, 48 kHz. Site: CC BY 4.0; README in the archive: research only -> not used
      (cd $D/asc && wget -q -c http://en.arabicspeechcorpus.com/arabic-speech-corpus.zip && unzip -q -o arabic-speech-corpus.zip && rm arabic-speech-corpus.zip) || continue;;
    ljspeech)   # LJ Speech 1.1, public domain, one female voice, 24 h, 22.05 kHz
      (cd $D/ljspeech && wget -q -c https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2 && tar xjf LJSpeech-1.1.tar.bz2 && rm LJSpeech-1.1.tar.bz2) || continue;;
    thorsten)   # Thorsten-Voice 2021.02 neutral, CC0, one male voice, 23 h, 22.05 kHz (Zenodo 10.5281/zenodo.5525342)
      (cd $D/thorsten && wget -q -c -O thorsten.tgz https://zenodo.org/api/records/5525342/files/thorsten-neutral_v03.tgz/content && tar xzf thorsten.tgz && rm thorsten.tgz) || continue;;
    siwis)      # SIWIS French Speech Synthesis Database, CC BY 4.0, one female voice, 44.1 kHz (datashare.ed.ac.uk/handle/10283/2353)
      (cd $D/siwis && wget -q -c -O siwis.zip https://datashare.ed.ac.uk/server/api/core/bitstreams/64de089d-0ad5-45cb-a1c0-b6b39ecf6225/content && unzip -q -o siwis.zip && rm siwis.zip) || continue;;
    *) echo "unknown set $name"; continue;;
  esac
  touch $D/$name.done; echo "DONE $name $(du -sh $D/$name | cut -f1)"
done
rm -rf $D/.hf_cache
echo OPEN_DL_DONE
