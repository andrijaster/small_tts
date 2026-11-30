#!/bin/bash
#SBATCH --job-name=open-clone
#SBATCH --partition=defq
#SBATCH --exclude=dgx08
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Voice cloning for the model on freely licensed recordings: the same steps as voca8c.sbatch, but the many voices are
# the REAL recordings of LibriTTS-R (train-clean-100 and -360, PER_VOICE clips of every speaker), not copies made by
# another model.
#   1. LibriTTS-R clips -> rows of the condition klon_en (clone_manifest.py), features, forced alignment in $DATA/new;
#      joined with the annotations of the table voices (OLD). The two reference recordings of every speaker
#      ($B/data/libri_refs) are kept out of the training clips.
#   2. Speaker embeddings of every clip and of the references -> $DATA/voices.pt.
#      The clips of the table voices (OLD, real readers in eight languages) go into the same file, so a row of a
#      table voice is spoken through the embedding path VOICE_MIX of the time: cloning is trained in every language.
#   3. (TRAIN=1) the base model BASE is branched with --voices for STEPS more steps -> $V/$NAME; no voice loss.
#   4. The usual cloning test on 60 unseen speakers (compare/clone_set.jsonl): recogniser, two speaker networks, noise.
#   DATA=$V/open1c OLD=$V/open1 TRAIN=0 sbatch open_clone.sbatch                     data only
#   DATA=$V/open1c NAME=open1c_a BASE=$V/open1_s STEPS=60000 sbatch open_clone.sbatch
#   DATA=$V/open2c OLD=$V/open2 SEED=$V/open1c/new TRAIN=0 sbatch open_clone.sbatch    the same clips for the base on open2
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
export PYTHONPATH=${PYTHONPATH:-}${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}     # e.g. speechbrain for a second voice judge
set -euo pipefail
DATA=${DATA:-$V/open1c}; OLD=${OLD:-$V/open1}; NEW=$DATA/new; CMP=$B/compare; REFS=$B/data/libri_refs/refs.jsonl
PER_VOICE=${PER_VOICE:-40}; LONGEST=${LONGEST:-12}
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1
# SEED=$V/open1c/new: the LibriTTS-R features and alignments made for an earlier base are copied, and only what differs is redone.
[ -n "${SEED:-}" ] && [ ! -e $NEW ] && { mkdir -p $DATA; cp -r $SEED $NEW; echo "seeded from $SEED"; }
mkdir -p $NEW
if [ ! -e $DATA/annotations/annotations.json ]; then
  python $R/recipes/data/open_meta.py libritts_r $B/data/open/libritts_r --splits train-clean-100 train-clean-360 --longest $LONGEST --output $NEW/meta_all.jsonl
  python - $NEW/meta_all.jsonl $REFS $NEW/meta.jsonl $PER_VOICE <<'PY'
import collections, hashlib, json, sys
from pathlib import Path
references = {json.loads(line)["id"] for line in open(sys.argv[2], encoding="utf-8")}
by = collections.defaultdict(list)
for line in open(sys.argv[1], encoding="utf-8"):
    row = json.loads(line)
    if Path(row["path"]).stem not in references:
        row["voice"] = row["voice"].rsplit("_", 1)[1]          # the bare speaker number, as in refs.jsonl
        by[row["voice"]].append(row)
kept = [row for voice in sorted(by) for row in sorted(by[voice], key=lambda r: hashlib.sha1(r["path"].encode()).hexdigest())[:int(sys.argv[4])]]
with open(sys.argv[3], "w", encoding="utf-8") as out:
    for row in kept:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
print("CLONE_META", json.dumps({"voices": len(by), "clips": len(kept), "hours": round(sum(r["dur"] for r in kept) / 3600, 1)}))
PY
  python $R/scripts/clone_manifest.py --meta $NEW/meta.jsonl --existing $OLD/annotations --output $NEW/manifest ${VOICES:+--limit-voices $VOICES}
  python - $NEW/manifest <<'PY'      # no LibriTTS-R sentence is held out with the table voices: hold out a few SENTENCES (every clip of a text), by a hash of the text
import collections, hashlib, json, sys
from pathlib import Path
folder = Path(sys.argv[1])
key = lambda row: "".join(c for c in row["text"].casefold() if c.isalnum())
groups = collections.defaultdict(list)
for row in map(json.loads, open(folder / "train.jsonl", encoding="utf-8")):
    groups[key(row)].append({**row, "origin": "libritts_r"})
parts = {"validation": [], "test": [], "train": []}
for text in sorted(groups, key=lambda t: hashlib.sha1(t.encode()).hexdigest()):
    parts["validation" if len(parts["validation"]) < 200 else "test" if len(parts["test"]) < 100 else "train"] += groups[text]
parts["train"].sort(key=lambda r: r["id"])
for split, chosen in parts.items():
    with open(folder / f"{split}.jsonl", "a" if split != "train" else "w", encoding="utf-8") as out:
        for row in chosen:
            out.write(json.dumps({**row, "split": split}, ensure_ascii=False) + "\n")
print("CLONE_SPLITS", {split: len(chosen) for split, chosen in parts.items()})
PY
  python - $OLD/config.json $NEW/config.json $DATA/config.json <<'PY'
import json, sys
from tiny_voca.config import Config
from tiny_voca.text import LANGUAGES
old = json.load(open(sys.argv[1]))
new = tuple(f"klon_{language}" for language in LANGUAGES)
json.dump(Config.from_dict({**old, "speakers": new}).to_dict(), open(sys.argv[2], "w"))
json.dump(Config.from_dict({**old, "speakers": tuple(old["speakers"]) + new, "voice_dim": 512}).to_dict(), open(sys.argv[3], "w"))
PY
  # With SEED and the very same rows in all three manifests, the copied features and alignments are the answer already
  # (their resume checks name the folder they were made in, so they would refuse the copy or redo it).
  REUSE=0
  if [ -n "${SEED:-}" ] && cmp -s $NEW/manifest/train.jsonl $SEED/manifest/train.jsonl && cmp -s $NEW/manifest/validation.jsonl $SEED/manifest/validation.jsonl \
     && cmp -s $NEW/manifest/test.jsonl $SEED/manifest/test.jsonl && grep -q '"complete": true' $NEW/annotations/annotations.json; then REUSE=1; echo "manifests equal to $SEED: features and alignments reused"; fi
  [ $REUSE = 1 ] || for split in train validation test; do
    [ -s $NEW/manifest/$split.jsonl ] || continue
    python -m tiny_voca.prepare --inputs $NEW/manifest/$split.jsonl --split $split --output $NEW/features --config $NEW/config.json \
      --workers ${SLURM_CPUS_PER_TASK:-8} --peak 0.95 --resume | tail -1
  done
  [ $REUSE = 1 ] || python -m tiny_voca.annotate --features $NEW/features --output $NEW/annotations --config $NEW/config.json --dataset-revision open-clone-1 --resume > $NEW/annotate.log 2>&1 || { tail -20 $NEW/annotate.log; exit 1; }
  python - $NEW/annotations/summary.json <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
for name, value in s["languages"].items():
    if value["clips"]:
        print("ALIGNMENT", name, json.dumps(value))
print("SPLITS", json.dumps({k: {"accepted": v["accepted"], "rejected": v["rejected"], "hours": v["accepted_hours"], "reasons": v["rejection_reasons"]} for k, v in s["splits"].items()}))
PY
  python $R/scripts/merge_annotations.py --config $DATA/config.json --output $DATA/annotations --root $V $OLD/annotations $NEW/annotations | cut -c1-600
fi
[ -e $DATA/voices.pt ] || python $R/scripts/voice_vectors.py --manifest $(ls $NEW/manifest/{train,validation,test}.jsonl 2>/dev/null) --references $REFS --table $OLD/manifest/train.jsonl --output $DATA/voices.pt | grep -E "^VOICE_VECTORS|Error"
[ "${TRAIN:-1}" = 0 ] && { echo OPEN_CLONE_DATA_DONE; exit 0; }

NAME=${NAME:-open1c_a}; BASE=${BASE:-$V/open1_s}; WORK=$V/$NAME; RUN=$WORK/model; mkdir -p $RUN
# The model's own settings (streaming chunks, pitch filter, envelope size) are those of BASE; the voices are those of DATA.
# VOICE_HIDDEN=176: narrower projections of the speaker embedding, so that 88 table voices, the finer envelope and cloning
# together stay under five million parameters (5,018,371 -> 4,984,531).
python -c "import json,sys; d=json.load(open(sys.argv[1])); c={**json.load(open(sys.argv[3])), 'speakers': d['speakers'], 'voice_dim': d['voice_dim'], **({'voice_hidden': int(sys.argv[4])} if int(sys.argv[4]) else {})}; json.dump(c, open(sys.argv[2], 'w'))" $DATA/config.json $WORK/config.json $BASE/config.json ${VOICE_HIDDEN:-0}
step_of() { python -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=True)['step'])" "$1" 2>/dev/null || echo 0; }
[ -e $WORK/steps ] || echo $(( $(step_of $BASE/model/last.pt) + ${STEPS:-60000} )) > $WORK/steps
TARGET=$(cat $WORK/steps)
START="--init-from $BASE/model/last.pt --new-data"; [ -e $RUN/last.pt ] && START="--resume $RUN/last.pt"
if [ "$(step_of $RUN/inference.pt)" -lt "$TARGET" ]; then
  python -m tiny_voca.train --train $DATA/annotations/train.jsonl --validation $DATA/annotations/validation.jsonl --config $WORK/config.json \
    --output $RUN --steps $TARGET --batch-frames 9000 --max-batch 32 --gan-ratio 0.7 --teacher-final 0 --gan-start 8000 --validation-size 180 \
    --max-seconds 79200 --voices $DATA/voices.pt --voice-mix ${VOICE_MIX:-0.5} ${TRAIN_MORE:-} $START >> $WORK/train.log 2>&1 || { echo "FAILED train"; tail -30 $WORK/train.log; }
  tail -1 $WORK/train.log | cut -c1-700
fi
[ "$(step_of $RUN/inference.pt)" -ge "$TARGET" ] || { echo "training stopped at step $(step_of $RUN/inference.pt) of $TARGET"; exit 1; }
set +e
export PYTHONPATH=${PYTHONPATH:-}:$CMP/pydeps
OUT=$WORK/out_clone; SYS=ours_$NAME; mkdir -p $OUT
CORE=$(taskset -cp $$ | sed 's/.*: //; s/[,-].*//')
taskset -c $CORE python $R/eval/run_clone_ours.py --checkpoint $RUN/inference.pt --name $SYS --set $B/compare/clone_set.jsonl --output $OUT 2>&1 | grep -E "^READ|^RUN_DONE|FAILED|Error" | tail -12
python $R/eval/score.py --texts $B/compare/clone_set.jsonl --output $OUT --systems $SYS 2>&1 | grep -E "^SCORE|Error|Traceback" || echo "FAILED score"
$CMP/venv_small/bin/python $R/eval/score_clone_sv.py --set $B/compare/clone_set.jsonl --output $OUT --models $CMP/sv_models --systems $SYS 2>&1 | grep -E "^SIM|Error|Traceback" || echo "FAILED similarity"
$CMP/venv_small/bin/python $R/eval/score_clone_sv.py --model resnet --set $B/compare/clone_set.jsonl --output $OUT --models $CMP/sv_models --systems $SYS 2>&1 | grep -E "^SIM|Error|Traceback" | sed "s/^SIM/SIM3/" || echo "FAILED similarity resnet"
$CMP/venv_small/bin/python $R/eval/noise_measure.py --set $B/compare/clone_set.jsonl --systems $SYS=$OUT/$SYS 2>&1 | grep -E "^NOISE|Error|Traceback" || echo "FAILED noise"
$CMP/venv_small/bin/python $R/eval/noise_bands.py --set $B/compare/clone_set.jsonl --systems $SYS=$OUT/$SYS 2>&1 | grep -E "^BANDS|Error|Traceback" || echo "FAILED bands"
echo OPEN_CLONE_DONE $NAME
