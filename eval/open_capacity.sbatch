#!/bin/bash
#SBATCH --job-name=open-capacity
#SBATCH --partition=defq
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Throughput and memory of the model RUN on processor cores: N processes at once, each on its own core, each fed the
# common sentences word by word (run_ours.py, LIMIT per language). Printed per N: the sum over processes of audio
# seconds per second of computation, the median time to first audio, and the largest resident memory of a process.
# Then memory of one process that speaks one language only (LANGS, one run each).
#   RUN=open2_ep [VOICE=thorsten_m1] [COUNTS="1 2 4 8 16"] sbatch --gres=none open_capacity.sbatch
source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
set -uo pipefail
RUN=${RUN:-open2_ep}; VOICE=${VOICE:-thorsten_m1}; W=$V/$RUN; CMP=$B/compare; OUT=$W/out_capacity; mkdir -p $OUT
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv PYTHONPATH=${PYTHONPATH:-}:$CMP/pydeps HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=
[ -e $W/model/inference_all.pt ] || python $R/recipes/train/open_export.py $W/model/inference.pt $W/model/inference_all.pt
CORES=($(taskset -cp $$ | sed 's/.*: //' | python -c "import sys; print(*[c for part in sys.stdin.read().strip().split(',') for c in (range(int(part.split('-')[0]), int(part.split('-')[-1]) + 1))])"))
echo "CORES ${#CORES[@]} $(lscpu | grep 'Model name' | sed 's/.*: *//')"
one() { /usr/bin/time -f "%M" -o $OUT/$1.rss taskset -c $2 python $R/eval/run_ours.py --checkpoint $W/model/inference_all.pt --name $1 --voice $VOICE --texts $3 --output $OUT --threads 1 --limit ${LIMIT:-10} > $OUT/$1.log 2>&1; }
summary() { python - "$@" <<'PY'
import json, statistics, sys
label, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
speed, first, rss = 0.0, [], []
for name in names:
    rows = [json.loads(line) for line in open(f"{out}/{name}/times.jsonl")]
    speed += sum(r["audio_seconds"] for r in rows) / sum(r["synth_seconds"] for r in rows); first += [r["first_seconds"] for r in rows]
    rss.append(int(open(f"{out}/{name}.rss").read().split()[-1]) / 1024)
print("CAPACITY", label, json.dumps({"processes": len(names), "times_real_time_total": round(speed, 1), "per_process": round(speed / len(names), 1),
      "first_ms_median": round(1000 * statistics.median(first), 1), "first_ms_p95": round(1000 * sorted(first)[int(0.95 * len(first))], 1), "rss_mib_max": round(max(rss))}))
PY
}
for n in ${COUNTS:-1 2 4 8 16}; do
  [ $n -le ${#CORES[@]} ] || continue
  names=""
  for i in $(seq 0 $((n - 1))); do names="$names cap${n}_$i"; one cap${n}_$i ${CORES[$i]} $R/eval/texts.jsonl & done
  wait
  summary all_languages_$n $OUT $names
done
for lang in ${LANGS:-sr en}; do
  grep "\"lang\": \"$lang\"" $R/eval/texts.jsonl > $OUT/texts_$lang.jsonl
  one only_$lang ${CORES[0]} $OUT/texts_$lang.jsonl; summary only_$lang $OUT only_$lang
done
ls -la $W/model/inference.pt | awk '{print "FILE_BYTES", $5}'
echo OPEN_CAPACITY_DONE
