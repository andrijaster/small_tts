source ${VOCA_REPO:?set VOCA_REPO to this repository}/recipes/env.sh
export TINY_VOCA_SR_ACCENTS=$B/accent/sr_accent.tsv HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=
OUT=$V/listen3; mkdir -p $OUT; P=${P:-q}; M=${CKPT:-$V/${RUN:-open2_q}/model/inference.pt}
say() { python $R/eval/open_say.py --checkpoint $M --texts $R/eval/texts.jsonl --output $OUT --threads 3 --limit 3 "$@" 2>&1 | grep -E "^FAILED|Error|^RUN_DONE"; }
say --name ${P}_thorsten --voices all=thorsten_m1 &
say --name ${P}_lj --voices all=ljspeech_f1 &
say --name ${P}_small --voices en=fleurs_en_m03 ru=fleurs_ru_m01 ar=clartts_m1 sr=fleurs_sr_m01 de=fleurs_de_m01 &
wait
cd $OUT && python3 - <<'PY'
import json, shutil
seen = {}
for line in open("$B/voca/open2/manifest/train.jsonl", encoding="utf-8"):
    r = json.loads(line); voice = r["voice_id"].rsplit("_", 1)[0]
    if voice in ("thorsten_m1", "ljspeech_f1"):
        seen[voice] = seen.get(voice, 0) + 1
        if seen[voice] == 50: shutil.copy(r["audio"], f"uzor_{voice}.wav")
PY
python $R/analysis/open_shimmer.py --data $V/open2 --texts $R/eval/texts.jsonl --pairs thorsten_m1:de thorsten_m1:en fleurs_en_m03:en fleurs_ru_m01:ru clartts_m1:ar ljspeech_f1:en sr_single_f1:sr --checkpoints ${RUN:-open2_q}=$M 2>&1 | grep -E '^SHIMMER|Error|Traceback' -A3
echo LISTEN3_DONE
