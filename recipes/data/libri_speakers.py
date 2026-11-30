"""All recordings of a few LibriTTS-R speakers (real people reading English), for fine-tuning one voice.

python libri_speakers.py dev.clean --speakers 12
Writes $B/data/libri_speakers/<speaker>/<id>.wav (24 kHz) and meta.jsonl (speaker, path, text, dur). The speakers
with the most audio are taken, half of each gender when the metadata tells it apart.
"""
import argparse, collections, io, json, os
from pathlib import Path
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

REPO = "mythicinfinity/libritts_r"
B = Path(os.environ["VOCA_WORK"]); OUT = B / "data/libri_speakers"; TMP = B / "cache/libri_tmp2"
ap = argparse.ArgumentParser(); ap.add_argument("split"); ap.add_argument("--speakers", type=int, default=12); args = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
files = sorted(s.rfilename for s in HfApi().dataset_info(REPO).siblings if s.rfilename.endswith(".parquet") and f"data/{args.split}/" in s.rfilename)
rows = collections.defaultdict(list)
for name in files:
    local = hf_hub_download(REPO, name, repo_type="dataset", local_dir=str(TMP))
    for batch in pq.ParquetFile(local).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            text = (row.get("text_normalized") or "").strip()
            wave, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if wave.ndim > 1: wave = wave.mean(1)
            dur = len(wave) / rate
            if 1.5 <= dur <= 12.0 and 8 <= len(text) <= 220:
                rows[str(row["speaker_id"])].append((row["id"], text, wave, rate, dur))
    os.remove(local)
    print(name, "speakers", len(rows), flush=True)
chosen = sorted(rows, key=lambda s: -sum(r[4] for r in rows[s]))[:args.speakers]
with open(OUT / "meta.jsonl", "w", encoding="utf-8") as meta:
    for speaker in chosen:
        (OUT / speaker).mkdir(exist_ok=True)
        for ident, text, wave, rate, dur in rows[speaker]:
            path = OUT / speaker / f"{ident}.wav"
            sf.write(str(path), wave, rate, subtype="PCM_16")
            meta.write(json.dumps({"speaker": speaker, "path": str(path), "text": text, "dur": round(dur, 2), "lang": "en"}, ensure_ascii=False) + "\n")
        print("speaker", speaker, len(rows[speaker]), "clips", round(sum(r[4] for r in rows[speaker]) / 60, 1), "min", flush=True)
print("SPEAKERS_DONE", len(chosen))
