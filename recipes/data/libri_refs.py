"""Reference voices from LibriTTS-R (CC BY 4.0): two clips of 7-13 s per speaker with their transcripts.

python libri_refs.py train.clean.100 train.clean.360 [train.other.500 dev.clean test.clean]
Parquet files are fetched one at a time and removed again; writes $B/data/libri_refs/<split>/<speaker>_{a,b}.wav
(24 kHz mono) and refs.jsonl. Restart-safe.
"""
import io, json, os, sys
from pathlib import Path
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

REPO = "mythicinfinity/libritts_r"
B = Path(os.environ["VOCA_WORK"]); OUT = B / "data/libri_refs"; TMP = B / "cache/libri_tmp"
OUT.mkdir(parents=True, exist_ok=True)
meta_path = OUT / "refs.jsonl"
have, done_files = {}, set()
if meta_path.exists():
    for line in open(meta_path):
        d = json.loads(line); have[(d["split"], d["speaker"])] = have.get((d["split"], d["speaker"]), 0) + 1
state = OUT / "files_done.txt"
if state.exists(): done_files = set(state.read_text().split())
files = sorted(s.rfilename for s in HfApi().dataset_info(REPO).siblings if s.rfilename.endswith(".parquet"))
meta = open(meta_path, "a")
for split in sys.argv[1:]:
    (OUT / split).mkdir(exist_ok=True)
    for name in [f for f in files if f.startswith(f"data/{split}/") or f"/{split}-" in f]:
        if name in done_files: continue
        local = hf_hub_download(REPO, name, repo_type="dataset", local_dir=str(TMP))
        table = pq.ParquetFile(local); kept = 0
        for batch in table.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                speaker = str(row["speaker_id"]); count = have.get((split, speaker), 0)
                if count >= 2: continue
                text = (row.get("text_normalized") or "").strip()
                if not 60 <= len(text) <= 220: continue
                wave, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                if wave.ndim > 1: wave = wave.mean(1)
                if not 7.0 <= len(wave) / rate <= 13.0 or abs(wave).max() < 0.05: continue
                path = OUT / split / f"{speaker}_{'ab'[count]}.wav"
                sf.write(str(path), wave, rate, subtype="PCM_16")
                meta.write(json.dumps({"split": split, "speaker": speaker, "clip": "ab"[count], "path": str(path), "text": text,
                                       "dur": round(len(wave) / rate, 2), "rate": rate, "id": row.get("id")}, ensure_ascii=False) + "\n")
                have[(split, speaker)] = count + 1; kept += 1
        meta.flush(); os.remove(local)
        with open(state, "a") as f: f.write(name + "\n")
        print(name, "kept", kept, "speakers so far", len({k for k, v in have.items() if v >= 1}), flush=True)
print("REFS_DONE", len(have), flush=True)
