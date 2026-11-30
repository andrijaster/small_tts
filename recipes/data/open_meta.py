"""Freely licensed corpora -> the ``meta.jsonl`` rows the training code reads (``tiny_voca.manifest``, ``clone_manifest.py``).

python open_meta.py CORPUS ROOT --output META.jsonl [--splits ...] [--shortest 1.5] [--longest 12] [--per-voice N]
One row per clip: {"path", "lang", "voice", "text", "dur", "rate", "corpus"}. ``voice`` is ``<corpus>_<speaker>``
(with ``--single-voice`` just ``<corpus>``: one condition per corpus and language, for alignment checks).
Clips outside ``--shortest``..``--longest`` seconds are left out; ``--per-voice`` keeps at most N clips of a voice,
chosen by a hash of the path (the same clips on every run).

Corpora:
  libritts_r   ROOT/LibriTTS_R/<split>/<speaker>/<chapter>/<id>.wav with <id>.normalized.txt (OpenSLR 141, CC BY 4.0)
  fleurs_r     ROOT/data/<locale>/<split>.tsv and ROOT/data/<locale>/audio/<split>/<split>/<file> (google/fleurs-r,
               CC BY 4.0, 24 kHz). No reader labels, only the gender: the "speaker" is ``f`` or ``m``.
  sr_single    ROOT/clean.tsv (speaker, file, text) and ROOT/clips/<file> (daremc86/serbian_common_voice, CC BY 4.0,
               one female reader, 22.05 kHz)
  clartts      ROOT/data/<split>-*.parquet (MBZUAI/ClArTTS, CC BY 4.0, one male reader, 40.1 kHz, vocalised Classical
               Arabic). The samples sit in the tables; they are written once to ROOT/wav/<split>/<file>.
  ljspeech     ROOT/LJSpeech-1.1/metadata.csv and wavs/ (public domain, one female reader, 22.05 kHz)
  thorsten     ROOT/thorsten-de_v03/metadata.csv and wavs/ (Thorsten-Voice 2021.02 neutral, CC0, one male reader, 22.05 kHz)
  siwis        ROOT/SiwisFrenchSpeechSynthesisDatabase/{wavs,text}/<part>/ (CC BY 4.0, one female reader, 44.1 kHz)
"""
import argparse
import collections
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf


def libritts_r(root, splits):
    for split in splits or ("train-clean-100", "train-clean-360"):
        for wave in sorted((root / "LibriTTS_R" / split).glob("*/*/*.wav")):
            text = wave.with_suffix(".normalized.txt")
            if text.exists():
                yield wave, "en", wave.parts[-3], text.read_text(encoding="utf-8").strip()


FLEURS = {"sr_rs": "sr", "en_us": "en", "fr_fr": "fr", "cmn_hans_cn": "zh", "de_de": "de", "es_419": "es", "ru_ru": "ru", "ar_eg": "ar"}


def fleurs_r(root, splits):
    for locale, language in FLEURS.items():
        for split in splits or ("train",):
            table = root / "data" / locale / (split + ".tsv")
            for line in table.read_text(encoding="utf-8").splitlines() if table.exists() else ():
                cells = line.split("\t")          # sentence number, file, text, normalised text, letters, samples, gender
                if len(cells) == 7:
                    yield root / "data" / locale / "audio" / split / split / cells[1], language, cells[6][:1].lower(), cells[2].strip()


def sr_single(root, splits):
    for line in (root / "clean.tsv").read_text(encoding="utf-8").splitlines():
        cells = line.split("\t")
        if len(cells) == 3:
            yield root / "clips" / cells[1], "sr", "f1", cells[2].strip()


def clartts(root, splits):
    import numpy as np
    import pyarrow.parquet as pq
    for split in splits or ("train",):
        folder = root / "wav" / split
        folder.mkdir(parents=True, exist_ok=True)
        for table in sorted((root / "data").glob(split + "-*.parquet")):
            for batch in pq.ParquetFile(table).iter_batches(batch_size=8):
                for row in batch.to_pylist():
                    wave = folder / row["file"]
                    if not wave.exists():
                        partial = wave.with_suffix(".part.wav")
                        sf.write(str(partial), np.asarray(row["audio"], dtype=np.float32), row["sampling_rate"], subtype="PCM_16")
                        partial.replace(wave)
                    yield wave, "ar", "m1", row["text"].strip()


def ljspeech(root, splits):
    for line in (root / "LJSpeech-1.1" / "metadata.csv").read_text(encoding="utf-8").splitlines():
        cells = line.split("|")                 # file, text as printed, text with numbers written out
        if len(cells) == 3:
            yield root / "LJSpeech-1.1" / "wavs" / (cells[0] + ".wav"), "en", "f1", cells[2].strip()


def thorsten(root, splits):
    for line in (root / "thorsten-de_v03" / "metadata.csv").read_text(encoding="utf-8").splitlines():
        cells = line.split("|")
        if len(cells) == 2:
            yield root / "thorsten-de_v03" / "wavs" / (cells[0] + ".wav"), "de", "m1", cells[1].strip()


def siwis(root, splits):
    base = root / "SiwisFrenchSpeechSynthesisDatabase"
    for part in splits or ("part1", "part2"):     # neutral reading; part3 is spoken with emphasis, part4 and part5 are chapters
        for wave in sorted((base / "wavs" / part).glob("*.wav")):
            text = base / "text" / part / (wave.stem + ".txt")
            if text.exists():
                yield wave, "fr", "f1", text.read_text(encoding="utf-8").strip()


CORPORA = {"libritts_r": libritts_r, "fleurs_r": fleurs_r, "sr_single": sr_single, "clartts": clartts, "ljspeech": ljspeech, "thorsten": thorsten,
           "siwis": siwis}
parser = argparse.ArgumentParser()
parser.add_argument("corpus", choices=sorted(CORPORA))
parser.add_argument("root", type=Path)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--splits", nargs="*")
parser.add_argument("--shortest", type=float, default=1.5)
parser.add_argument("--longest", type=float, default=12.0)
parser.add_argument("--per-voice", type=int)
parser.add_argument("--single-voice", action="store_true")
parser.add_argument("--threads", type=int, default=16)
args = parser.parse_args()


def measured(found):
    wave, language, speaker, text = found
    try:
        info = sf.info(str(wave))
    except RuntimeError:
        return None
    return {"path": str(wave), "lang": language, "voice": f"{args.corpus}_{speaker}", "text": text,
            "dur": round(info.frames / info.samplerate, 3), "rate": info.samplerate, "corpus": args.corpus}


with ThreadPoolExecutor(args.threads) as pool:
    rows = [row for row in pool.map(measured, CORPORA[args.corpus](args.root, args.splits)) if row is not None]
kept = [row for row in rows if row["text"] and args.shortest <= row["dur"] <= args.longest]
if args.per_voice:
    by = collections.defaultdict(list)
    for row in kept:
        by[row["voice"]].append(row)
    kept = [row for voice in sorted(by) for row in sorted(by[voice], key=lambda r: hashlib.sha1(r["path"].encode()).hexdigest())[:args.per_voice]]
with open(args.output, "w", encoding="utf-8") as out:
    for row in kept:
        if args.single_voice:
            row["voice"] = args.corpus
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
hours = collections.Counter()
for row in kept:
    hours[row["lang"]] += row["dur"] / 3600
print("OPEN_META", args.corpus, json.dumps({"clips_found": len(rows), "clips_kept": len(kept), "voices": len({row["voice"] for row in kept}),
                                             "hours": {language: round(value, 1) for language, value in hours.items()}}))
