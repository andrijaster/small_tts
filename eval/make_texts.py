"""Test sentences of the comparison: everyday sentences from Tatoeba (CC BY 2.0 FR), the same for every system.

python make_texts.py OUT.jsonl [--per-language 100] [--seed 7]
Downloads the per-language sentence exports, keeps plain sentences (no digits, no quotes, no abbreviations with
dots, 5-14 words or 8-28 Chinese characters, ending in . ? !), and samples the same number per language.
Rows: {"id": "sr_000", "lang": "sr", "text": ..., "tatoeba_id": ...}.
"""
import argparse
import bz2
import json
import random
import re
import unicodedata
import urllib.request
from pathlib import Path

CODES = {"sr": "srp", "en": "eng", "fr": "fra", "zh": "cmn", "de": "deu", "es": "spa", "ru": "rus", "ar": "ara"}
URL = "https://downloads.tatoeba.org/exports/per_language/{code}/{code}_sentences.tsv.bz2"
LETTERS = {"sr": r"a-zA-ZčćšžđČĆŠŽĐ", "en": r"a-zA-Z'", "fr": r"a-zA-ZàâäçéèêëîïôöùûüÿœæÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸŒÆ'’\-",
           "de": r"a-zA-ZäöüßÄÖÜ\-", "es": r"a-zA-ZáéíóúüñÁÉÍÓÚÜÑ¿¡", "ru": r"а-яА-ЯёЁ\-", "ar": r"ء-ي", "zh": r"一-鿿"}
END = {"ar": ".؟!?", "zh": "。？！"}
parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--per-language", type=int, default=100)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--cache", type=Path, default=Path("tatoeba"))
args = parser.parse_args()
args.cache.mkdir(parents=True, exist_ok=True)


def plain(text, language):
    if text[-1] not in END.get(language, ".?!"):
        return False
    body = text[:-1]
    if language == "zh":
        core = body.replace("，", "")
        if not re.fullmatch(f"[{LETTERS['zh']}]+", core) or not 8 <= len(core) <= 28:
            return False
        try:
            core.encode("gb2312")                      # simplified characters only
        except UnicodeEncodeError:
            return False
        return True
    marks = "،" if language == "ar" else ","
    if not re.fullmatch(f"[{LETTERS[language]} {marks}]+", body):
        return False
    words = body.replace(marks, " ").split()
    if not 5 <= len(words) <= 14 or any(len(word) > 18 for word in words):
        return False
    if language not in ("ar",) and (not text[0].lstrip("¿¡").isupper() if text[0] in "¿¡" else not text[0].isupper()):
        return False
    return not any(word.isupper() and len(word) > 1 for word in words)          # no acronyms


rows = []
for language, code in CODES.items():
    file = args.cache / f"{code}.tsv.bz2"
    if not file.exists():
        urllib.request.urlretrieve(URL.format(code=code), file)
    seen, kept = set(), []
    for line in bz2.open(file, "rt", encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) != 3:
            continue
        text = unicodedata.normalize("NFC", parts[2].strip())
        if text and text.lower() not in seen and plain(text, language):
            seen.add(text.lower())
            kept.append((parts[0], text))
    random.Random(args.seed).shuffle(kept)
    print(language, "plain sentences", len(kept), "example:", kept[0][1] if kept else None, flush=True)
    for number, (identifier, text) in enumerate(kept[:args.per_language]):
        rows.append({"id": f"{language}_{number:03d}", "lang": language, "text": text, "tatoeba_id": int(identifier)})
args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
print("TEXTS", len(rows))
