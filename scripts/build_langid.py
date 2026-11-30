"""Language model for ``tiny_voca.text.guess_language`` (the ``auto`` language of the inference script).

python scripts/build_langid.py SOURCE [SOURCE ...] [--test FILE.jsonl ...]

A source is an annotations ``train.jsonl`` (rows with ``speaker`` and ``text``) or a folder of Tatoeba
exports (``srp.tsv eng.tsv fra.tsv deu.tsv spa.tsv rus.tsv``, lines ``id<TAB>code<TAB>sentence``).
Learns letter n-grams and whole words per language, for Latin letters (sr en fr de es) and for
Cyrillic (sr ru; Serbian sentences are learned in both scripts), and writes ``src/tiny_voca/langid.json``.
Prints how often held-out sentences are recognised, whole and as live synthesis sees them: from the
first words, waiting for up to two more while the guess is unsure. ``--test`` files hold
``{"lang": ..., "text": ...}`` rows written by someone else.
"""
import argparse
import collections
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import types

SOURCE = Path(__file__).resolve().parents[1] / "src" / "tiny_voca"
package = types.ModuleType("tiny_voca")          # text.py alone: the package itself needs torch
package.__path__ = [str(SOURCE)]
sys.modules.setdefault("tiny_voca", package)
spec = importlib.util.spec_from_file_location("tiny_voca.text", SOURCE / "text.py")
T = importlib.util.module_from_spec(spec)
sys.modules["tiny_voca.text"] = T
spec.loader.exec_module(T)

LATIN, CYRILLIC = ("sr", "en", "fr", "de", "es"), ("sr", "ru")
TATOEBA = {"srp": "sr", "eng": "en", "fra": "fr", "deu": "de", "spa": "es", "rus": "ru"}
TO_CYRILLIC = {latin: cyrillic for cyrillic, latin in T._SR_CYRILLIC.items()}
PLAIN = str.maketrans("čćšžđČĆŠŽĐ", "ccszdCCSZD")
parser = argparse.ArgumentParser()
parser.add_argument("sources", nargs="+")
parser.add_argument("--test", nargs="*", default=[])
parser.add_argument("--per-language", type=int, default=60000, help="Sentences taken from one Tatoeba file")
parser.add_argument("--held", type=int, default=1500)
parser.add_argument("--n", type=int, default=4)
parser.add_argument("--word-weight", type=float, default=0.5)
parser.add_argument("--min-count", type=int, default=2)
parser.add_argument("--words", type=int, default=3, help="Words in the first chunk of live synthesis")
parser.add_argument("--wait", type=int, default=3)
args = parser.parse_args()


def cyrillic(text):
    return any(T.is_cyrillic(c) for c in text.lower())


def to_latin(text):
    out = []
    for char in text:
        lower = char.lower()
        latin = T._SR_CYRILLIC.get(lower, lower)
        out.append(latin.capitalize() if char != lower else latin)
    return "".join(out)


def to_cyrillic(text):
    import re
    return re.sub("lj|nj|dž|.", lambda m: TO_CYRILLIC.get(m[0], m[0]), text.lower())


random.seed(0)
texts = collections.defaultdict(set)
for source in map(Path, args.sources):
    if source.is_dir():
        for code, language in TATOEBA.items():
            lines = [line.rstrip("\n").split("\t")[-1] for line in open(source / f"{code}.tsv", encoding="utf-8")]
            lines = sorted({line for line in lines if 2 <= len(line) <= 200})
            texts[language].update(random.sample(lines, min(args.per_language, len(lines))))
    else:
        for line in open(source, encoding="utf-8"):
            row = json.loads(line)
            language = row["speaker"].split("_")[1]
            if language in TATOEBA.values():
                texts[language].add(row["text"])
held, train = {}, {}
for language, pool in sorted(texts.items()):
    pool = sorted(pool)
    random.shuffle(pool)
    held[language], train[language] = pool[:args.held], pool[args.held:]


def table(counts):
    counts = {key: n for key, n in counts.items() if n >= args.min_count}
    total = sum(counts.values()) + len(counts) + 1
    return {key: round(math.log((n + 1) / total), 2) for key, n in counts.items()}, round(math.log(0.3 / total), 2)


def learn(languages, sentences):
    model = {"grams": {}, "gram_floor": {}, "words": {}, "word_floor": {}}
    for language in languages:
        grams, words = collections.Counter(), collections.Counter()
        count = 0
        for sentence in sentences(language):
            found = T.language_words(sentence, names=True)
            grams.update(T.letter_grams(found, args.n))
            words.update(found)
            count += 1
        model["grams"][language], model["gram_floor"][language] = table(grams)
        model["words"][language], model["word_floor"][language] = table(words)
        print(f"{language}: {count} sentences, {len(model['grams'][language])} letter groups, {len(model['words'][language])} words")
    return model


def latin_sentences(language):
    for sentence in train[language]:
        if language == "sr":
            sentence = to_latin(sentence)
            if sentence != sentence.translate(PLAIN):
                yield sentence.translate(PLAIN)          # Serbian typed without its diacritics
        if not cyrillic(sentence):
            yield sentence


def cyrillic_sentences(language):
    for sentence in train[language]:
        if language == "sr":
            yield sentence if cyrillic(sentence) else to_cyrillic(sentence)
        elif cyrillic(sentence):
            yield sentence


print("Latin letters")
latin = learn(LATIN, latin_sentences)
print("Cyrillic")
T.LANGUAGE_MODEL.write_text(json.dumps({"n": args.n, "word_weight": args.word_weight, "latin": latin,
                                        "cyrillic": learn(CYRILLIC, cyrillic_sentences)}, ensure_ascii=False, sort_keys=True), encoding="utf-8")
T._language_model = None
print(f"wrote {T.LANGUAGE_MODEL} ({T.LANGUAGE_MODEL.stat().st_size // 1024} KB)")


def live(text, previous=None):
    """What ``TextStream`` decides when the text arrives word by word: ``(language, words waited)``."""
    words = text.split()
    if any(T.is_chinese(c) for c in text) or len(words) <= args.words:
        return T.detect_language(text, previous), 0
    for count in range(args.words, args.words + args.wait + 1):
        if count >= len(words):
            return T.detect_language(text, previous), count - args.words
        language, lead = T.guess_language(" ".join(words[:count]), previous)
        if lead >= T.LANGUAGE_MARGIN or count == args.words + args.wait:
            return language, count - args.words


def report(name, rows, show=False):
    others = random.Random(1)
    whole = sum(T.detect_language(row["text"]) != row["lang"] for row in rows)
    cells = [f"whole sentence {whole}/{len(rows)} ({100 * whole / len(rows):.2f}%)"]
    for context in ("none", "same", "other"):
        wrong, waited, misses = 0, 0, []
        for row in rows:
            previous = {"none": None, "same": row["lang"]}.get(context) if context != "other" else others.choice(
                [language for language in T.LANGUAGES if language != row["lang"]])
            language, extra = live(row["text"], previous)
            waited += extra > 0
            if language != row["lang"]:
                wrong += 1
                misses.append(f"{row['lang']}->{language} {' '.join(row['text'].split()[:args.words])[:40]}")
        cells.append(f"live, sentence before: {context} {wrong}/{len(rows)} ({100 * wrong / len(rows):.2f}%), waits {100 * waited / len(rows):.1f}%")
        if show and context == "none":
            print("   ", misses)
    print(f"{name}: " + "; ".join(cells))


report("held-out", [{"lang": language, "text": text} for language in held for text in held[language]])
for path in args.test:
    report(Path(path).name, [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()], show=True)
