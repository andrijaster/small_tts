"""Bilingual (Serbian + English) front end: text -> phoneme tokens with a stress feature.

This fork speaks two languages with two voices. The language is chosen per
utterance (``phonemize(text, lang)``). The model is conditioned on one entry
per (voice, language) pair through the embedding that upstream tiny-voca used
for the voice: ``Config.speakers`` is ``("anna_sr", "anna_en", "karl_sr",
"karl_en")`` and ``language_of`` gives the language of an entry.

* English is upstream's front end, unchanged (``own`` = dizione by default).
* Serbian is the rule-based ``serbian_words`` below: the Latin orthography is
  nearly phonemic. Sounds with a close English counterpart reuse its symbol
  (``p b t d k ɡ f v s z ʃ ʒ m n l j tʃ dʒ i``); the rest are new symbols
  appended to the inventory (``r x ts tɕ dʑ ʎ ɲ a e o u r̩``). Lexical accent is
  not written in Serbian and is NOT predicted: every Serbian token has stress 0.

The rest of this note is upstream's description of the English path.

English front end: text -> phoneme tokens with a stress feature.

The same code runs during annotation, training-set preparation and inference,
so tokens can never drift between them. Two programs can produce the phonemes:

* ``espeak`` (front-end version 3, the default): eSpeak NG, as described below.
  The current checkpoints and annotations were made with it.
* ``own`` (front-end version 4): the separate ``dizione`` package, a dictionary
  built from CMUdict, a small model for unknown words and rules. No eSpeak, so
  the whole system can be shipped under a permissive licence. Same 76 symbols.

Choose with ``set_frontend("own")`` or ``TINY_VOCA_FRONTEND=own``. Everything
below about tokens holds for both; the rest of this note is the eSpeak path.

* eSpeak NG (``en-us``) is the only pronunciation source. It is an external
  rule-based program: no neural G2P and no downloaded weights.
* A token is one eSpeak phoneme exactly as eSpeak segments it (``--sep``), for
  example ``t``, ``aɪ``, ``ɑːɹ`` or ``n̩``. This is also the label inventory of
  the phoneme recogniser used for offline forced alignment, so one aligned
  label corresponds to exactly one token.
* Lexical stress is a parallel feature (0 none, 1 primary, 2 secondary), not a
  token, so it never has to be given audio frames.
* Punctuation, word boundaries and the utterance edges are explicit tokens that
  may last zero frames. They carry pauses when the recording has them.

Versions 1 and 2 encoded IPA as UTF-8 bytes and piped text to eSpeak without a
final newline; eSpeak NG 1.51 then drops the last character of the input, so
the final phonemes of every clause were wrong. Version 3 terminates the input
and has a regression test for it.
"""

from dataclasses import dataclass
import gzip
import hashlib
from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import sys
import unicodedata

FRONTEND_VERSION = 3
SERBIAN_G2P_VERSION = 1
LANGUAGES = ("sr", "en", "fr", "zh", "de", "es", "ru", "ar")      # append-only: the index is the language embedding
FRENCH_G2P_VERSION = 1
CHINESE_G2P_VERSION = 2
# The stress feature: 0 none, 1 primary, 2 secondary (English); 3-7 the Mandarin
# tones 1-4 and the neutral tone, on every token of a syllable's final.
STRESS_LEVELS = 8
TONE_BASE = 2
# Folders with the optional packages of the French (gruut) and Chinese (pypinyin)
# front ends, separated by ":". Appended to the END of the module path so that
# they never replace a package of the environment itself.
DEPENDENCIES_VARIABLE = "TINY_VOCA_DEPS"


def language_of(speaker):
    """Language of a model condition. A condition ("speaker" in the code that
    comes from upstream) is named ``<voice>_<language>``, e.g. ``anna_sr``;
    a bare language code is accepted too."""
    return speaker.rsplit("_", 1)[-1]


def voice_of(speaker):
    """Voice name of a model condition (``anna_sr`` -> ``anna``)."""
    return speaker.rsplit("_", 1)[0]
ESPEAK_VOICE = "en-us"
SEPARATOR = "_"
FRONTENDS = ("espeak", "own")
FRONTEND_VARIABLE = "TINY_VOCA_FRONTEND"
_frontend = os.environ.get(FRONTEND_VARIABLE, "own")
if _frontend not in FRONTENDS:
    raise ValueError(f"{FRONTEND_VARIABLE} must be one of {FRONTENDS}, not {_frontend!r}")

PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
SPECIALS = (PAD, BOS, EOS, SP, UNK)
PUNCTUATION = (",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…")
CONSONANTS = ("p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h",
              "m", "n", "ŋ", "l", "ɹ", "j", "w", "tʃ", "dʒ", "ɾ", "ʔ")
VOWELS = ("ə", "ɐ", "ɚ", "ᵻ", "ɪ", "i", "iː", "ɛ", "æ", "ʌ", "ɑː", "ɔ", "ɔː", "ʊ", "uː", "ɜː",
          "eɪ", "aɪ", "ɔɪ", "oʊ", "aʊ", "iə", "oː",
          "ɑːɹ", "ɔːɹ", "oːɹ", "ɪɹ", "ɛɹ", "ʊɹ", "aɪɚ", "aɪə", "əl", "n̩")
# The 76 symbols of upstream tiny-voca (and of dizione), in upstream's order.
ENGLISH_SYMBOLS = SPECIALS + PUNCTUATION + CONSONANTS + VOWELS
ENGLISH_PHONE_SET = frozenset(CONSONANTS + VOWELS)
# Serbian sounds without a close English symbol. ``r`` is the trill, ``x`` the
# velar fricative (h), ``ts`` c, ``tɕ`` ć, ``dʑ`` đ, ``ʎ`` lj, ``ɲ`` nj; the pure
# vowels a e o u (Serbian i shares the English ``i``) and syllabic r (``r̩``).
SERBIAN_CONSONANTS = ("r", "x", "ts", "tɕ", "dʑ", "ʎ", "ɲ")
SERBIAN_VOWELS = ("a", "e", "o", "u", "r̩")
# French: the uvular r, the glide of "huit", the front rounded vowels and the
# nasal vowels. Everything else reuses English or Serbian symbols.
FRENCH_CONSONANTS = ("ʁ", "ɥ")
FRENCH_VOWELS = ("y", "ø", "œ", "ɑ̃", "ɔ̃", "ɛ̃", "œ̃")
# Mandarin: aspirated stops and affricates, the retroflex and alveolo-palatal
# series; ``ɤ`` (pinyin e), ``ɨ`` (the vowel of zi/zhi) and the finals that the
# alignment recogniser hears as one sound (``uŋ`` is pinyin ong).
CHINESE_CONSONANTS = ("pʰ", "tʰ", "kʰ", "tsʰ", "tɕʰ", "ɕ", "ʈʂ", "ʈʂʰ", "ʂ", "ɻ")
CHINESE_VOWELS = ("ɤ", "ɨ", "ai", "ei", "au", "ou", "ia", "ie", "ua", "uo", "ye", "iou", "uei", "uai", "uə", "uŋ")
# German: the ich-sound, short ü and the long vowels English and French do not have.
GERMAN_CONSONANTS = ("ç",)
GERMAN_VOWELS = ("ʏ", "aː", "eː", "yː", "øː")
# Russian: the soft (palatalised) consonants as sounds of their own (soft n and l
# are the Serbian ɲ and ʎ) and the hard zh.
RUSSIAN_CONSONANTS = ("pʲ", "bʲ", "tʲ", "dʲ", "kʲ", "ɡʲ", "fʲ", "vʲ", "sʲ", "zʲ", "mʲ", "rʲ", "xʲ", "ʐ")
# Arabic: the emphatic consonants, q, the pharyngeals and the voiced velar fricative.
ARABIC_CONSONANTS = ("sˤ", "dˤ", "tˤ", "ðˤ", "q", "ħ", "ʕ", "ɣ")
CONSONANTS = CONSONANTS + SERBIAN_CONSONANTS + FRENCH_CONSONANTS + CHINESE_CONSONANTS + GERMAN_CONSONANTS + RUSSIAN_CONSONANTS + ARABIC_CONSONANTS
VOWELS = VOWELS + SERBIAN_VOWELS + FRENCH_VOWELS + CHINESE_VOWELS + GERMAN_VOWELS
PHONES = CONSONANTS + VOWELS
# Append-only: changing the order or removing a symbol invalidates checkpoints.
SYMBOLS = (ENGLISH_SYMBOLS + SERBIAN_CONSONANTS + SERBIAN_VOWELS + FRENCH_CONSONANTS + FRENCH_VOWELS
           + CHINESE_CONSONANTS + CHINESE_VOWELS + GERMAN_CONSONANTS + GERMAN_VOWELS + RUSSIAN_CONSONANTS + ARABIC_CONSONANTS)
SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}
PHONE_SET = frozenset(PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
VOICELESS = frozenset(("p", "t", "k", "f", "θ", "s", "ʃ", "h", "tʃ", "ʔ", "x", "ts", "tɕ",
                       "pʰ", "tʰ", "kʰ", "tsʰ", "tɕʰ", "ɕ", "ʈʂ", "ʈʂʰ", "ʂ", "ç", "pʲ", "tʲ", "kʲ", "fʲ", "sʲ", "xʲ",
                       "sˤ", "tˤ", "q", "ħ"))
VOWEL_SET = frozenset(VOWELS)
STRESS_MARKS = {"ˈ": 1, "ˌ": 2}

# eSpeak phonemes outside the inventory (foreign words, rare allophones) map to
# the closest inventory phone(s). Anything else becomes <unk> and is reported.
FALLBACK = {
    "r": ("ɹ",), "ɻ": ("ɹ",), "ʁ": ("ɹ",), "x": ("k",), "ç": ("h",), "ɬ": ("l",), "ɫ": ("l",), "ɲ": ("n", "j"),
    "ts": ("t", "s"), "dz": ("d", "z"), "β": ("v",), "ɣ": ("ɡ",), "ʎ": ("l", "j"),
    "a": ("æ",), "aː": ("ɑː",), "ɑ": ("ɑː",), "ɒ": ("ɑː",), "ɑ̃": ("ɑː",), "ɔ̃": ("ɔː",), "ɛ̃": ("æ",),
    "e": ("eɪ",), "eː": ("eɪ",), "o": ("oʊ",), "u": ("uː",), "y": ("uː",), "yː": ("uː",),
    "ø": ("ɜː",), "øː": ("ɜː",), "œ": ("ɜː",), "ɜ": ("ɜː",), "ɛː": ("ɛ",), "ɪː": ("ɪ",),
    "əʊ": ("oʊ",), "eə": ("ɛɹ",), "ɪə": ("iə",), "ʊə": ("ʊɹ",), "aʊɚ": ("aʊ", "ɚ"), "l̩": ("əl",), "m̩": ("ə", "m"),
}

_QUOTES = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "`": "'", "´": "'",
                         "“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"',
                         "–": "—", "―": "—", "[": "(", "{": "(", "]": ")", "}": ")"})
_PUNCTUATION_CHARS = frozenset(PUNCTUATION)
ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "etc"}
_LANGUAGE_TAG = re.compile(r"\((?:_?[a-z0-9]_?){2,3}(?:-(?:_?[a-z0-9]_?)+)*\)")


class NothingToPronounce(ValueError):
    """The text has no word, number or letter to say: only marks, emoji and the like."""


@dataclass(frozen=True)
class Phonemized:
    symbols: tuple
    ids: tuple
    stress: tuple
    unknown: tuple  # eSpeak phonemes that had no inventory mapping

    def __len__(self):
        return len(self.ids)


def frontend():
    """Name of the program that produces the phonemes: ``"espeak"`` or ``"own"``."""
    return _frontend


def set_frontend(name):
    """Select the phonemizer for this process. Tokens of the two front ends
    must not be mixed: annotations and checkpoints record which one made them."""
    global _frontend
    if name not in FRONTENDS:
        raise ValueError(f"front end must be one of {FRONTENDS}, not {name!r}")
    _frontend = name


def _dizione():
    try:
        import dizione
    except ImportError as error:
        raise RuntimeError('the "own" front end needs the dizione package: pip install dizione') from error
    if tuple(dizione.symbols.SYMBOLS) != ENGLISH_SYMBOLS:
        raise RuntimeError("dizione's symbol inventory differs from this model's English symbols")
    return dizione


def frontend_identity():
    from . import more
    serbian = {"languages": list(LANGUAGES), "serbian_g2p_version": SERBIAN_G2P_VERSION,
               "french_g2p_version": FRENCH_G2P_VERSION, "chinese_g2p_version": CHINESE_G2P_VERSION,
               "german_g2p_version": more.GERMAN_G2P_VERSION, "spanish_g2p_version": more.SPANISH_G2P_VERSION,
               "russian_g2p_version": more.RUSSIAN_G2P_VERSION, "arabic_g2p_version": more.ARABIC_G2P_VERSION}
    if _frontend == "own":
        phonemizer = _dizione()
        return {"frontend_version": phonemizer.VERSION, "phonemizer": "dizione", "symbols": list(SYMBOLS), **serbian}
    return {"frontend_version": FRONTEND_VERSION, "voice": ESPEAK_VOICE, "separator": SEPARATOR, **serbian,
            "symbols": list(SYMBOLS), "fallback": {key: list(value) for key, value in sorted(FALLBACK.items())}}


def frontend_runtime():
    """What an annotation run records about the exact program behind its
    tokens: the eSpeak version, or the fingerprint of the phonemizer build."""
    if _frontend == "own":
        return {"phonemizer": _dizione().identity()["fingerprint"]}
    return {"espeak_version": espeak_version()}


def frontend_fingerprint():
    return hashlib.sha256(json.dumps(frontend_identity(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES)
    text = re.sub(r"\.{3,}", "…", text)
    text = re.sub(r"-{2,}|\s-\s", "—", text)
    return re.sub(r"\s+", " ", text).strip()


def chunks(text):
    """Yield ``(is_punctuation, piece)``. Decimals, clock times, digit groups,
    contractions, title abbreviations and initialisms stay inside the text piece
    for eSpeak; every other punctuation mark becomes its own token."""
    start = 0
    for i, char in enumerate(text):
        if char not in _PUNCTUATION_CHARS:
            continue
        previous = text[i-1] if i else ""
        following = text[i+1] if i+1 < len(text) else ""
        if char == "'" and previous.isalnum() and following.isalnum():
            continue
        if char in ".,:" and previous.isdigit() and following.isdigit():
            continue
        if char == ".":
            word = re.search(r"([A-Za-z]+)$", text[:i])
            if word and word[1].lower() in ABBREVIATIONS:
                continue
            if previous.isalpha() and following.isalpha():
                continue
        if text[start:i].strip():
            yield False, text[start:i].strip()
        yield True, char
        start = i+1
    if text[start:].strip():
        yield False, text[start:].strip()


def espeak_executable():
    executable = shutil.which("espeak-ng")
    if executable is None:
        raise RuntimeError("Install espeak-ng on the cloud machine before preprocessing/inference")
    return executable


def espeak_version():
    return subprocess.run([espeak_executable(), "--version"], capture_output=True, text=True, check=True, timeout=10).stdout.strip()


def espeak_words(piece):
    """Phonemize one text piece. Returns words as lists of ``(phone, stress)``.

    The input must end with a newline: eSpeak NG 1.51 silently drops the last
    character of unterminated standard input.
    """
    result = subprocess.run(
        [espeak_executable(), "-q", "--ipa", "--sep=" + SEPARATOR, "-v", ESPEAK_VOICE, "--stdin"],
        input=piece.rstrip("\n") + "\n", text=True, capture_output=True, check=True, timeout=30)
    return parse_espeak(result.stdout)


def parse_espeak(output):
    words = []
    for word in _LANGUAGE_TAG.sub("", output).split():
        units = []
        for unit in word.split(SEPARATOR):
            stress = 0
            for mark, level in STRESS_MARKS.items():
                if mark in unit:
                    stress = stress or level
                    unit = unit.replace(mark, "")
            unit = "".join(c for c in unit if unicodedata.category(c) != "Cf" and c not in "()")
            if unit:
                units.append((unit, stress))
        if units:
            words.append(units)
    return words


def canonical(phone):
    """Map an eSpeak phoneme to (English) inventory phones; ``None`` when unknown."""
    if phone in ENGLISH_PHONE_SET:
        return (phone,)
    if phone in FALLBACK:
        return FALLBACK[phone]
    stripped = "".join(c for c in unicodedata.normalize("NFD", phone) if not unicodedata.combining(c))
    for candidate in (stripped, stripped.replace("ː", ""), stripped + "ː"):
        if candidate != phone and candidate in ENGLISH_PHONE_SET:
            return (candidate,)
        if candidate != phone and candidate in FALLBACK:
            return FALLBACK[candidate]
    return None


def tokenize(pieces, native=False):
    """Build the token sequence from ``(is_punctuation, value)`` pieces where a
    text piece's value is the parsed eSpeak word list. Pure function (testable
    without eSpeak). ``native=True``: the phones are inventory symbols already
    (Serbian), so the English fallback table is not applied."""
    symbols, stress, unknown = [BOS], [0], []
    for punctuation, value in pieces:
        if punctuation:
            if symbols[-1] != value:  # collapse repeats such as "!!"
                symbols.append(value)
                stress.append(0)
            continue
        for word in value:
            if symbols[-1] in PHONE_SET or symbols[-1] == UNK:
                symbols.append(SP)
                stress.append(0)
            for phone, level in word:
                mapped = ((phone,) if phone in PHONE_SET else None) if native else canonical(phone)
                if mapped is None:
                    unknown.append(phone)
                    mapped = (UNK,)
                # A fallback may expand to several phones: stress goes to its first vowel.
                carrier = next((i for i, item in enumerate(mapped) if item in VOWEL_SET), 0)
                for index, item in enumerate(mapped):
                    symbols.append(item)
                    stress.append(level if index == carrier else 0)
    symbols.append(EOS)
    stress.append(0)
    if not any(s in PHONE_SET or s == UNK for s in symbols):
        raise NothingToPronounce("the text has nothing to pronounce")
    return Phonemized(tuple(symbols), tuple(SYMBOL_TO_ID[s] for s in symbols), tuple(stress), tuple(unknown))


# --- Serbian -----------------------------------------------------------------

_SR_LETTERS = {
    "a": ("a",), "b": ("b",), "c": ("ts",), "č": ("tʃ",), "ć": ("tɕ",), "d": ("d",), "đ": ("dʑ",), "e": ("e",),
    "f": ("f",), "g": ("ɡ",), "h": ("x",), "i": ("i",), "j": ("j",), "k": ("k",), "l": ("l",), "m": ("m",),
    "n": ("n",), "o": ("o",), "p": ("p",), "r": ("r",), "s": ("s",), "š": ("ʃ",), "t": ("t",), "u": ("u",),
    "v": ("v",), "z": ("z",), "ž": ("ʒ",),
    # Letters of foreign names, read the way they are usually adapted.
    "q": ("k",), "w": ("v",), "x": ("k", "s"), "y": ("i",),
}
_SR_DIGRAPHS = {"dž": ("dʒ",), "lj": ("ʎ",), "nj": ("ɲ",)}
_SR_VOWEL_LETTERS = frozenset("aeiou")
# Words where n+j, l+j or d+ž meet at a prefix or stem boundary and are two
# sounds. "|" marks the boundary; matched anywhere in the word.
_SR_SPLIT = tuple(item.split("|") for item in (
    "in|jekc", "in|junk", "kon|jug", "kon|junk", "van|jezič", "tan|jug", "nad|živ", "nad|žnj", "pod|žnj", "pod|žup"))
# Names of the letters, for initialisms without a vowel ("BBC", "TV").
_SR_LETTER_NAMES = {
    "b": "be", "c": "ce", "č": "če", "ć": "će", "d": "de", "đ": "đe", "f": "ef", "g": "ge", "h": "ha", "j": "je",
    "k": "ka", "l": "el", "m": "em", "n": "en", "p": "pe", "r": "er", "s": "es", "š": "eš", "t": "te", "v": "ve",
    "z": "ze", "ž": "že", "q": "ku", "w": "duplo ve", "x": "iks", "y": "ipsilon",
}
_SR_CYRILLIC = dict(zip("абвгдђежзијклљмнњопрстћуфхцчџш",
                        ("a", "b", "v", "g", "d", "đ", "e", "ž", "z", "i", "j", "k", "l", "lj", "m", "n", "nj", "o", "p", "r",
                         "s", "t", "ć", "u", "f", "h", "c", "č", "dž", "š")))
_SR_DIACRITICS = frozenset("čćšžđ")
_SR_COMMON = frozenset("""je da se na su za od sa koji koja koje što ne kao ali ili iz će bi sam smo ste nije biti ovo taj
    samo još već kako po pri li mi ti ona oni ga mu joj ih te pa ako kad kada gde sve svi ima vrlo dan dobar hvala molim
    kod bez pre posle nego jer tako ovaj ova bio bila bilo ja vi mene tebe nas vas moj tvoj jedan dva tri bih ću ćemo
    ovde tamo sada danas sutra juče zato zbog između kroz prema veoma mnogo malo treba može mogu nisam nisu jeste
    uvek nikad nešto ništa neko niko svoj svoje njen njegov naš vaš godine vreme ljudi dobro zdravo""".split())
_EN_COMMON = frozenset("""the of and in is it that was for with as are this be at by have from or an not but what all
    were we you your he she they his her there been has had will would can my our its if how which when who hello
    please thank thanks about into than them then these those their out up one two three just more some could should
    very after before where why because any each other also only new good time people day today tomorrow yes
    am did does don't isn't it's i'm""".split())
_EN_HINT = re.compile(r"[wqxy]|th|ee|oo|ou|ck|gh|ph|sh|ch|tion")


def serbian_latin(text):
    """Serbian Cyrillic letters as Latin ones; other characters are kept."""
    if not any(char.lower() in _SR_CYRILLIC for char in text):
        return text
    out = []
    for index, char in enumerate(text):
        latin = _SR_CYRILLIC.get(char.lower())
        if latin is None:
            out.append(char)
        elif char.isupper():
            following = text[index + 1:index + 2]
            out.append(latin.upper() if following.isupper() or not following.isalpha() and len(latin) == 1 else latin.capitalize())
        else:
            out.append(latin)
    return "".join(out)


def serbian_word(word):
    """Phones of one Serbian word (letters only, any case): a list of symbols."""
    lower = word.lower()
    letters = [c for c in lower if c in _SR_LETTERS]
    if not letters:
        return []
    # An upper-case token with no vowel letter is an initialism: say the letter names.
    if len(letters) > 1 and word.isupper() and not any(c in _SR_VOWEL_LETTERS for c in letters):
        phones = []
        for letter in letters:
            for part in _SR_LETTER_NAMES[letter].split():
                phones += serbian_word(part)
        return phones
    lower = "".join(letters)
    for left, right in _SR_SPLIT:
        lower = lower.replace(left + right, left + "|" + right)
    phones, index = [], 0
    while index < len(lower):
        pair = lower[index:index + 2]
        if pair in _SR_DIGRAPHS:
            phones += _SR_DIGRAPHS[pair]
            index += 2
            continue
        char = lower[index]
        index += 1
        if char == "|":
            continue
        if char == "r":
            # r between consonants or word edges is the syllable nucleus ("prst", "krv", "rt").
            before = lower[index - 2] if index >= 2 else ""
            after = lower[index] if index < len(lower) else ""
            if before not in _SR_VOWEL_LETTERS and after not in _SR_VOWEL_LETTERS and before != "|" and len(lower) > 1:
                phones.append("r̩")
                continue
        phones += _SR_LETTERS[char]
    return phones


# Serbian pitch accent, read from a dictionary when TINY_VOCA_SR_ACCENTS names one (form <tab> one digit per
# syllable: 0 unaccented short, 1 unaccented long, 2 short falling, 3 short rising, 4 long falling, 5 long
# rising). The level goes to the nucleus of the syllable; a model trained without accents must not get it.
# The file may be gzipped (.gz). The dictionary of the released models: SR_ACCENT_DICTIONARY.md.
SERBIAN_ACCENT_VARIABLE = "TINY_VOCA_SR_ACCENTS"
_SR_ACCENT_LEVEL = {0: 0, 1: 8, 2: 9, 3: 10, 4: 11, 5: 12}
_SR_NUCLEI = ("a", "e", "i", "o", "u", "r̩")
_sr_accents = None


def serbian_accents(word, phones):
    """Stress level of every phone of ``word``: zeros unless the accent dictionary knows the form."""
    global _sr_accents
    path = os.environ.get(SERBIAN_ACCENT_VARIABLE)
    if not path:
        return [0] * len(phones)
    if _sr_accents is None or _sr_accents[0] != path:
        table = {}
        with (gzip.open if str(path).endswith(".gz") else open)(path, "rt", encoding="utf-8") as lines:
            for line in lines:
                form, _, classes = line.rstrip("\n").partition("\t")
                table[form] = classes
        _sr_accents = (path, table)
    classes = _sr_accents[1].get(word.lower())
    nuclei = [index for index, phone in enumerate(phones) if phone in _SR_NUCLEI]
    levels = [0] * len(phones)
    if classes and len(classes) == len(nuclei):
        for index, digit in zip(nuclei, classes):
            levels[index] = _SR_ACCENT_LEVEL[int(digit)]
    return levels


def serbian_words(piece):
    """One text piece -> words as lists of ``(phone, stress)``; stress is 0 unless an accent dictionary is set."""
    words = []
    for word in re.split(r"[\s\-/]+", piece):
        letters = "".join(c for c in word if c.isalpha())
        phones = serbian_word(letters)
        if phones:
            words.append(list(zip(phones, serbian_accents(letters, phones))))
    return words


# --- French --------------------------------------------------------------------

def _dependencies():
    for folder in os.environ.get(DEPENDENCIES_VARIABLE, "").split(":"):
        if folder and folder not in sys.path:
            sys.path.append(folder)


# gruut's phones -> inventory symbols (those not listed are inventory symbols already).
_FR_PHONES = {"ɑ": ("a",), "g": ("ɡ",), "r": ("ʁ",), "ɹ": ("ʁ",), "x": ("ʁ",), "h": (), "ʔ": (), "tʃ": ("tʃ",), "dʒ": ("dʒ",),
              "ɛː": ("ɛ",), "oː": ("o",), "aː": ("a",), "ɜ": ("œ",), "ʌ": ("œ",), "æ": ("a",), "ɪ": ("i",), "ʊ": ("u",),
              "θ": ("s",), "ð": ("z",)}
# Short words that gruut 2.4 reads wrongly.
_FR_WORDS = {"est": ("ɛ",), "ce": ("s", "ə"), "ceci": ("s", "ə", "s", "i"), "cela": ("s", "ə", "l", "a")}
# Words after which the liaison is made (articles, pronouns, short prepositions
# and adverbs, numbers, the commonest verb forms and adjectives before a noun).
_FR_LIAISON = frozenset("""les des ces mes tes ses nos vos leurs aux un mon ton son on nous vous ils elles en dans chez
    sans sous très plus tout est sont ont petit petits grand grands deux trois six dix quand quels quelles
    aucun bien rien moins bon gros premiers premier dernier derniers autres plusieurs quelques certains
    mauvais beaux vieux nouveaux anciens""".split())
# Commonest words with an aspirated h or a glide that blocks the liaison.
_FR_ASPIRATED = frozenset("""haut haute hauts héros hasard honte huit huitième onze onzième oui haine hache haricot haricots
    hibou hollandais hongrois hurler yaourt yacht""".split())
_FR_LETTERS = frozenset("éèêëàâîïôöùûüçœæÿ")
_FR_COMMON = frozenset("""le la les un une des du de et est que qui dans pour pas ne je tu il elle nous vous ils elles on ce
    cette ces mon ton son ma ta sa au aux avec sur mais ou où donc comme plus très bien oui non merci bonjour suis es
    sont ai as avons avez ont était être avoir fait faire quoi quand comment pourquoi tout tous y en se si moi toi""".split())


def french_words(piece):
    """One text piece -> words as lists of ``(phone, 0)``. gruut (a dictionary
    plus a model for unknown words) reads the words, numbers and liaisons."""
    _dependencies()
    try:
        import gruut
    except ImportError as error:
        raise RuntimeError(f"French needs the gruut package with gruut-lang-fr (see {DEPENDENCIES_VARIABLE})") from error
    words, spellings = [], []
    # post_process=False: gruut's own liaison step writes the linking consonant
    # into its cached pronunciation, so a word would keep it for the rest of the run.
    for sentence in gruut.sentences(piece, lang="fr", post_process=False):
        for word in sentence:
            if not word.phonemes or word.is_major_break or word.is_minor_break:
                continue
            spelling = word.text.lower()
            phones = []
            for phone in _FR_WORDS.get(spelling) or word.phonemes:
                phone = "".join(c for c in phone if c not in "ˈˌ‿|‖")
                phones += _FR_PHONES.get(phone, (phone,)) if phone else ()
            if not phones:
                continue
            # Liaison: the silent final consonant of a linking word is said before a vowel.
            if words and spellings[-1] in _FR_LIAISON and phones[0] in VOWEL_SET | {"ɥ"} and spelling not in _FR_ASPIRATED:
                link = {"s": "z", "x": "z", "z": "z", "t": "t", "d": "t", "n": "n"}.get(spellings[-1][-1])
                if link and words[-1][-1] != link:
                    words[-1].append(link)
            words.append(phones)
            spellings.append(spelling)
    return [[(phone, 0) for phone in word] for word in words]


# --- Mandarin Chinese ------------------------------------------------------------

_ZH_INITIALS = {"b": "p", "p": "pʰ", "m": "m", "f": "f", "d": "t", "t": "tʰ", "n": "n", "l": "l", "g": "k", "k": "kʰ",
                "h": "x", "j": "tɕ", "q": "tɕʰ", "x": "ɕ", "zh": "ʈʂ", "ch": "ʈʂʰ", "sh": "ʂ", "r": "ɻ", "z": "ts",
                "c": "tsʰ", "s": "s"}
# pypinyin's strict finals (ü is written v) -> symbols.
_ZH_FINALS = {
    "a": ("a",), "o": ("o",), "e": ("ɤ",), "i": ("i",), "u": ("u",), "v": ("y",), "ai": ("ai",), "ei": ("ei",),
    "ao": ("au",), "ou": ("ou",), "an": ("a", "n"), "en": ("ɤ", "n"), "ang": ("a", "ŋ"), "eng": ("ɤ", "ŋ"),
    "ong": ("uŋ",), "er": ("ɚ",), "ia": ("ia",), "ie": ("ie",), "iao": ("i", "au"), "iou": ("iou",), "iu": ("iou",),
    "ian": ("ie", "n"), "in": ("i", "n"), "iang": ("ia", "ŋ"), "ing": ("i", "ŋ"), "iong": ("y", "uŋ"),
    "ua": ("ua",), "uo": ("uo",), "uai": ("uai",), "uei": ("uei",), "ui": ("uei",), "uan": ("ua", "n"),
    "uen": ("uə", "n"), "un": ("uə", "n"), "uang": ("ua", "ŋ"), "ueng": ("uə", "ŋ"), "ve": ("ye",), "ue": ("ye",),
    "van": ("ye", "n"), "vn": ("y", "n"), "io": ("iou",), "ê": ("ie",), "m": ("m",), "n": ("n",), "ng": ("ŋ",),
}
_ZH_APICAL = frozenset(("z", "c", "s", "zh", "ch", "sh", "r"))
_ZH_MARKS = str.maketrans({"。": ".", "、": ",", "《": '"', "》": '"', "「": '"', "」": '"', "『": '"', "』": '"', "·": " "})


def is_chinese(char):
    return "\u4e00" <= char <= "\u9fff" or "\u3400" <= char <= "\u4dbf"


def chinese_syllable(initial, final):
    """Symbols and tone of one syllable from pypinyin's initial and final with a
    tone digit (``("zh", "ong1")``); ``None`` when it is not a Mandarin syllable."""
    tone = int(final[-1]) if final[-1:].isdigit() else 5
    final = final.rstrip("012345")
    erhua = final.endswith("r") and final != "er"
    if erhua:
        final = final[:-1]
    if initial and initial not in _ZH_INITIALS or final not in _ZH_FINALS:
        return None
    phones = [(_ZH_INITIALS[initial], 0)] if initial else []
    body = ("ɨ",) if final == "i" and initial in _ZH_APICAL else _ZH_FINALS[final]
    phones += [(phone, TONE_BASE + tone) for phone in body + (("ɚ",) if erhua else ())]
    return phones


def chinese_words(piece):
    """One text piece -> a single word of ``(phone, tone feature)``. pypinyin
    reads the characters in context; anything that is not a character is skipped."""
    _dependencies()
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError as error:
        raise RuntimeError(f"Chinese needs the pypinyin package (see {DEPENDENCIES_VARIABLE})") from error
    text = "".join(c for c in piece if is_chinese(c))
    if not text:
        return []
    # tone_sandhi: the tones as they are said (two third tones in a row, 不 and 一 before another tone)
    options = dict(strict=True, neutral_tone_with_five=True, errors="ignore", tone_sandhi=True)
    initials = lazy_pinyin(text, style=Style.INITIALS, **options)
    finals = lazy_pinyin(text, style=Style.FINALS_TONE3, **options)
    phones = []
    for initial, final in zip(initials, finals):
        phones += chinese_syllable(initial, final) or [("?", 0)]
    return [phones] if phones else []


_RU_COMMON = frozenset("""и в не на что он с это как а то все она так его но ты к у же вы за бы по только мне было вот от
    меня нет о из ему теперь когда уже вам ведь там потом себя ничего может они тут где есть надо ней для мы тебя их чем была
    сам чтоб без будто чего раз тоже себе под будет тогда кто этот того потому этого какой совсем ним здесь этом один почти
    мой тем чтобы нее сейчас были куда зачем всех никогда можно при наконец два об другой хоть после над больше тот через эти
    нас про всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой им более
    всегда конечно всю между спасибо привет пожалуйста да очень хочу могу знаю тебе нам""".split())
_DE_COMMON = frozenset("""der die das und ist nicht ich du er sie wir ihr ein eine einen dem den des mit auf für von zu im
    es sich auch aber oder wie was wenn dass kann haben habe hat sind war noch nur schon sehr bitte danke guten tag ja nein mir
    mich dir dich uns heute morgen hier dort ihre ihnen ihren wurde worden werden wird gestern abend vielen dank bist kein keine
    mein meine sein seine dieser diese dieses nach bei aus als dann doch gut möchte können könnte muss soll wollen geht gibt
    mehr über unter vor wer warum wann welche zum zur vom bis alle alles etwas nichts immer wieder jetzt einem einer eines
    hatte hatten waren wäre würde habt seid machen macht weiß wissen kommen kommt sagen sagt viel wenig ganz frage sonst""".split())
_ES_COMMON = frozenset("""el la los las un una y que de en es no se lo por con para como pero más este esta muy todo también
    yo tú él ella nosotros usted qué cómo dónde cuándo gracias hola buenos días sí por favor estoy está son hay tengo tiene quiero
    puedo ahora aquí hoy mañana bien sus mis del cuando donde porque quién cuál muchas mucho poco algo siempre nunca estar tener
    hacer puede pueden quiere necesito listo perfecto número teléfono señor señora buenas tardes noches adiós hasta luego pronto
    claro entonces después antes desde eso esto ese esa estos estas ellos ellas fue era han has hemos soy eres somos están
    tienes tenemos vamos voy va hace decir dice ya nada todos todas otro otra""".split())
# Spellings that are common in one of the two and rare in Serbian, English and French.
_DE_HINT = re.compile(r"sch|[äöüß]|^.{3,}ung(en)?$|lich(e[nrms]?)?$|[hk]eit$|cht|tz|^ge.{3,}(t|en)$|^ver|^zu.{4,}|ei[nt]e?[nrms]?$")
_ES_HINT = re.compile(r"ción$|[áíóúñ]|mente$|dad$|^est[aáo]|ue[nrs]|ie[nr]|[aei]mos$|[ai]do$")


LANGUAGE_MODEL = Path(__file__).with_name("langid.json")     # written by scripts/build_langid.py
LANGUAGE_MARGIN = 4.0      # log-probability lead under which a guess from a few words is not trusted
PREVIOUS_BONUS = 4.0       # what the language of the sentence before is given in advance
RUSSIAN_BONUS = 4.0        # Cyrillic text is Russian more often than Serbian (which is mostly written in Latin letters)
SURE = 99.0
WORD_LEAD = 6.0            # the most one word can put a language ahead of the others
NAME_LEAD = 2.0            # the same for a word that looks like a name
WORD_VOTE = 4.0            # a word leads by this much: it points to its language
_language_model = None
# Whole utterances of one word that letters alone do not tell apart; a word of several languages keeps the previous one.
_ONE_WORD = {"en": "hello hi hey yes yeah sure thanks bye goodbye please sorry great right exactly welcome no ok okay stop super",
             "de": "hallo ja nein danke bitte genau tschüss tschuss gerne klar natürlich naturlich ok okay stop super",
             "es": "hola sí gracias vale claro adiós adios perfecto bueno no ok okay",
             "fr": "bonjour salut oui non merci voilà voila bonsoir pardon ok okay super stop",
             "sr": "zdravo da ne hvala važi vazi naravno izvolite dobro molim ćao cao doviđenja dovidjenja ok okej super stop ja"}
_ONE_WORD_LANGUAGES = {}
for _language, _words in _ONE_WORD.items():
    for _word in _words.split():
        _ONE_WORD_LANGUAGES.setdefault(_word, []).append(_language)


def is_cyrillic(char):
    return "а" <= char <= "я" or char in "ёјљњћђџ"


def language_words(text, names=False, marks=False):
    """Lower-case words of a sentence. Without ``names`` the tokens with a digit
    or a capital inside are left out (iPhone, TP-Link, WS7200 say nothing about the language).
    ``marks``: pairs ``(word, name-like)`` instead; name-like is a capitalised word inside the
    sentence, or the first word when a capitalised one follows it (Google Maps, Maria Gonzalez)."""
    words, capital = [], []
    for raw in text.split():
        core = raw.strip(".,!?;:¿¡\"'()«»…")
        if not names and (any(c.isdigit() for c in core) or any(c.isupper() for c in core[1:])):
            continue
        found = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)*", raw.lower())
        words += found
        capital += [core[:1].isupper()] * len(found)
    if not marks:
        return words
    return [(word, capital[k] and (k > 0 or len(words) > 1 and capital[1])) for k, word in enumerate(words)]


def letter_grams(words, n):
    """Letter n-grams of the words joined and padded with spaces."""
    clean = " " + " ".join(words) + " "
    return [clean[k:k + n] for k in range(len(clean) - n + 1)]


def language_scores(text, previous=None):
    """language -> log score of a sentence or of its first words; a single entry when the script alone decides.
    Naive Bayes over letter n-grams and whole words, learned from sentences (``scripts/build_langid.py``),
    one model for Latin letters (sr en fr de es) and one for Cyrillic (sr ru). ``None`` without the model file."""
    global _language_model
    if any(is_chinese(c) for c in text):
        return {"zh": 0.0}
    if any("ء" <= c <= "ي" for c in text):
        return {"ar": 0.0}
    if _language_model is None:
        _language_model = json.loads(LANGUAGE_MODEL.read_text(encoding="utf-8")) if LANGUAGE_MODEL.exists() else {}
    if not _language_model:
        return None
    cyrillic = any(is_cyrillic(c) for c in text.lower())
    model = _language_model["cyrillic" if cyrillic else "latin"]
    marked = language_words(text, marks=True) or language_words(text, names=True, marks=True)
    if cyrillic:
        marked = [pair for pair in marked if any(is_cyrillic(c) for c in pair[0])] or marked
    words = [word for word, _ in marked]
    if not words:
        return {previous: 0.0} if previous in model["grams"] else None
    if len(words) == 1 and previous in _ONE_WORD_LANGUAGES.get(words[0], ()):
        return {previous: 0.0}
    if len(words) == 1 and words[0] in _ONE_WORD_LANGUAGES and not cyrillic:
        return {_ONE_WORD_LANGUAGES[words[0]][0]: 0.0}
    n, weight = _language_model["n"], _language_model["word_weight"]
    scores, dissent = dict.fromkeys(model["grams"], 0.0), {}
    for word, name in marked:   # word by word, so that one word cannot outweigh the others (a loanword, a name)
        own = {}
        for language in scores:
            table, floor = model["grams"][language], model["gram_floor"][language]
            own[language] = sum(table.get(gram, floor) for gram in letter_grams([word], n)) + weight * model["words"][language].get(
                word, model["word_floor"][language])
        order = sorted(own, key=own.get, reverse=True)
        if own[order[0]] - own[order[1]] >= WORD_VOTE and not name:
            dissent[order[0]] = dissent.get(order[0], 0) + 1
        for language in scores:
            scores[language] += max(own[language], own[order[0]] - (NAME_LEAD if name else WORD_LEAD))
    if cyrillic:
        scores["ru"] += RUSSIAN_BONUS
    if previous in scores:
        scores[previous] += PREVIOUS_BONUS
    scores[None] = dissent          # languages that single words clearly point to
    return scores


def guess_language(text, previous=None):
    """``(language, lead)``: the most probable language and its log-probability lead over the next one
    (``SURE`` when the script decides). The lead is 0 when some word clearly points to another language
    (``El meeting de``): live synthesis waits for more words while the lead is under ``LANGUAGE_MARGIN``.
    ``previous``: the language of the sentence before, which gets a head start."""
    scores = language_scores(text, previous)
    if scores is None:
        return _language_by_rules(text), SURE
    dissent = scores.pop(None, {})
    order = sorted(scores, key=scores.get, reverse=True)
    lead = scores[order[0]] - scores[order[1]] if len(order) > 1 else SURE
    return order[0], 0.0 if any(language != order[0] for language in dissent) else lead


def detect_language(text, previous=None):
    """The language of one sentence (see ``guess_language``). For the inference
    script; training data always carries its language."""
    return guess_language(text, previous)[0]


def _language_by_rules(text):
    """Without the model file: scripts, then counts of common words."""
    lower = text.lower()
    if any(is_cyrillic(c) for c in lower):
        if any(c in "јљњћђџ" for c in lower):
            return "sr"
        return "ru" if any(c in "ыэъщёяюйь" for c in lower) or any(word in _RU_COMMON for word in re.findall(r"[а-яё]+", lower)) else "sr"
    if "¿" in lower or "¡" in lower or "ñ" in lower:
        return "es"
    if "ß" in lower or "ä" in lower:
        return "de"
    words = re.findall(r"[a-zà-ÿœ']+", lower)
    german = sum(2 * (word in _DE_COMMON) + bool(_DE_HINT.search(word)) for word in words)
    spanish = sum(2 * (word in _ES_COMMON) + bool(_ES_HINT.search(word)) for word in words)
    foreign = (_FR_LETTERS | _SR_DIACRITICS) - set("äöüáíóúñ")
    others = max(sum(2 * (word in table) for word in words) for table in (_FR_COMMON, _SR_COMMON, _EN_COMMON)) + sum(
        any(c in foreign for c in word) for word in words)
    if max(german, spanish) > others and max(german, spanish) > 2:
        return "de" if german >= spanish else "es"
    french = sum(word in _FR_COMMON for word in re.findall(r"[a-zà-ÿœ']+", lower))
    if any(c in _FR_LETTERS for c in lower) and not any(c in _SR_DIACRITICS for c in lower) or french * 3 >= max(len(lower.split()), 1) and french > 1:
        return "fr"
    if any(c in _SR_DIACRITICS or c in _SR_CYRILLIC for c in lower):
        return "sr"
    words = re.findall(r"[a-z']+", lower)
    serbian = sum(word in _SR_COMMON for word in words)
    english = sum(word in _EN_COMMON for word in words)
    if serbian != english:
        return "sr" if serbian > english else "en"
    return "en" if sum(bool(_EN_HINT.search(word)) for word in words) * 3 >= max(len(words), 1) else "sr"


def phonemize(text, lang="en"):
    """Tokens of ``text`` read in ``lang`` (one of ``LANGUAGES``)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must not be empty")
    if lang not in LANGUAGES:
        raise ValueError(f"language must be one of {LANGUAGES}, not {lang!r}")
    if lang == "sr":
        return tokenize([(True, piece) if punctuation else (False, serbian_words(piece))
                         for punctuation, piece in chunks(normalize_text(serbian_latin(text)))], native=True)
    if lang == "fr":
        return tokenize([(True, piece) if punctuation else (False, french_words(piece))
                         for punctuation, piece in chunks(normalize_text(text))], native=True)
    if lang == "zh":
        return tokenize([(True, piece) if punctuation else (False, chinese_words(piece))
                         for punctuation, piece in chunks(normalize_text(text.translate(_ZH_MARKS)))], native=True)
    if lang in ("de", "es", "ru", "ar"):
        from . import more
        if lang == "ar":
            text = more.arabic_vowels(text.translate(more._AR_PUNCTUATION))
        words = {"de": more.german_words, "es": more.spanish_words, "ru": more.russian_words, "ar": more.arabic_words}[lang]
        text = text.replace("¿", " ").replace("¡", " ")
        return tokenize([(True, piece) if punctuation else (False, words(piece)) for punctuation, piece in chunks(normalize_text(text))],
                        native=True)
    if _frontend == "own":
        return tokenize(_dizione().pieces(text))
    pieces = []
    for punctuation, piece in chunks(normalize_text(text)):
        pieces.append((True, piece) if punctuation else (False, espeak_words(piece)))
    return tokenize(pieces)


def is_phone(token_ids):
    """Boolean list/tensor helper: tokens that must be realised as audio."""
    return [int(i) in PHONE_IDS for i in token_ids]
