"""Front ends of German, Spanish, Russian and Arabic: one text piece -> words as lists of ``(phone, stress)``.

German    a pronunciation dictionary (german_mfa.dict), compounds split into dictionary words, spelling rules
          for the rest; no stress.
Spanish   spelling rules; stress from the written accent or the rule of the last letter.
Russian   stress from silero-stress (a dictionary of word forms, a model for homographs and unknown words),
          then spelling rules: soft consonants, vowel reduction, devoicing, voicing assimilation.
Arabic    short vowels from the CATT vocalisation model, then spelling rules: long vowels, doubling, the
          article before sun letters, pausal forms before a mark.

The optional packages are looked up in the folders of TINY_VOCA_DEPS, as for French and Chinese.
"""
import re
import unicodedata

from .text import DEPENDENCIES_VARIABLE, VOWEL_SET, _dependencies

GERMAN_G2P_VERSION = 2
SPANISH_G2P_VERSION = 1
RUSSIAN_G2P_VERSION = 1
ARABIC_G2P_VERSION = 1


def _number_words(text, lang):
    """Digits written out, where num2words is there and knows the language."""
    if not re.search(r"\d", text):
        return text
    _dependencies()
    try:
        from num2words import num2words
    except ImportError:
        return re.sub(r"\d+", " ", text)

    def say(match):
        try:
            return " " + num2words(int(match[0]), lang=lang) + " "
        except Exception:  # noqa: BLE001
            return " "
    return re.sub(r"\d+", say, text)


# --- German --------------------------------------------------------------------

GERMAN_LEXICON = "german_mfa.dict"      # Montreal Forced Aligner's German dictionary (CC BY 4.0), in a folder of TINY_VOCA_DEPS
# The dictionary's phones -> inventory symbols (those not listed are inventory symbols already).
_DE_PHONES = {"kʰ": ("k",), "tʰ": ("t",), "pʰ": ("p",), "cʰ": ("k",), "c": ("k",), "ɟ": ("ɡ",), "aj": ("aɪ",), "aw": ("aʊ",),
              "ɔʏ": ("ɔɪ",), "n̩": ("ə", "n"), "l̩": ("ə", "l"), "m̩": ("ə", "m"), "pf": ("p", "f"), "ɲ": ("n",), "g": ("ɡ",)}
# Words where the dictionary's likeliest reading is not the one wanted.
_DE_WORDS = {"es": ("ɛ", "s"), "das": ("d", "a", "s"), "weg": ("v", "ɛ", "k")}
_DE_LINK_PHONES = {"": (), "s": ("s",), "es": ("ə", "s"), "n": ("n",), "en": ("ə", "n"), "e": ("ə",)}
_DE_LINKS = tuple(_DE_LINK_PHONES)
_DE_FRONT = frozenset("eiäöüylnr")
_DE_VOWELS = frozenset("aeiouäöüy")
_DE_LONG = {"a": "aː", "e": "eː", "i": "iː", "o": "oː", "u": "uː", "ä": "eː", "ö": "øː", "ü": "yː", "y": "yː"}
_DE_SHORT = {"a": "a", "e": "ɛ", "i": "ɪ", "o": "ɔ", "u": "ʊ", "ä": "ɛ", "ö": "œ", "ü": "ʏ", "y": "ʏ"}
_DE_PLAIN = {"b": "b", "d": "d", "f": "f", "g": "ɡ", "h": "h", "j": "j", "k": "k", "l": "l", "m": "m", "n": "n", "p": "p", "r": "ʁ",
             "t": "t", "v": "f", "w": "v", "x": "ks", "z": "ts", "c": "k", "ß": "s", "q": "k"}
_DE_FINAL = {"b": "p", "d": "t", "ɡ": "k", "z": "s", "v": "f"}
_german_lexicon = None


def german_lexicon():
    """Word -> phones of its likeliest reading; empty when the dictionary file is not there."""
    global _german_lexicon
    if _german_lexicon is None:
        import os
        table, best = {}, {}
        for folder in os.environ.get(DEPENDENCIES_VARIABLE, "").split(":"):
            path = os.path.join(folder, GERMAN_LEXICON)
            if folder and os.path.exists(path):
                with open(path, encoding="utf-8") as lines:
                    for line in lines:
                        fields = line.rstrip("\n").split("\t")
                        if len(fields) < 2 or "spn" in fields[-1].split():
                            continue
                        try:
                            weight = float(fields[1])
                        except ValueError:
                            weight = 1.0
                        word = unicodedata.normalize("NFC", fields[0].lower())
                        if weight > best.get(word, -1.0):
                            best[word] = weight
                            table[word] = tuple(q for phone in fields[-1].split() for q in _DE_PHONES.get(phone, (phone,)))
                break
        _german_lexicon = table
    return _german_lexicon


def german_rules(word):
    """Phones of a word no dictionary knows, from the spelling."""
    phones, i, size = [], 0, len(word)
    while i < size:
        rest, before = word[i:], word[i - 1] if i else ""
        c = word[i]
        seen = any(q in VOWEL_SET for q in phones)
        step, out = 1, ()
        if rest.startswith("tsch"):
            step, out = 4, ("tʃ",)
        elif rest.startswith("sch"):
            step, out = 3, ("ʃ",)
        elif rest.startswith("chs"):
            step, out = 3, ("k", "s")
        elif rest.startswith("ch"):
            step, out = 2, ("k",) if i == 0 else ("x",) if before in "aou" else ("ç",)
        elif rest.startswith(("ck", "kk")):
            step, out = 2, ("k",)
        elif rest.startswith("ph"):
            step, out = 2, ("f",)
        elif rest.startswith("pf"):
            step, out = 2, ("p", "f")
        elif rest.startswith("qu"):
            step, out = 2, ("k", "v")
        elif rest.startswith(("th", "dt", "tt")):
            step, out = 2, ("t",)
        elif rest.startswith(("tz", "zz")):
            step, out = 2, ("ts",)
        elif rest.startswith("ng"):
            step, out = 2, ("ŋ",)
        elif c == "n" and rest[1:2] == "k":
            out = ("ŋ",)
        elif i == 0 and rest.startswith(("sp", "st")):
            step, out = 2, ("ʃ", "p" if rest[1] == "p" else "t")
        elif rest.startswith("ss"):
            step, out = 2, ("s",)
        elif c == "s":
            out = ("z",) if rest[1:2] in _DE_VOWELS and (i == 0 or before in _DE_VOWELS or before in "lmnr") else ("s",)
        elif rest.startswith(("ei", "ai", "ey", "ay")):
            step, out = 2, ("aɪ",)
        elif rest.startswith(("eu", "äu")):
            step, out = 2, ("ɔɪ",)
        elif rest.startswith("au"):
            step, out = 2, ("aʊ",)
        elif rest.startswith("ie"):
            step, out = 2, ("iː",)
        elif c in _DE_VOWELS:
            after = rest[1:]
            if after[:1] == c and c in "aeo":                                   # Saal, See, Boot
                step, out = 2, (_DE_LONG[c],)
            elif after[:1] == "h" and after[1:2] not in _DE_VOWELS:             # Bahn, sehr
                step, out = 2, (_DE_LONG[c],)
            elif c == "e" and after[:1] == "r" and after[1:2] not in _DE_VOWELS and (seen or word.startswith("ver")):
                step, out = 2, (("ɛ", "ɐ") if not seen else ("ɐ",))            # Vater, änderst; ver-
            elif c == "e" and seen and (len(after) < 2 or after[1] in _DE_VOWELS or after in ("st", "nd", "ns", "ln", "rn", "lt", "nt")
                                        or (after[:2] in ("lt", "nd", "ln", "rn") and after[2:3] in _DE_VOWELS)):
                out = ("ə",)                                                    # unstressed e after the first syllable
            elif c == "e" and i == 1 and word[0] in "bg" and len(word) > 4 and after[:1] not in _DE_VOWELS:   # be-, ge-
                out = ("ə",)
            else:
                consonants = len(after) - len(after.lstrip("bcdfghjklmnpqrstvwxzß"))
                out = (_DE_SHORT[c],) if consonants >= 2 or after[:1] == "x" else (_DE_LONG[c],)
        elif c in _DE_PLAIN:
            if rest[1:2] == c:
                step = 2
            out = ("k", "s") if c == "x" else (_DE_PLAIN[c],)
            if c == "r" and i > 0 and before in _DE_VOWELS and rest[1:2] not in _DE_VOWELS and phones and phones[-1].endswith("ː"):
                out = ("ɐ",)
            if c == "h" and i > 0 and before in _DE_VOWELS and not (i == 2 and word[:2] in ("be", "ge")):
                out = ()
        phones += out
        i += step
    if word.endswith("ig") and len(phones) >= 2:
        phones[-2:] = ["ɪ", "ç"]
    elif phones and phones[-1] in _DE_FINAL:
        phones[-1] = _DE_FINAL[phones[-1]]
    return tuple(phones)


def german_word(word, depth=0):
    """Phones of one lower-case word: the dictionary, then a split into dictionary words, then the spelling rules."""
    lexicon = german_lexicon()
    for form in (word, word.replace("ß", "ss"), word.replace("ss", "ß")):
        if form in _DE_WORDS:
            return _DE_WORDS[form]
        if form in lexicon:
            return lexicon[form]
    if depth < 3 and len(word) >= 6:
        for cut in range(len(word) - 3, 2, -1):                                 # the longest first part wins
            head = lexicon.get(word[:cut])
            if head is None:
                continue
            for link in _DE_LINKS:
                tail = word[cut + len(link):]
                if not word[cut:].startswith(link) or len(tail) < 3 or (link and word[:cut + len(link)] in lexicon):
                    continue
                if tail in lexicon:
                    return head + _DE_LINK_PHONES[link] + lexicon[tail]
        for cut in range(len(word) - 3, 2, -1):
            if word[:cut] in lexicon:
                if _german_known(word[cut:], depth + 1):
                    return lexicon[word[:cut]] + german_word(word[cut:], depth + 1)
    return german_rules(word)


def _german_known(word, depth):
    """Whether a word is a dictionary word or splits fully into dictionary words."""
    lexicon = german_lexicon()
    if word in lexicon:
        return True
    if depth >= 3 or len(word) < 6:
        return False
    return any(word[:cut] in lexicon and _german_known(word[cut:], depth + 1) for cut in range(len(word) - 3, 2, -1))


def german_words(piece):
    words = []
    for chunk in re.split(r"[\s\-/]+", _number_words(unicodedata.normalize("NFC", piece.lower()), "de")):
        for part in ([chunk] if "".join(c for c in chunk if c.isalpha()) in german_lexicon() else re.split(r"['’`]", chunk)):
            letters = "".join(c for c in part if c.isalpha())
            if not letters:
                continue
            phones = ("s",) if letters == "s" and part != chunk else german_word(letters)
            if phones:
                words.append([(phone, 0) for phone in phones])
    return words


# --- Spanish -------------------------------------------------------------------

_ES_ACCENTED = {"á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u"}
_ES_STRONG = frozenset("aeo")
_ES_PLAIN = {"b": "b", "v": "b", "d": "d", "f": "f", "k": "k", "l": "l", "m": "m", "n": "n", "ñ": "ɲ", "p": "p", "s": "s",
             "t": "t", "w": "w", "j": "x", "z": "θ"}
# Words said without a stress of their own (articles, short prepositions, object pronouns, conjunctions).
_ES_UNSTRESSED = frozenset("""el la los las un una unos unas de del al a en con por para sin sobre y e o u ni que se me te lo le les
    nos os mi tu su mis tus sus pero si como cuando donde porque aunque desde hasta entre""".split())


def spanish_word(word):
    """Phones of one lower-case word and the index of the stressed one (None: no vowel)."""
    word = unicodedata.normalize("NFC", word)
    units = []       # [phone, vowel letter or "", written accent]
    i = 0
    while i < len(word):
        c, after = word[i], word[i + 1:i + 2]
        base = _ES_ACCENTED.get(c, c)
        front = _ES_ACCENTED.get(after, after) in ("e", "i")
        step = 1
        if base in "aeiou":
            units.append([base, base, c in _ES_ACCENTED])
        elif c == "ü":
            units.append(["w", "", False])
        elif c == "h":
            if after == "u" and word[i + 2:i + 3] and _ES_ACCENTED.get(word[i + 2], word[i + 2]) in "aeio":       # hueso, huevo
                units.append(["w", "", False]); step = 2
        elif c == "c":
            if after == "h":
                units.append(["tʃ", "", False]); step = 2
            else:
                units.append(["θ" if front else "k", "", False])
        elif c == "q":
            units.append(["k", "", False]); step = 2 if after == "u" else 1
        elif c == "g":
            if after in ("u",) and _ES_ACCENTED.get(word[i + 2:i + 3], word[i + 2:i + 3]) in ("e", "i"):
                units.append(["ɡ", "", False]); step = 2
            else:
                units.append(["x" if front else "ɡ", "", False])
        elif c == "l" and after == "l":
            units.append(["ʎ", "", False]); step = 2
        elif c == "r":
            if after == "r":
                units.append(["r", "", False]); step = 2
            else:
                units.append(["r" if i == 0 or word[i - 1] in "nls" else "ɾ", "", False])
        elif c == "x":
            units += [["k", "", False], ["s", "", False]]
        elif c == "y":
            vowel = i == len(word) - 1 or not (after and _ES_ACCENTED.get(after, after) in "aeiou")
            units.append(["i", "i", False] if vowel else ["j", "", False])
        elif c in _ES_PLAIN:
            units.append([_ES_PLAIN[c], "", False])
        i += step
    # Syllable nuclei: a weak vowel (i, u without an accent) next to another vowel is a glide.
    vowels = [k for k, u in enumerate(units) if u[1]]
    nuclei = []
    for k in vowels:
        phone, letter, accent = units[k]
        weak = letter in "iu" and not accent
        beside = [units[j] for j in (k - 1, k + 1) if 0 <= j < len(units) and units[j][1]]
        if weak and any(n[1] in _ES_STRONG or n[2] for n in beside):
            units[k][0], units[k][1] = ("j" if letter == "i" else "w"), ""
        elif weak and k + 1 < len(units) and units[k + 1][1] in ("i", "u") and units[k + 1][1] != letter:       # ciudad, cuidar
            units[k][0], units[k][1] = ("j" if letter == "i" else "w"), ""
        else:
            nuclei.append(k)
    if not nuclei:
        return [u[0] for u in units], None
    written = [k for k in nuclei if units[k][2]]
    if written:
        stressed = written[0]
    elif len(nuclei) == 1 or word[-1] not in "aeiouns" and word[-1] not in _ES_ACCENTED:
        stressed = nuclei[-1]
    else:
        stressed = nuclei[-2]
    return [u[0] for u in units], stressed


def spanish_words(piece):
    words = []
    for word in re.split(r"[\s\-/]+", _number_words(piece.lower(), "es")):
        letters = "".join(c for c in word if c.isalpha())
        if not letters:
            continue
        phones, stressed = spanish_word(letters)
        if phones:
            quiet = letters in _ES_UNSTRESSED
            words.append([(phone, 1 if k == stressed and not quiet else 0) for k, phone in enumerate(phones)])
    return words


# --- Russian -------------------------------------------------------------------

_RU_CONSONANTS = {"б": "b", "в": "v", "г": "ɡ", "д": "d", "ж": "ʐ", "з": "z", "й": "j", "к": "k", "л": "l", "м": "m", "н": "n",
                  "п": "p", "р": "r", "с": "s", "т": "t", "ф": "f", "х": "x", "ц": "ts", "ч": "tɕ", "ш": "ʂ", "щ": "ɕ"}
_RU_SOFT = {"b": "bʲ", "v": "vʲ", "ɡ": "ɡʲ", "d": "dʲ", "z": "zʲ", "k": "kʲ", "l": "ʎ", "m": "mʲ", "n": "ɲ", "p": "pʲ", "r": "rʲ",
            "s": "sʲ", "t": "tʲ", "f": "fʲ", "x": "xʲ"}
_RU_VOWELS = {"а": "a", "о": "o", "у": "u", "э": "e", "ы": "ɨ", "и": "i", "е": "e", "ё": "o", "ю": "u", "я": "a"}
_RU_SOFTENING = frozenset("еёюяиь")
_RU_ALWAYS_HARD = frozenset("жшц")
_RU_ALWAYS_SOFT = frozenset("чщй")
_RU_VOICED = {"b": "p", "bʲ": "pʲ", "v": "f", "vʲ": "fʲ", "ɡ": "k", "ɡʲ": "kʲ", "d": "t", "dʲ": "tʲ", "ʐ": "ʂ", "z": "s", "zʲ": "sʲ"}
_RU_VOICELESS = {value: key for key, value in _RU_VOICED.items()}
_RU_OBSTRUENT_VOICELESS = frozenset(_RU_VOICELESS) | {"x", "xʲ", "ts", "tɕ", "ɕ"}
# -ого / -его is said with v, except in these words.
_RU_GO = frozenset("много немного намного дорого недорого строго убого полого".split())
_RU_WORDS = {"что": "што", "чтобы": "штобы", "конечно": "конешно", "сегодня": "севодня", "его": "ево", "ничего": "ничево",
             "чего": "чево", "скучно": "скушно", "нарочно": "нарошно", "легко": "лехко", "мягко": "мяхко", "бог": "бох",
             "пожалуйста": "пожалуста", "здравствуйте": "здраствуйте", "здравствуй": "здраствуй", "солнце": "сонце",
             "сердце": "серце", "чувство": "чуство", "счастье": "щастье", "счёт": "щёт", "мужчина": "мущина"}
_accentor = None


def russian_stress(text):
    """``text`` with ``+`` before every stressed vowel (and ё restored)."""
    global _accentor
    if _accentor is None:
        _dependencies()
        try:
            from silero_stress import load_accentor
        except ImportError as error:
            raise RuntimeError(f"Russian needs the silero-stress package (see {DEPENDENCIES_VARIABLE})") from error
        _accentor = load_accentor()
    return _accentor(text)


def russian_word(word):
    """One lower-case word with ``+`` before its stressed vowel -> [(phone, stress)]."""
    mark = word.find("+")
    plain = word.replace("+", "")
    spoken = _RU_WORDS.get(plain)
    if spoken is None and len(plain) > 3 and plain.endswith(("ого", "его")) and plain not in _RU_GO:
        spoken = plain[:-2] + "во"
    if spoken is None:
        spoken = re.sub(r"ться$|тся$", "ца", plain)
    # The stressed letter keeps its place: these respellings never change the letters before it.
    stress_at = mark if 0 <= mark < len(spoken) else None
    if "ё" in spoken and stress_at is None:
        stress_at = spoken.index("ё")
    vowel_places = [i for i, c in enumerate(spoken) if c in _RU_VOWELS]
    if stress_at is None and len(vowel_places) == 1:
        stress_at = vowel_places[0]
    stressed_number = vowel_places.index(stress_at) if stress_at in vowel_places else None
    phones, number = [], 0
    for i, c in enumerate(spoken):
        before, after = spoken[i - 1] if i else "", spoken[i + 1:i + 2]
        if c in _RU_CONSONANTS:
            phone = _RU_CONSONANTS[c]
            if after in _RU_SOFTENING and c not in _RU_ALWAYS_HARD and c not in _RU_ALWAYS_SOFT:
                phone = _RU_SOFT.get(phone, phone)
            phones.append((phone, 0))
        elif c in _RU_VOWELS:
            stressed = i == stress_at
            iotated = c in "еёюя" and (i == 0 or before in _RU_VOWELS or before in "ьъ")
            after_soft = before in _RU_ALWAYS_SOFT or (before in _RU_CONSONANTS and before not in _RU_ALWAYS_HARD and c in "еёюяи")
            if iotated or (c == "и" and before == "ь"):
                phones.append(("j", 0))
            vowel = _RU_VOWELS[c]
            if c == "и" and before in _RU_ALWAYS_HARD:
                vowel = "ɨ"
            if not stressed:      # reduction
                last = i == len(spoken) - 1
                if c in "ао" and not (after_soft or iotated):
                    pretonic = stressed_number is not None and number == stressed_number - 1
                    vowel = "ɐ" if pretonic or number == 0 and not phones else "ə"
                elif c in "еэ" and before in _RU_ALWAYS_HARD:
                    vowel = "ɨ"
                elif c in "ея" or c == "а" and after_soft:
                    vowel = "ə" if last and c == "я" else "ɪ"
                elif c == "э":
                    vowel = "ɪ"
            phones.append((vowel, 1 if stressed else 0))
            number += 1
    # Voicing: the last obstruent of the word is voiceless; inside a cluster the last obstruent decides.
    names = [p for p, _ in phones]
    for k in range(len(names) - 1, -1, -1):
        following = names[k + 1] if k + 1 < len(names) else None
        if names[k] in _RU_VOICED and (following is None or following in _RU_OBSTRUENT_VOICELESS):
            names[k] = _RU_VOICED[names[k]]
        elif names[k] in _RU_VOICELESS and following in _RU_VOICED and following not in ("v", "vʲ"):
            names[k] = _RU_VOICELESS[names[k]]
    return [(name, level) for name, (_, level) in zip(names, phones)]


def russian_words(piece):
    text = russian_stress(_number_words(piece, "ru")).lower()
    words = []
    for word in re.split(r"[\s\-/]+", text):
        letters = "".join(c for c in word if c == "+" or "а" <= c <= "я" or c == "ё")
        phones = russian_word(letters) if letters.strip("+") else []
        if phones:
            words.append(phones)
    return words


# --- Arabic --------------------------------------------------------------------

_AR_CONSONANTS = {"ب": "b", "ت": "t", "ث": "θ", "ج": "dʒ", "ح": "ħ", "خ": "x", "د": "d", "ذ": "ð", "ر": "r", "ز": "z", "س": "s",
                  "ش": "ʃ", "ص": "sˤ", "ض": "dˤ", "ط": "tˤ", "ظ": "ðˤ", "ع": "ʕ", "غ": "ɣ", "ف": "f", "ق": "q", "ك": "k", "ل": "l",
                  "م": "m", "ن": "n", "ه": "h", "و": "w", "ي": "j", "ء": "ʔ", "أ": "ʔ", "إ": "ʔ", "ؤ": "ʔ", "ئ": "ʔ", "ة": "t",
                  "پ": "p", "ڤ": "v", "گ": "ɡ", "چ": "tʃ"}
_FATHA, _DAMMA, _KASRA, _SUKUN, _SHADDA, _FATHATAN, _DAMMATAN, _KASRATAN = "َ", "ُ", "ِ", "ْ", "ّ", "ً", "ٌ", "ٍ"
_AR_SHORT = {_FATHA: "a", _DAMMA: "u", _KASRA: "i"}
_AR_TANWIN = {_FATHATAN: "a", _DAMMATAN: "u", _KASRATAN: "i"}
_AR_MARKS = frozenset((_FATHA, _DAMMA, _KASRA, _SUKUN, _SHADDA, _FATHATAN, _DAMMATAN, _KASRATAN, "ٰ"))
_AR_LONG = {"a": "aː", "u": "uː", "i": "iː"}
_AR_PUNCTUATION = str.maketrans({"،": ",", "؟": "?", "؛": ";", "٪": " ", "ـ": ""})
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
# Words written without the long a they are said with (the vocalisation model leaves them so).
_AR_WORDS = {"هذا": "هَاذَا", "هذه": "هَاذِهِ", "هذان": "هَاذَانِ", "هؤلاء": "هَاؤُلَاءِ", "ذلك": "ذَالِكَ", "لكن": "لَاكِنْ", "لكنه": "لَاكِنَّهُ",
             "لكنها": "لَاكِنَّهَا", "الله": "اللَّاه", "أولئك": "أُلَائِكَ", "كذلك": "كَذَالِكَ", "هكذا": "هَاكَذَا", "الرحمن": "الرَّحْمَان",
             "طه": "طَاهَا", "إله": "إِلَاه"}
_vocaliser = None


def is_arabic(char):
    return "ء" <= char <= "ي" or char in "پڤگچ"


def arabic_vowels(text):
    """``text`` with its short vowels written (CATT). Words keep their order and
    their marks; a word the model returns differently is left as it was."""
    global _vocaliser
    text = _number_words(text.translate(_AR_DIGITS), "ar")
    if not any(is_arabic(c) for c in text) or any(c in _AR_MARKS - {_SHADDA} for c in text) and sum(c in _AR_MARKS for c in text) * 3 > sum(is_arabic(c) for c in text):
        return text          # nothing to do, or vocalised already
    if _vocaliser is None:
        _dependencies()
        try:
            from catt_tashkeel import CATTEncoderOnly
        except ImportError as error:
            raise RuntimeError(f"Arabic needs the catt-tashkeel package (see {DEPENDENCIES_VARIABLE})") from error
        import onnxruntime
        session = onnxruntime.InferenceSession

        def few_threads(*args, **kwargs):       # one thread per core of a big machine is slower and fails under Slurm
            options = kwargs.pop("sess_options", None) or onnxruntime.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 2
            return session(*args, sess_options=options, **kwargs)
        onnxruntime.InferenceSession = few_threads
        try:
            _vocaliser = CATTEncoderOnly()
        finally:
            onnxruntime.InferenceSession = session
    bare = lambda word: "".join(c for c in word if is_arabic(c))
    parts = re.split(r"(\s+)", text)
    arabic = [k for k, part in enumerate(parts) if bare(part)]
    spoken = _vocaliser.do_tashkeel(" ".join(bare(parts[k]) for k in arabic), verbose=False).split()
    if len(spoken) != len(arabic):
        return text
    for k, word in zip(arabic, spoken):
        prefix = bare(parts[k])[:1] if bare(parts[k])[:1] in "وفبلك" and bare(parts[k])[1:] in _AR_WORDS else ""
        if bare(parts[k])[len(prefix):] in _AR_WORDS:
            word = (prefix + "\u064e" if prefix in ("و", "ف", "ك") else prefix + "\u0650" if prefix else "") + _AR_WORDS[bare(parts[k])[len(prefix):]]
            edges = re.match(r"^([^\u0621-\u064a]*)(.*?)([^\u0621-\u0652]*)$", parts[k], re.S)
            parts[k] = edges[1] + word + edges[3]
        elif bare(word) == bare(parts[k]):
            edges = re.match(r"^([^ء-ي]*)(.*?)([^ء-ْ]*)$", parts[k], re.S)
            parts[k] = edges[1] + word + edges[3]
    return "".join(parts)


def arabic_word(word, first, last):
    """One vocalised word -> phones. ``first``: nothing is said before it; ``last``: a pause follows (pausal form)."""
    letters = []          # [letter, marks]
    for c in word:
        if c in _AR_MARKS:
            if letters:
                letters[-1][1] += c
        elif is_arabic(c) or c in "اىآٱ":
            letters.append([c, ""])
    if last and letters:          # pausal form: no case vowel, -an is a long a, the feminine ending is -a
        end = letters[-1]
        if end[0] == "ا" and len(letters) > 1 and _FATHATAN in letters[-2][1]:
            letters[-2][1] = letters[-2][1].replace(_FATHATAN, _FATHA)
        elif end[0] == "ة":
            letters.pop()
        elif end[0] not in "اىوي" or any(m in end[1] for m in _AR_SHORT) or any(m in end[1] for m in _AR_TANWIN):
            end[1] = "".join(m for m in end[1] if m == _SHADDA)
    phones = []
    for k, (c, marks) in enumerate(letters):
        before = letters[k - 1] if k else None
        vowel_before = phones[-1] if phones and phones[-1] in ("a", "u", "i") else None
        short = next((_AR_SHORT[m] for m in marks if m in _AR_SHORT), None)
        tanwin = next((_AR_TANWIN[m] for m in marks if m in _AR_TANWIN), None)
        own = short or tanwin
        if c in "اٱ":
            if k == 0:
                if first or not marks:
                    phones += ["ʔ", short or "a"] if first else ([short] if short else [])
            elif before and any(m in before[1] for m in _AR_TANWIN):
                pass                                      # the alif that carries -an
            elif (k <= 2 and k + 2 < len(letters) and all(letter in "وفبكل" for letter, _ in letters[:k])
                  and (_SUKUN in letters[k + 1][1] or letters[k + 1][0] == "ل" and not letters[k + 1][1])):
                pass                                      # silent after a one-letter word in front: wa-l-bayt, bi-smi
            elif vowel_before == "a":
                phones[-1] = "aː"
            elif vowel_before == "u" and k == len(letters) - 1:
                phones[-1] = "uː"                         # the silent alif after the plural -u
            continue
        if c == "آ":
            phones += ["ʔ", "aː"]
            continue
        if c == "ى":
            if vowel_before == "a":
                phones[-1] = "aː"
            elif not own:
                phones.append("aː")
            continue
        if "ٰ" in marks and not own:                # dagger alif: هذا, لكن
            phones += [_AR_CONSONANTS[c], "aː"]
            continue
        if c in "وي" and not own and _SHADDA not in marks:
            long = "u" if c == "و" else "i"
            if vowel_before == long:
                phones[-1] = _AR_LONG[long]               # long vowel
                continue
        if c == "ل" and 1 <= k <= 3 and not marks and k + 1 < len(letters) and _SHADDA in letters[k + 1][1] and (
                letters[k - 1][0] in "اٱ" or k == 1 and letters[0][0] == "ل"):
            continue                                      # the article before a sun letter, also after wa-, bi-, li-
        phone = _AR_CONSONANTS.get(c)
        if phone is None:
            continue
        phones += [phone, phone] if _SHADDA in marks else [phone]
        if own:
            phones.append(own)
            if tanwin:
                phones.append("n")
    return phones


def arabic_words(piece):
    """``piece`` must be vocalised already (``arabic_vowels`` on the whole text, so the model sees the sentence)."""
    words = [word for word in re.split(r"[\s\-/]+", piece) if any(is_arabic(c) for c in word)]
    spoken = []
    for k, word in enumerate(words):
        phones = arabic_word(word, k == 0, k == len(words) - 1)
        if phones:
            spoken.append([(phone, 0) for phone in phones])
    return spoken
