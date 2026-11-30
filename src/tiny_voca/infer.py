import argparse
import os
from pathlib import Path
import re
import torch
from .config import CHECKPOINT_FORMAT, Config
from .model import Stream, TinyVoca, UtteranceTooLong
from .text import (EOS, FRONTEND_VARIABLE, FRONTENDS, LANGUAGE_MARGIN, LANGUAGES, PHONE_IDS, SP, SYMBOL_TO_ID, NothingToPronounce, detect_language,
                   guess_language,
                   frontend_fingerprint, is_chinese, language_of, phonemize, set_frontend, voice_of)

# The loudest sample of the audio that ``speak_text`` and the command return.
PEAK = 0.99
# Said when no sentence of a text could be read. The browser demo says the same.
ENGLISH_ONLY = "this model only reads Serbian and English"
LANGUAGE_WAIT = 3     # words live synthesis waits beyond its first chunk when the language is unsure
CLONE = "klon"      # voice name of the conditions a cloned voice speaks through (klon_sr, klon_en, ...)
AUTO = "auto"       # as the language argument: detect the language of each sentence
_SPACE = re.compile("[\\s" + chr(0xFEFF) + "]+")    # JavaScript's \s, which the demo uses, takes U+FEFF too
_SENTENCE_END = re.compile(r"""(?:(?<=[.!?…])|(?<=[.!?…]["')\]]))\s+(?=["'(\[]?[A-ZČĆŠŽĐА-ЯÀ-Þ0-9\u3400-\u9fff])""")
_NOT_AN_END = re.compile(r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|inc|ltd|co|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$",
                         re.IGNORECASE)      # Unicode word boundary: "bientôt." and "pišu." do end a sentence
_CJK_MARKS = {"。": ".", "！": "!", "？": "?", "，": ",", "；": ";", "：": ":", "、": ","}
_CJK_MARK = re.compile("[。！？，；：、]")
_CLAUSE_END = re.compile(r"(?<=[,;:—])\s+")
_TEXT_END = re.compile("[\\s" + chr(0xFEFF) + "]+$")
_CLOSING = "\"'”’)]»"                               # these may stand after the last mark: She said "go!"


def load_model(path, device="cpu", check_frontend=True):
    """``check_frontend=False`` lets a checkpoint speak tokens of the other
    front end (same inventory, slightly different conventions): for listening
    tests of the new phonemizer before the model is retrained on it."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != CHECKPOINT_FORMAT:
        raise ValueError("unsupported checkpoint format: byte-token checkpoints (format 2-3) cannot be used with this code")
    if check_frontend and state["frontend"]["fingerprint"] != frontend_fingerprint():
        raise ValueError("checkpoint was trained with a different phoneme inventory/front end")
    model = TinyVoca(Config.from_dict(state["config"]))
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def match_frontend(path):
    """Select the front end the checkpoint was trained with."""
    wanted = torch.load(path, map_location="cpu", weights_only=True)["frontend"]["fingerprint"]
    for name in FRONTENDS:
        set_frontend(name)
        try:
            if frontend_fingerprint() == wanted:
                return name
        except ImportError:
            continue
    set_frontend(FRONTENDS[0])
    return None


def sentences(text):
    """The sentences of ``text``, without a break after a title or an initial
    or inside a number. The browser demo splits the same way
    (``web/public/worker.js``); keep the two alike."""
    parts, current = [], ""
    text = _CJK_MARK.sub(lambda m: _CJK_MARKS[m[0]] + " ", text)     # Chinese is written without spaces
    for piece in _SENTENCE_END.split(_SPACE.sub(" ", text).strip()):
        current = f"{current} {piece}" if current else piece
        if not _NOT_AN_END.search(current):
            parts.append(current)
            current = ""
    if current:
        parts.append(current)
    return [part for part in parts if any(char.isalnum() for char in part)]


def finished(text):
    """``text`` with a full stop added when it ends without a mark. Before a
    final mark the voice lengthens the last syllable and lets the sound fall;
    without one the audio breaks off. A face or another sign after the last
    word is no mark ("see you :)"), a comma or a colon is one. The browser
    demo does the same (``web/public/worker.js``); keep the two alike."""
    body = _TEXT_END.sub("", text)
    if not body:
        return text
    last = _SPACE.split(body)[-1]
    if any(char.isalnum() for char in last):
        marked = last.rstrip(_CLOSING)[-1:] in tuple(".!?…,;:")
    else:
        marked = any(char in ".!?…" for char in last) or last in (",", ";", ":")
    return text if marked else body + "."


def shorter(text):
    """``text`` in smaller pieces: cut after commas and the like if it has
    any, else in two between words. ``[]`` for a single word."""
    pieces = _CLAUSE_END.split(text)
    if len(pieces) > 1:
        return pieces
    words = text.split(" ")
    if len(words) < 2:
        return []
    half = (len(words) + 1) // 2
    return [" ".join(words[:half]), " ".join(words[half:])]


def limit_peak(wave, peak=PEAK):
    """``wave`` scaled down as a whole when its loudest sample is above
    ``peak``; quieter audio is returned as it is. The model sometimes peaks
    above 1.0, and that clips when the audio is saved as 16-bit samples."""
    loudest = float(wave.abs().max()) if wave.numel() else 0.0
    return wave * (peak / loudest) if loudest > peak else wave


def _voice(model, phones, voice, speed, pitch_shift, seed, pitch_range, clone=None):
    """Phonemes -> (float waveform tensor, details): one call of the model."""
    device = next(model.parameters()).device
    tokens = torch.tensor([phones.ids], device=device)
    stress = torch.tensor([phones.stress], device=device)
    speaker = torch.tensor([model.config.speakers.index(voice)], device=device)
    audio, lengths, details = model.synthesize(tokens, stress, torch.tensor([len(phones)], device=device), speaker, speed, pitch_shift, seed, pitch_range,
                                               voice=None if clone is None else torch.as_tensor(clone, dtype=torch.float32, device=device).reshape(1, -1))
    if not torch.isfinite(audio).all():
        raise RuntimeError("model produced non-finite audio")
    return audio[0, :int(lengths[0])].cpu(), details


class TextStream:
    """Speech for text that arrives in pieces, such as the output of a language model.

        speech = TextStream(model, "anna")
        for piece in llm_output:
            for wave in speech.feed(piece):     # float waveform tensors, playable at once
                play(wave)
        for wave in speech.close():
            play(wave)

    Words are spoken ``words`` at a time, as soon as the beginning of the word
    after them has arrived (so the marks that follow a word are known when it is
    spoken). A sentence is closed when the next one begins, or by ``close``.
    Needs a streaming model (``chunk_words`` > 0). ``lang="auto"`` decides the
    language of a sentence from the words that are there when its first chunk is
    spoken; give the language when it is known. The audio is the model's output
    as it is (scaling by the peak would need the whole text first)."""

    def __init__(self, model, voice, lang=AUTO, words=None, speed=1.0, pitch_shift=0.0, seed=0, clone=None):
        self.clone = clone          # speaker embedding of a reference recording (voice.VoiceEncoder): a cloned voice
        if clone is not None:
            voice = CLONE
        if voice in model.config.speakers:
            voice, lang = voice_of(voice), language_of(voice)
        if voice not in {voice_of(name) for name in model.config.speakers}:
            raise ValueError(f"unknown voice {voice!r}")
        self.model, self.voice, self.lang, self.speed, self.pitch_shift, self.seed = model, voice, lang, speed, pitch_shift, seed
        self.words = words or model.config.chunk_words
        self.buffer, self.sentence, self.previous = "", 0, None      # previous: the language of the sentence before
        self._reset()

    def _reset(self):
        self.stream, self.language, self.sent, self.units = None, None, 0, 0

    @staticmethod
    def _units(text):
        """Words; Chinese is written without spaces, so two characters count as one."""
        return len(text.split()) + sum(is_chinese(char) for char in text) // 2

    def _tokens(self, text):
        if self.language is None:
            self.language = self.previous = detect_language(text, self.previous) if self.lang == AUTO else self.lang
        return phonemize(text, self.language)

    def _speak(self, ids, stress, last):
        """The tokens after those already spoken, ``words`` words per chunk."""
        if self.stream is None:
            speaker = self.model.config.speakers.index(f"{self.voice}_{self.language}")
            self.stream = Stream(self.model, speaker, self.speed, self.pitch_shift, self.seed + self.sentence, voice=self.clone)
        cuts, word = [self.sent], 0
        for i in range(self.sent, len(ids)):
            if ids[i] in PHONE_IDS and ids[i - 1] not in PHONE_IDS:
                word += 1
                if word > 1 and (word - 1) % self.words == 0:
                    cuts.append(i)
        cuts.append(len(ids))
        self.sent = len(ids)
        for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
            wave = self.stream.feed(ids[a:b], stress[a:b], last and k == len(cuts) - 2)
            if len(wave):
                yield wave

    def _finish(self, text):
        """The rest of a sentence that is known to its end."""
        try:
            phones = self._tokens(finished(text))
        except NothingToPronounce:
            phones = None
        if phones is not None and len(phones) > self.sent:
            yield from self._speak(list(phones.ids), list(phones.stress), True)
        elif self.stream is not None:
            wave = self.stream.feed([SYMBOL_TO_ID[EOS]], [0], True)
            if len(wave):
                yield wave
        self._reset()
        self.sentence += 1

    def feed(self, text):
        self.buffer = _SPACE.sub(" ", self.buffer + _CJK_MARK.sub(lambda m: _CJK_MARKS[m[0]] + " ", text)).lstrip()
        while True:      # sentences that are complete: the next one has begun
            end = next((m for m in _SENTENCE_END.finditer(self.buffer) if not _NOT_AN_END.search(self.buffer[:m.start()])), None)
            if end is None:
                break
            sentence, self.buffer = self.buffer[:end.start()], self.buffer[end.end():]
            yield from self._finish(sentence)
        # The words of the open sentence that are complete and followed by the beginning of another word.
        body = self.buffer.rstrip()
        cut = body.rfind(" ")
        if cut < 0 or not body[cut + 1].isalnum() or self._units(body[:cut]) - self.units < self.words:
            return
        if self.language is None and self.lang == AUTO and self._units(body[:cut]) < self.words + LANGUAGE_WAIT:
            if guess_language(body[:cut], self.previous)[1] < LANGUAGE_MARGIN:
                return      # these words could be of two languages: one more word first
        try:
            phones = self._tokens(body[:cut])
        except NothingToPronounce:
            return
        ids, stress = list(phones.ids[:-1]), list(phones.stress[:-1])
        if ids[-1] in PHONE_IDS:        # the pause between this word and the next
            ids.append(SYMBOL_TO_ID[SP])
            stress.append(0)
        if len(ids) - self.sent < 2 or len(ids) > self.model.config.max_tokens:
            return
        self.units = self._units(body[:cut])
        yield from self._speak(ids, stress, False)

    def close(self):
        """Speak what is left. The object can be fed again afterwards."""
        rest, self.buffer = self.buffer.strip(), ""
        if rest or self.stream is not None:
            yield from self._finish(rest or ".")


def speak(model, text, voice, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0):
    """One utterance: text -> (float waveform tensor, phonemized text, details).
    Same front end as training. The audio is the model's output as it is and
    can peak above 1.0 (see ``limit_peak``). ``speak_text`` reads text of any
    length."""
    phones = phonemize(text, language_of(voice))
    if len(phones) > model.config.max_tokens:
        raise ValueError("text is too long for one utterance; speak_text splits it into sentences")
    wave, details = _voice(model, phones, voice, speed, pitch_shift, seed, pitch_range)
    return wave, phones, details


def speak_text(model, text, voice, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, peak=PEAK, lang=AUTO, clone=None):
    """Text of any length -> (float waveform tensor, phonemized utterances).

    ``voice`` is a voice name (``"anna"``, ``"karl"``) and ``lang`` the
    language, ``"sr"`` or ``"en"``; with ``"auto"`` the language of each
    sentence is detected from its words and letters. ``voice`` may also be a
    whole condition name such as ``"anna_sr"``, which fixes the language.

    The text is read sentence by sentence and the audio is joined. A text that
    ends without a mark gets a full stop (``finished``). A sentence
    too long for one call of the model (``max_tokens`` phonemes or
    ``max_frames`` frames) is cut after commas, then between words. A sentence
    with nothing to pronounce (another script, a face, signs only) is skipped;
    when no sentence could be read, ``NothingToPronounce`` says so. The audio
    is scaled down as a whole when it peaks above ``peak``, so that it can be
    saved as 16-bit samples without clipping; ``peak=None`` returns the
    model's output as it is."""
    limit = model.config.max_tokens - 12
    waves, spoken = [], []

    speakers = model.config.speakers
    if clone is not None:
        voice = CLONE       # ``clone``: the speaker embedding of a reference recording
    if voice in speakers:
        voice, lang = voice_of(voice), language_of(voice)
    if voice not in {voice_of(name) for name in speakers}:
        raise ValueError(f"unknown voice {voice!r}; this model has {sorted({voice_of(name) for name in speakers})}")

    def read(piece, language):
        try:
            phones = phonemize(piece, language)
        except NothingToPronounce:
            return
        if len(phones) <= limit:
            try:
                wave, _ = _voice(model, phones, f"{voice}_{language}", speed, pitch_shift, seed + len(waves), pitch_range, clone)
            except UtteranceTooLong:
                pass
            else:
                waves.append(wave)
                spoken.append(phones)
                return
        pieces = shorter(piece)
        if not pieces:
            raise ValueError(f"one word is too long to speak: {piece[:40]!r}")
        for part in pieces:
            read(part, language)

    language = None
    for sentence in sentences(finished(text)):
        language = detect_language(sentence, language) if lang == AUTO else lang
        read(sentence, language)
    if not waves:
        raise NothingToPronounce(f"nothing in the text could be read: {ENGLISH_ONLY}")
    wave = torch.cat(waves)
    return (wave if peak is None else limit_peak(wave, peak)), spoken


def main():
    parser = argparse.ArgumentParser(description="Generate Serbian or English speech in one of the model's voices from a "
                                     "trained bilingual tiny-voca inference checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Text of any length; it is read sentence by sentence")
    source.add_argument("--text-file", type=Path, help="Read the text from a file (UTF-8)")
    parser.add_argument("--voice", help="Voice name, e.g. anna or karl (default: the model's first voice)")
    parser.add_argument("--clone", type=Path, nargs="+", help="Speak in the voice of these recordings (a few seconds of one speaker; "
                        "the model must have been trained for cloning)")
    parser.add_argument("--lang", choices=(*LANGUAGES, AUTO), default=AUTO,
                        help="Language of the text; auto detects it sentence by sentence")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--pitch-shift", type=float, default=0, help="Added to log F0 (0.058 is about one semitone)")
    parser.add_argument("--pitch-range", type=float, default=1, help="Scale pitch movement around the utterance mean (1 = as predicted)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stream", action="store_true", help="Feed the text word by word, as a language model would give it, to a "
                        "streaming model (chunk_words > 0) and report the time to the first audio; the file holds the joined pieces")
    parser.add_argument("--words", type=int, help="With --stream: words per chunk (default: the model's chunk_words)")
    parser.add_argument("--threads", type=int, help="CPU threads")
    parser.add_argument("--frontend", choices=FRONTENDS, help="Phonemizer (default: TINY_VOCA_FRONTEND, else the one the checkpoint was trained with)")
    parser.add_argument("--allow-frontend-mismatch", action="store_true",
                        help="Speak although the checkpoint was trained on the other front end's tokens")
    args = parser.parse_args()
    import soundfile as sf
    if args.frontend:
        set_frontend(args.frontend)
    elif FRONTEND_VARIABLE not in os.environ:
        match_frontend(args.checkpoint)
    model = load_model(args.checkpoint, args.device, check_frontend=not args.allow_frontend_mismatch)
    text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
    if args.threads:
        torch.set_num_threads(args.threads)
    clone = None
    if args.clone:
        from .voice import VoiceEncoder
        clone = VoiceEncoder(args.device).reference(args.clone)
    if args.stream:
        import time
        voice = args.voice or voice_of(model.config.speakers[0])
        warm = TextStream(model, voice, "sr")       # the first call of every operator is slow: not the model's latency
        list(warm.feed("Ovo je samo proba pre merenja.")), list(warm.close())
        speech = TextStream(model, voice, args.lang, args.words, args.speed, args.pitch_shift, clone=clone)
        pieces, first, given, spent = [], None, 0, 0.0
        for number, word in enumerate(re.findall(r"\S+\s*", text) + [None]):
            began = time.perf_counter()
            new = list(speech.feed(word) if word is not None else speech.close())
            spent += time.perf_counter() - began
            if new and first is None:
                first, given = spent, number + 1
            pieces += new
        if not pieces:
            parser.exit(1, f"{ENGLISH_ONLY}. Nothing in the text could be read, so no file was written.\n")
        wave = limit_peak(torch.cat(pieces))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        sf.write(args.output, wave.numpy(), model.config.sample_rate, subtype="FLOAT")
        seconds = len(wave) / model.config.sample_rate
        print(f"Saved {seconds:.2f}s in {len(pieces)} pieces; first audio ({1000 * len(pieces[0]) / model.config.sample_rate:.0f} ms of it) "
              f"when {given} words had arrived, {1000 * first:.0f} ms of computing; all computing took {spent / seconds:.3f} of the "
              f"audio's length ({args.device}, {torch.get_num_threads()} threads)")
        return
    try:
        raw, spoken = speak_text(model, text, args.voice or voice_of(model.config.speakers[0]), args.speed, args.pitch_shift,
                                 pitch_range=args.pitch_range, peak=None, lang=args.lang, clone=clone)
    except NothingToPronounce:
        parser.exit(1, f"{ENGLISH_ONLY}. Nothing in the text could be read, so no file was written.\n")
    wave = limit_peak(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Float samples, never above PEAK: a later conversion to 16-bit does not clip.
    sf.write(args.output, wave.numpy(), model.config.sample_rate, subtype="FLOAT")
    for phones in spoken:
        print(" ".join(phones.symbols))
    loudest = float(raw.abs().max())
    scaled = f", scaled down to {PEAK}" if wave is not raw else ""
    print(f"Saved {len(wave)/model.config.sample_rate:.2f}s in {len(spoken)} utterance{'s' if len(spoken) != 1 else ''}; peak={loudest:.4f}{scaled}")


if __name__ == "__main__":
    main()
