"""Transcripts for text-match checks (does a clip say its text?).

``soniox`` uses the project's helper ``common.soniox_transcribe`` (Soniox
stt-async-v6, an external service; the key stays in the project's key file and
is never read here). Clips it fails on, and everything with ``whisper``, are
transcribed locally with multilingual Whisper. This is a checking tool only:
nothing of it enters the TTS model.
"""

import os
from pathlib import Path
import sys

import numpy as np

WHISPER_NAMES = {"sr": "serbian", "en": "english", "fr": "french", "zh": "chinese", "de": "german", "es": "spanish",
                 "ru": "russian", "ar": "arabic"}
_ARABIC = {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي", "ё": "е"}
_CYRILLIC = dict(zip("абвгдђежзијклљмнњопрстћуфхцчџш",
                     ("a", "b", "v", "g", "d", "đ", "e", "ž", "z", "i", "j", "k", "l", "lj", "m", "n", "nj", "o", "p", "r",
                      "s", "t", "ć", "u", "f", "h", "c", "č", "dž", "š")))


def normalize(text):
    """Lower case, Cyrillic as Latin (recognisers write Serbian in either), no punctuation, Chinese characters
    apart, Arabic without vowel marks and with one spelling of alif, ya and ta marbuta."""
    import re
    text = re.sub(r"[\u064b-\u0652\u0670\u0640]", "", text)       # Arabic short-vowel marks: recognisers leave them out
    text = "".join(_ARABIC.get(char, char) for char in text.lower())
    text = "".join(_CYRILLIC.get(char, char) for char in text)
    text = re.sub(r"([\u3400-\u9fff])", r" \1 ", text)      # a Chinese character counts as a word
    return " ".join(re.sub(r"[^\w\s]|_", " ", text).split())


def character_error_rate(text, transcript):
    import jiwer
    return round(float(jiwer.cer(normalize(text) or "-", normalize(transcript) or "-")), 4)


def _soniox(paths, language, workers):
    root = os.environ.get("TTS_ROOT") or os.environ.get("B")
    code = str(Path(root) / "code") if root else None
    if code and code not in sys.path:
        sys.path.append(code)
    from common import soniox_transcribe
    from texts import to_latin
    return [None if text is None else to_latin(text) for text in soniox_transcribe([str(p) for p in paths], language, workers=workers)]


class Whisper:
    def __init__(self, model="openai/whisper-large-v3", device=None):
        import torch
        from transformers import pipeline
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.asr = pipeline("automatic-speech-recognition", model, device=device,
                            dtype=torch.float16 if str(device).startswith("cuda") else torch.float32)

    @staticmethod
    def load(path):
        import soundfile as sf
        from scipy.signal import resample_poly
        audio, rate = sf.read(path, dtype="float32")
        factor = int(np.gcd(rate, 16000))      # the model expects 16 kHz samples
        return {"raw": resample_poly(audio, 16000 // factor, rate // factor).astype(np.float32), "sampling_rate": 16000}

    def __call__(self, paths, language, batch=16):
        settings = {"language": WHISPER_NAMES[language], "task": "transcribe"}
        texts = []
        for start in range(0, len(paths), batch):
            part = [self.load(path) for path in paths[start:start + batch]]
            texts += [result["text"].strip() for result in self.asr(part, generate_kwargs=settings, batch_size=batch)]
        return texts


def transcribe(paths, language, engine="soniox", whisper=None, whisper_model="openai/whisper-large-v3", device=None, workers=4,
               fallback=True):
    """``(texts, engines)`` for audio files of one language. ``engine`` is
    ``"soniox"`` (with Whisper for the clips Soniox fails on) or ``"whisper"``.
    Pass a ``Whisper`` object to reuse a loaded model; the second value says
    which engine produced each text. ``fallback=False`` leaves the clips Soniox
    failed on (rate limit, network) as ``None`` so they can be tried again."""
    paths = list(paths)
    texts, engines = [None] * len(paths), [None] * len(paths)
    if engine == "soniox":
        try:
            texts = _soniox(paths, language, workers)
        except Exception as error:     # no key, no network, package missing: everything goes to Whisper
            print(f"soniox unavailable ({type(error).__name__}: {str(error)[:120]}); using Whisper", flush=True)
        engines = ["soniox" if text is not None else None for text in texts]
    missing = [index for index, text in enumerate(texts) if text is None]
    if missing and (fallback or engine == "whisper"):
        whisper = whisper or Whisper(whisper_model, device)
        for index, text in zip(missing, whisper([paths[i] for i in missing], language)):
            texts[index], engines[index] = text, "whisper"
    return texts, engines
