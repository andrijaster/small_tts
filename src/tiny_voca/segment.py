"""Cut paragraph-long recordings into sentence-sized clips with their text.

    python -m tiny_voca.segment --records svi_snimci.json --media mp4 --output OUT

Input: a JSON list of records ``{"id", "character", "language", "text"}`` and one
media file ``<id>.mp4`` (or ``.wav``) per record holding a whole paragraph.
Output: ``OUT/clips/<id>_<nn>.wav`` (24 kHz mono) and ``OUT/segments.jsonl`` with
``{"path", "lang", "voice", "text", "dur", "src", "t0", "t1"}`` per clip, the
format ``tiny_voca.manifest`` reads (``tiny_voca.verify`` adds ``asr``/``cer``).

How a recording is cut:

1. The text is split into units at punctuation (sentence ends, and commas and
   the like as second-choice places). Each unit is phonemized on its own.
2. The phoneme recogniser used for annotation runs over the whole recording
   and the phoneme sequence of the whole text is force-aligned to it (CTC).
   A unit the front end cannot read (digits, symbols) is aligned as a wildcard
   that may cover any stretch of speech, so it does not disturb its neighbours.
   ``--aligner`` selects another way to find the unit times: ``mms``
   (torchaudio's multilingual letter aligner) or ``whisper`` (word timestamps).
3. A place between two units is a possible cut only if the audio there has a
   real pause (silence of at least ``--min-pause`` seconds). The cut is made
   inside that silence, leaving at most ``--keep-silence`` on each side.
4. Units are joined into clips: a clip ends at a sentence end once it is
   ``--min-seconds`` long, or at a comma pause once it is ``--clause-seconds``
   long. Clips that contain an unreadable unit, are too long or too short,
   or whose first or last 30 ms are not quiet (``edge_in_speech``: the clip
   starts or ends inside speech) are dropped and counted in
   ``OUT/segments.summary.json``.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

from .align import ALIGNER_RATE, ALIGNER_STRIDE, AlignmentSettings, PhoneRecognizer, frame_energy_db, merged_labels, silence_mask, token_spans
from .config import Config
from .journal import atomic_json
from .text import LANGUAGES, PHONE_SET, UNK, NothingToPronounce, phonemize, serbian_latin

_CLOSERS = "\"'”’“„»«)]"
_SENTENCE_MARKS = ".!?…"
_CLAUSE_MARKS = ",;:"
_DASHES = ("—", "–", "-")
_ABBREVIATION = re.compile(r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|inc|ltd|co|e\.g|i\.e|a\.m|p\.m|npr|tj|itd|sl|god|br|str|tzv|dr)|\b[A-ZČĆŠŽĐ])\.$",
                           re.IGNORECASE)
# Characters neither front end reads reliably: a unit with one of them is not used.
_UNREADABLE = re.compile(r"[0-9&°%$€£@#+=/\\<>*^~|_§]")
STAR = "<star>"
STAR_LOG_PROBABILITY = float(np.log(0.2))


def decode(path, rate):
    """Mono float32 audio of a media file at ``rate`` Hz."""
    path = Path(path)
    if path.suffix == ".wav":
        import soundfile as sf
        from scipy.signal import resample_poly
        wave, source = sf.read(path, dtype="float32", always_2d=True)
        wave = wave.mean(1)
        factor = int(np.gcd(source, rate))
        return wave if source == rate else resample_poly(wave, rate // factor, source // factor).astype(np.float32)
    import av
    with av.open(str(path)) as container:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
        parts = [frame.to_ndarray()[0] for packet in container.decode(audio=0) for frame in resampler.resample(packet)]
        parts += [frame.to_ndarray()[0] for frame in resampler.resample(None)]
    return np.concatenate(parts).astype(np.float32)


def units(text):
    """Split ``text`` at punctuation. Returns dicts ``{start, end, kind}``:
    character span and what follows the unit, ``"sentence"`` or ``"clause"``."""
    result, begin = [], None
    words = list(re.finditer(r"\S+", text))
    for index, word in enumerate(words):
        if begin is None:
            begin = word.start()
        token = word.group().rstrip(_CLOSERS)
        between = text[word.end():words[index + 1].start()] if index + 1 < len(words) else "\n"
        kind = None
        if "\n" in between:
            kind = "sentence"
        elif re.fullmatch(r"\d+\.", token) and index + 1 < len(words) and not words[index + 1].group().lstrip(_CLOSERS)[:1].isupper():
            kind = None                     # a Serbian ordinal inside a sentence: "15. maja"
        elif token[-1:] in _SENTENCE_MARKS and not _ABBREVIATION.search(text[begin:word.start()] + token):
            kind = "sentence"
        elif token[-1:] in _CLAUSE_MARKS or token in _DASHES or (index + 1 < len(words) and words[index + 1].group() in _DASHES):
            kind = "clause"
        if kind:
            result.append({"start": begin, "end": word.end(), "kind": kind})
            begin = None
    return result


def emissions(log_probs, wave16, core=20 * ALIGNER_RATE, context=2 * ALIGNER_RATE):
    """Log-probabilities for a recording of any length from ``log_probs(wave, rate)``: the recogniser sees
    blocks of ``core`` samples with ``context`` on both sides, and only the
    frames of the core are kept."""
    if len(wave16) <= core + 2 * context:
        return log_probs(wave16, ALIGNER_RATE)
    parts = []
    for start in range(0, len(wave16), core):
        low, high = max(0, start - context), min(len(wave16), start + core + context)
        if high - low < 2 * ALIGNER_STRIDE:
            break
        block = log_probs(wave16[low:high], ALIGNER_RATE)
        first = (start - low) // ALIGNER_STRIDE
        last = first + core // ALIGNER_STRIDE if start + core < len(wave16) else len(block)
        parts.append(block[first:last])
    return np.concatenate(parts)


def longest_silence(silent, low, high):
    """``(start, end)`` of the longest run of silent frames inside [low, high), or None."""
    best, start = None, None
    for index in range(low, high + 1):
        quiet = index < high and silent[index]
        if quiet and start is None:
            start = index
        elif not quiet and start is not None:
            if best is None or index - start > best[1] - best[0]:
                best = (start, index)
            start = None
    return best


def text_units(text, language):
    """The units of ``text`` with their phonemes: ``(units, phones per unit)``.
    A unit the front end cannot read has the single label ``STAR``."""
    labels_of, kept = [], []
    for unit in units(text):
        body = text[unit["start"]:unit["end"]]
        if _UNREADABLE.search(body):
            symbols, readable = [STAR], False
        else:
            try:
                result = phonemize(body, language)
                symbols = [s for s in result.symbols if s in PHONE_SET or s == UNK]
                readable = not result.unknown
            except (NothingToPronounce, ValueError):
                symbols, readable = [], True
        if not symbols and kept:          # a lone dash or quote: part of the unit before it
            kept[-1]["end"], kept[-1]["kind"] = unit["end"], unit["kind"]
            continue
        if not symbols:
            continue
        kept.append({**unit, "readable": readable})
        labels_of.append(symbols)
    if not kept:
        raise ValueError("nothing to align")
    return kept, labels_of


def with_star(log_probs):
    """Add the wildcard column: a fixed probability on every frame. High enough
    to pass over speech that has no labels here, lower than the blank's in a
    pause, so the wildcard does not swallow the silence around it."""
    return np.concatenate((log_probs, np.full((len(log_probs), 1), STAR_LOG_PROBABILITY, dtype=log_probs.dtype)), axis=1)


class EspeakAligner:
    """The annotation aligner: wav2vec2 phoneme recogniser (eSpeak labels) and
    the front end's phonemes, with the Serbian candidate label sets."""
    name = "espeak"

    def __init__(self, device):
        self.recognizer = PhoneRecognizer(device)

    def bounds(self, wave16, text, kept, labels_of, language):
        """``(start, end)`` in seconds of every unit, and the mean label probability."""
        log_probs = emissions(self.recognizer.log_probs, wave16)
        flat = [symbol for symbols in labels_of for symbol in symbols]
        star = log_probs.shape[1]
        groups = [(star,) if s == STAR else self.recognizer.candidates(s, language) for s in flat]
        log_probs, labels = merged_labels(with_star(log_probs), groups)
        spans = token_spans(log_probs, labels, self.recognizer.blank)
        probability = [float(np.exp(log_probs[a:b + 1, label]).mean()) for (a, b), label, s in zip(spans, labels, flat) if s != STAR]
        stride, position, result = ALIGNER_STRIDE / ALIGNER_RATE, 0, []
        for symbols in labels_of:
            result.append((spans[position][0] * stride, (spans[position + len(symbols) - 1][1] + 1) * stride))
            position += len(symbols)
        return result, float(np.mean(probability)) if probability else 0.0


_ROMAN = str.maketrans({"č": "c", "ć": "c", "š": "s", "ž": "z", "đ": "d"})


def romanized(word):
    """Lower-case a-z and apostrophe, the alphabet of the MMS aligner."""
    return re.sub(r"[^a-z']", "", serbian_latin(word).lower().translate(_ROMAN)).strip("'")


class MmsAligner:
    """torchaudio's multilingual forced-alignment model (MMS_FA): CTC over
    romanised letters, so it needs no phonemes."""
    name = "mms"

    def __init__(self, device):
        import torch
        import torchaudio
        bundle = torchaudio.pipelines.MMS_FA
        self.torch, self.device = torch, torch.device(device)
        self.model = bundle.get_model(with_star=False).to(self.device).eval()
        self.dictionary = bundle.get_dict(star=None)
        self.blank = 0

    def log_probs(self, wave16, rate=ALIGNER_RATE):
        torch = self.torch
        with torch.inference_mode():
            emission, _ = self.model(torch.from_numpy(np.asarray(wave16, dtype=np.float32))[None].to(self.device))
            return emission[0].float().log_softmax(-1).cpu().numpy()

    def letter_spans(self, wave16, words):
        """Inclusive emission-frame spans per letter of each word (``None`` items
        in ``words`` are wildcards and get one span)."""
        log_probs = with_star(emissions(self.log_probs, wave16))
        star = log_probs.shape[1] - 1
        labels = [star if word is None else self.dictionary[letter] for word in words for letter in (word or "*")]
        spans = token_spans(log_probs, labels, self.blank)
        return spans, log_probs, labels

    def bounds(self, wave16, text, kept, labels_of, language):
        words, owner = [], []
        for index, unit in enumerate(kept):
            for word in text[unit["start"]:unit["end"]].split():
                letters = romanized(word)
                if _UNREADABLE.search(word):
                    words.append(None)
                elif letters:
                    words.append(letters)
                else:
                    continue
                owner.append(index)
        spans, log_probs, labels = self.letter_spans(wave16, words)
        probability = [float(np.exp(log_probs[a:b + 1, label]).mean()) for (a, b), label in zip(spans, labels) if label != log_probs.shape[1] - 1]
        stride, position, first, last = ALIGNER_STRIDE / ALIGNER_RATE, 0, {}, {}
        for word, index in zip(words, owner):
            count = 1 if word is None else len(word)
            first.setdefault(index, spans[position][0] * stride)
            last[index] = (spans[position + count - 1][1] + 1) * stride
            position += count
        return fill_bounds(first, last, len(kept)), float(np.mean(probability)) if probability else 0.0


def fill_bounds(first, last, count):
    """Unit bounds from the units that have times; a unit without any takes
    the gap between its neighbours."""
    result = []
    for index in range(count):
        if index in first:
            result.append((first[index], last[index]))
        else:
            before = max((last[i] for i in last if i < index), default=0.0)
            after = min((first[i] for i in first if i > index), default=before)
            result.append((before, max(after, before)))
    return result


class WhisperAligner:
    """Whisper word timestamps: the recording is transcribed freely and the
    recognised words are matched to the words of the text."""
    name = "whisper"

    def __init__(self, device, model="openai/whisper-large-v3"):
        import torch
        from transformers import pipeline
        self.asr = pipeline("automatic-speech-recognition", model, device=device,
                            dtype=torch.float16 if str(device).startswith("cuda") else torch.float32)

    def bounds(self, wave16, text, kept, labels_of, language):
        import difflib
        from .asr import normalize
        result = self.asr({"raw": np.asarray(wave16, dtype=np.float32), "sampling_rate": ALIGNER_RATE}, chunk_length_s=30,
                          return_timestamps="word", generate_kwargs={"language": {"sr": "serbian", "en": "english"}[language], "task": "transcribe"})
        heard = [(normalize(chunk["text"]), chunk["timestamp"]) for chunk in result["chunks"]]
        heard = [(word, stamp) for word, stamp in heard if word and stamp[0] is not None]
        wanted, owner = [], []
        for index, unit in enumerate(kept):
            for word in normalize(text[unit["start"]:unit["end"]]).split():
                wanted.append(word)
                owner.append(index)
        first, last, matched = {}, {}, 0
        matcher = difflib.SequenceMatcher(None, wanted, [word for word, _ in heard], autojunk=False)
        for block in matcher.get_matching_blocks():
            for offset in range(block.size):
                index, (start, end) = owner[block.a + offset], heard[block.b + offset][1]
                first.setdefault(index, start)
                last[index] = end if end is not None else start
                matched += 1
        return fill_bounds(first, last, len(kept)), matched / max(len(wanted), 1)


ALIGNERS = {"espeak": EspeakAligner, "mms": MmsAligner, "whisper": WhisperAligner}


def edge_levels(wave, level, a, b, hop, rate, window=0.03):
    """Level (dB) of the first and last 30 ms of a clip relative to the clip's
    speech level (95th percentile of its frame levels). Near 0 dB means the
    clip starts or ends inside speech."""
    speech = float(np.percentile(level[a // hop:max(b // hop, a // hop + 1)], 95))
    size = int(window * rate)
    rms = lambda part: 10 * float(np.log10(max(float(np.mean(np.square(part, dtype=np.float64))), 1e-12)))
    return round(rms(wave[a:a + size]) - speech, 1), round(rms(wave[max(a, b - size):b]) - speech, 1)


def cut_recording(aligner, wave, text, language, config, args):
    """Clips of one recording: ``(clips, score, boundaries)``. A clip is
    ``{t0, t1, text, readable, edge_start_db, edge_end_db}`` (seconds).
    ``boundaries`` lists every place between two units: its kind, the
    aligner's gap and the cut made there (or ``None`` when there is no pause)."""
    from scipy.signal import resample_poly
    kept, labels_of = text_units(text, language)
    factor = int(np.gcd(config.sample_rate, ALIGNER_RATE))
    wave16 = resample_poly(wave.astype(np.float64), ALIGNER_RATE // factor, config.sample_rate // factor)
    bounds, score = aligner.bounds(wave16, text, kept, labels_of, language)
    # Unit boundaries in acoustic frames (hop samples at the model's rate).
    per_second = config.sample_rate / config.hop
    level = frame_energy_db(wave, config.hop, AlignmentSettings.energy_window)
    silent, _ = silence_mask(level, AlignmentSettings())
    frames = len(level)
    keep = int(round(args.keep_silence * per_second))
    reach = int(round(args.search * per_second))
    # Where the recording may be cut after unit i: (end of the clip before, start of the clip after).
    cuts, boundaries = [], []
    for i in range(len(kept) - 1):
        # The pause lies between the end of this unit and the start of the next;
        # the aligner's times are given some slack on both sides.
        low = max(0, min(int(bounds[i][1] * per_second) - reach, frames))
        high = min(int(bounds[i + 1][0] * per_second) + 1 + reach, frames)
        run = longest_silence(silent, low, high)
        if run is None or (run[1] - run[0]) / per_second < args.min_pause:
            cuts.append(None)
        else:
            half = (run[1] - run[0]) // 2
            cuts.append((run[0] + min(half, keep), run[1] - min(half, keep)))
        boundaries.append({"kind": kept[i]["kind"], "end": round(bounds[i][1], 3), "next": round(bounds[i + 1][0], 3),
                           "pause": None if cuts[-1] is None else [round(run[0] / per_second, 3), round(run[1] / per_second, 3)]})
    speech = np.flatnonzero(~silent)
    begin = max(0, (int(speech[0]) if speech.size else 0) - keep)
    finish = min(frames, (int(speech[-1]) + 1 if speech.size else frames) + keep)
    clips, current, start = [], [], begin
    for i, unit in enumerate(kept):
        current.append(i)
        last = i == len(kept) - 1
        cut = (finish, None) if last else cuts[i]
        if cut is None:
            continue
        seconds = (cut[0] - start) / per_second
        if last or (unit["kind"] == "sentence" and seconds >= args.min_seconds) or seconds >= args.clause_seconds:
            a, b = start * config.hop, min(cut[0] * config.hop, len(wave))
            edges = edge_levels(wave, level, a, b, config.hop, config.sample_rate) if b > a else (0.0, 0.0)
            clips.append({"t0": a / config.sample_rate, "t1": b / config.sample_rate,
                          "text": " ".join(text[kept[current[0]]["start"]:kept[current[-1]]["end"]].split()),
                          "readable": all(kept[j]["readable"] for j in current),
                          "edge_start_db": edges[0], "edge_end_db": edges[1]})
            current, start = [], cut[1]
    return clips, score, boundaries


def drop_reason(clip, args):
    """Why a clip is not used, or ``None``."""
    length = clip["t1"] - clip["t0"]
    if not clip["readable"]:
        return "unreadable_text"
    if length > args.max_seconds:
        return "too_long"
    if length < args.shortest_seconds:
        return "too_short"
    if max(clip["edge_start_db"], clip["edge_end_db"]) > -args.edge_db:
        return "edge_in_speech"
    return None


def add_cut_arguments(parser):
    parser.add_argument("--min-seconds", type=float, default=2.0, help="A clip ends at a sentence end once it is this long")
    parser.add_argument("--clause-seconds", type=float, default=9.0, help="A longer clip also ends at a comma pause")
    parser.add_argument("--max-seconds", type=float, default=16.0, help="Longer clips are dropped")
    parser.add_argument("--shortest-seconds", type=float, default=1.0, help="Shorter clips are dropped")
    parser.add_argument("--min-pause", type=float, default=0.12, help="Silence needed to cut between two units")
    parser.add_argument("--keep-silence", type=float, default=0.15, help="Silence kept at each end of a clip")
    parser.add_argument("--search", type=float, default=0.06, help="Slack around the aligner's unit times when looking for the pause")
    parser.add_argument("--edge-db", type=float, default=25.0, help="A clip is dropped when its first or last 30 ms are less than "
                        "this many dB below its speech level (it starts or ends inside speech)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--media", type=Path, required=True, help="Directory with <id>.mp4 (or <id>.wav)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, help="Only the first N records of each voice and language (test)")
    parser.add_argument("--aligner", choices=sorted(ALIGNERS), default="espeak", help="What finds the sentence times")
    add_cut_arguments(parser)
    parser.add_argument("--peak", type=float, default=0.95, help="Recordings louder than this are scaled down as a whole")
    args = parser.parse_args()
    import soundfile as sf
    config = Config()
    records = json.loads(args.records.read_text(encoding="utf-8"))
    if args.limit:
        seen, chosen = Counter(), []
        for record in records:
            key = (record["character"], record["language"])
            seen[key] += 1
            if seen[key] <= args.limit:
                chosen.append(record)
        records = chosen
    (args.output / "clips").mkdir(parents=True, exist_ok=True)
    aligner = ALIGNERS[args.aligner](args.device)
    counts, seconds, source_seconds = Counter(), Counter(), Counter()
    rows = []
    for number, record in enumerate(records, 1):
        key = f"{record['character']}_{record['language']}"
        if record["language"] not in LANGUAGES:
            counts[key, "record_unknown_language"] += 1
            continue
        media = next((args.media / (record["id"] + suffix) for suffix in (".mp4", ".wav") if (args.media / (record["id"] + suffix)).is_file()), None)
        try:
            if media is None:
                raise ValueError("no media file")
            wave = decode(media, config.sample_rate)
            source_seconds[key] += len(wave) / config.sample_rate
            clips, probability, _ = cut_recording(aligner, wave, record[args.text_field], record["language"], config, args)
        except (ValueError, RuntimeError, OSError) as error:
            counts[key, "record_failed"] += 1
            print(json.dumps({"failed": record["id"], "reason": f"{type(error).__name__}: {error}"}), flush=True)
            continue
        loudest = float(np.abs(wave).max())
        gain = args.peak / loudest if loudest > args.peak else 1.0
        for index, clip in enumerate(clips):
            length = clip["t1"] - clip["t0"]
            reason = drop_reason(clip, args)
            counts[key, reason or "kept"] += 1
            if reason:
                continue
            path = args.output / "clips" / f"{record['id']}_{index:02d}.wav"
            a, b = int(round(clip["t0"] * config.sample_rate)), int(round(clip["t1"] * config.sample_rate))
            sf.write(path, wave[a:b] * gain, config.sample_rate, subtype="PCM_16")
            seconds[key] += length
            rows.append({"path": str(path.resolve()), "lang": record["language"], "voice": record["character"], "text": clip["text"],
                         "dur": round(length, 3), "src": record["id"], "t0": round(clip["t0"], 3), "t1": round(clip["t1"], 3),
                         "align_score": round(probability, 4),
                         "edge_start_db": clip["edge_start_db"], "edge_end_db": clip["edge_end_db"]})
        if number % 100 == 0:
            print(json.dumps({"records": number, "clips": len(rows)}), flush=True)
    temporary = args.output / "segments.jsonl.tmp"
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(args.output / "segments.jsonl")
    lengths = np.array([row["dur"] for row in rows]) if rows else np.zeros(1)
    summary = {"records": len(records), "clips": len(rows), "aligner": args.aligner,
               "clip_seconds": {str(q): round(float(np.percentile(lengths, q)), 2) for q in (0, 5, 25, 50, 75, 95, 100)},
               "conditions": {key: {"source_hours": round(source_seconds[key] / 3600, 3), "kept_hours": round(seconds[key] / 3600, 3),
                                    **{reason: count for (name, reason), count in sorted(counts.items()) if name == key}}
                              for key in sorted(source_seconds)}}
    atomic_json(args.output / "segments.summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
