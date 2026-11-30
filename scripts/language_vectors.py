"""The cloned voices in other languages, and what a language adds to a speaker embedding.

python scripts/language_vectors.py --meta META_LANGS.jsonl --voices voices.pt --annotations ANNOTATIONS/train.jsonl \
    --config config.json --output voices_langs.pt

``--meta``: clips of the voices of ``voices.pt`` in languages other than the one they were recorded in
(synthesised by a multilingual cloning system). Their speaker embeddings give every voice one centre per language: what the speaker
embedding of that voice is when it speaks that language. With them the voice loss of ``train.py --voice-swap`` can
compare a sentence with the same voice in the same language.

For the languages without such clips the comparison is with the voice in its own language, and the part of the
embedding that follows the language is taken out of both sides first. That part is measured here: the mean shift
of a voice's embedding from English to each language (from ``--meta`` where there are clips, from the table voices
of ``--annotations`` for every language), then the main directions in which single voices differ from that mean.

Written: ``voices`` (names, as in voices.pt), ``languages``, ``centroid`` [V, L, D] (unit length, zeros where a
voice has fewer than ``--minimum`` clips in a language), ``nuisance`` [K, D] (orthonormal rows; the first rows are
the mean shifts of the languages), ``shifts`` (how many rows are mean shifts), ``report``.
"""
import argparse
import collections
import json
from pathlib import Path

import soundfile as sf
import torch
from torch.nn.functional import normalize

from tiny_voca.config import Config
from tiny_voca.text import LANGUAGES, language_of, voice_of
from tiny_voca.voice import SecondVoiceEncoder, VoiceEncoder

parser = argparse.ArgumentParser()
parser.add_argument("--meta", nargs="+", type=Path, required=True)
parser.add_argument("--voices", type=Path, required=True)
parser.add_argument("--annotations", type=Path, required=True, help="train.jsonl with the table voices in every language")
parser.add_argument("--config", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--device", default="cuda")
parser.add_argument("--batch", type=int, default=64)
parser.add_argument("--seconds", type=float, default=12.0)
parser.add_argument("--shortest", type=float, default=1.0, help="Shorter clips carry too little of a voice")
parser.add_argument("--minimum", type=int, default=5, help="Clips a voice needs in a language to get a centre there")
parser.add_argument("--table-clips", type=int, default=300, help="Recordings per condition of a table voice")
parser.add_argument("--directions", type=int, default=32, help="Directions kept beyond the mean shifts")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--judge", choices=("wavlm", "ecapa"), default="wavlm", help="ecapa: the second speaker network "
                    "(voice.SecondVoiceLoss); then --meta must hold the clips of the home language too")
parser.add_argument("--judge-model", type=Path, help="Folder with the files of the second speaker network")
parser.add_argument("--clips-per-voice", type=int, default=0, help="At most this many clips per voice and language (0: all)")
args = parser.parse_args()
config = Config.from_dict(json.loads(args.config.read_text()))
encoder = VoiceEncoder(args.device) if args.judge == "wavlm" else SecondVoiceEncoder(args.judge_model, args.device)
book = torch.load(args.voices, map_location="cpu", weights_only=True)
names, vectors, owner, real = book["voices"], book["vectors"].float(), book["owner"].long(), book["reference"].bool()
index = {name: number for number, name in enumerate(names)}
clone = book["ids"][0].split("_", 2)[0]                             # ids of clips: <voice name>_<language>_<voice>x<clip>
home = collections.Counter(identifier.split("_", 2)[1] for identifier, r in zip(book["ids"], real.tolist()) if not r).most_common(1)[0][0]
V, D, L = len(names), encoder.size, len(LANGUAGES)


def embed(loaded, rate):
    """Embeddings of recordings of different length: batches of nearly equal length, each cut to its shortest."""
    result = torch.zeros(len(loaded), D)
    order = sorted(range(len(loaded)), key=lambda k: len(loaded[k]))
    for start in range(0, len(order), args.batch):
        chosen = order[start:start + args.batch]
        size = min(len(loaded[chosen[0]]), int(args.seconds * rate))
        result[chosen] = encoder.embed(torch.stack([torch.as_tensor(loaded[k][:size]) for k in chosen]), rate).cpu().float()
    return result


# 1. The cloned voices in the other languages.
listed = collections.defaultdict(list)      # (voice, language) -> paths
for path in args.meta:
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        if d["voice"] in index and d["lang"] in LANGUAGES and d["dur"] >= args.shortest and (d["lang"] != home or args.judge != "wavlm"):
            listed[(index[d["voice"]], LANGUAGES.index(d["lang"]))].append(d["path"])
picker = __import__("random").Random(args.seed)
clips = collections.defaultdict(list)       # rate -> (voice, language, path)
for (voice, language), paths in sorted(listed.items()):
    for path in (picker.sample(paths, args.clips_per_voice) if 0 < args.clips_per_voice < len(paths) else paths):
        clips[sf.info(path).samplerate].append((voice, language, path))
total, count = torch.zeros(V, L, D), torch.zeros(V, L)
kept = []                                   # (voice, language, vector) of single clips, for the report
for rate, items in clips.items():
    for start in range(0, len(items), 4096):
        part = items[start:start + 4096]
        loaded = [sf.read(path, dtype="float32")[0] for _, _, path in part]
        found = embed([wave if wave.ndim == 1 else wave.mean(1) for wave in loaded], rate)
        for (voice, language, _), vector in zip(part, found):
            total[voice, language] += vector
            count[voice, language] += 1
        kept.append((torch.tensor([item[0] for item in part]), torch.tensor([item[1] for item in part]), found))
        print(f"{rate} Hz: {start + len(part)}/{len(items)}", flush=True)
own = ~real
if args.judge == "wavlm":                   # the home language: the embeddings the voices already have
    total[:, LANGUAGES.index(home)] = torch.zeros(V, D).index_add_(0, owner[own], vectors[own])
    count[:, LANGUAGES.index(home)] = torch.zeros(V).index_add_(0, owner[own], torch.ones(int(own.sum())))
mean = total / count.clamp_min(1)[..., None]                    # not unit length: the mean of unit vectors
has = count >= args.minimum
centroid = normalize(mean, dim=-1) * has[..., None]
H = LANGUAGES.index(home)

# 2. The table voices in every language.
rows = collections.defaultdict(list)
metadata = json.loads((args.annotations.parent / "annotations.json").read_text())
for line in open(args.annotations, encoding="utf-8"):
    row = json.loads(line)
    if voice_of(row["speaker"]) != clone and row["frames"] * config.hop >= 3 * config.sample_rate:
        rows[row["speaker"]].append(row["path"])
table = {}                                  # condition -> vectors of its recordings
for condition, paths in sorted(rows.items()):
    chosen = paths[::max(len(paths) // args.table_clips, 1)][:args.table_clips]
    loaded = [torch.load(Path(metadata["acoustic_root"]) / path, map_location="cpu", weights_only=True)["wave"].float() for path in chosen]
    table[condition] = embed(loaded, config.sample_rate)
    print("table", condition, len(chosen), flush=True)
table_voices = sorted({voice_of(name) for name in table})
table_mean = {name: value.mean(0) for name, value in table.items()}

# 3. The mean shift of every language from the home language, and the report.
report = {"home": home, "voices": V, "voices_with_centre": {LANGUAGES[k]: int(has[:, k].sum()) for k in range(L) if int(has[:, k].sum())}}
generator = torch.Generator().manual_seed(args.seed)
both = {k: (has[:, k] & has[:, H]).nonzero()[:, 0] for k in range(L) if k != H and int((has[:, k] & has[:, H]).sum()) >= 40}
half = {k: voices[torch.randperm(len(voices), generator=generator)] for k, voices in both.items()}
fit = {k: voices[:len(voices) // 2] for k, voices in half.items()}       # the directions are measured on these voices
test = {k: voices[len(voices) // 2:] for k, voices in half.items()}      # and tried on these
shift_clone = {k: (mean[both[k], k] - mean[both[k], H]).mean(0) for k in both}
shift_fit = {k: (mean[fit[k], k] - mean[fit[k], H]).mean(0) for k in both}
shift_table = {}
for k, language in enumerate(LANGUAGES):
    pairs = [(table_mean[f"{voice}_{language}"], table_mean[f"{voice}_{home}"]) for voice in table_voices
             if f"{voice}_{language}" in table_mean and f"{voice}_{home}" in table_mean]
    if k != H and pairs:
        shift_table[k] = torch.stack([a - b for a, b in pairs]).mean(0)
cosine = lambda a, b: round(float(torch.nn.functional.cosine_similarity(a, b, dim=0)), 4)
report["shift_length"] = {"cloned": {LANGUAGES[k]: round(float(v.norm()), 4) for k, v in shift_clone.items()},
                          "table": {LANGUAGES[k]: round(float(v.norm()), 4) for k, v in shift_table.items()}}
report["shift_cloned_vs_table"] = {LANGUAGES[k]: cosine(shift_clone[k], shift_table[k]) for k in shift_clone if k in shift_table}
if len(table_voices) == 2:
    a, b = table_voices
    report["shift_table_one_voice_vs_other"] = {language: cosine(table_mean[f"{a}_{language}"] - table_mean[f"{a}_{home}"],
                                                                 table_mean[f"{b}_{language}"] - table_mean[f"{b}_{home}"])
                                                for language in LANGUAGES if language != home and f"{a}_{language}" in table_mean and f"{b}_{language}" in table_mean}
names_of = lambda shifts: {LANGUAGES[i]: {LANGUAGES[j]: cosine(shifts[i], shifts[j]) for j in shifts if j > i} for i in shifts}
report["shift_between_languages_table"] = names_of(shift_table)


def basis(vectors_, start=None):
    """Orthonormal rows spanning ``vectors_`` in their order (after the rows of ``start``)."""
    rows_ = [] if start is None else list(start)
    for vector in vectors_:
        for row in rows_:
            vector = vector - (vector @ row) * row
        if float(vector.norm()) > 1e-6:
            rows_.append(vector / vector.norm())
    return torch.stack(rows_) if rows_ else torch.zeros(0, D)


def strip(x, rows_):
    return normalize(x - (x @ rows_.T) @ rows_, dim=-1) if len(rows_) else normalize(x, dim=-1)


def directions(voices_by_language, shifts, start, number):
    """Main directions in which single voices differ from the mean shift of their language."""
    rest = torch.cat([mean[voices, k] - mean[voices, H] - shifts[k] for k, voices in voices_by_language.items()])
    rest = rest - (rest @ start.T) @ start
    return torch.linalg.svd(rest, full_matrices=False)[2][:number]


def identify(k, voices, rows_):
    """Held-out voices: single clips in language ``k`` against the voices' centres in the home language."""
    centres = strip(mean[voices, H], rows_)
    place = {int(voice): number for number, voice in enumerate(voices)}
    own, other, right, clips_ = 0.0, 0.0, 0, 0
    for voice_ids, languages, found in kept:
        chosen = [n for n in range(len(voice_ids)) if int(languages[n]) == k and int(voice_ids[n]) in place]
        if not chosen:
            continue
        scores = strip(found[chosen], rows_) @ centres.T
        target = torch.tensor([place[int(voice_ids[n])] for n in chosen])
        own += float(scores.gather(1, target[:, None]).sum())
        other += float(scores.sum() - scores.gather(1, target[:, None]).sum())
        right += int((scores.argmax(1) == target).sum())
        clips_ += len(chosen)
    return {"clips": clips_, "to_own": round(own / clips_, 4), "to_other": round(other / (clips_ * (len(voices) - 1)), 4), "nearest_is_own": round(right / clips_, 4)}


# How much of the gap between languages the directions close, on voices they were not measured on.
if both:
    table_only = basis([shift_table[k] for k in sorted(shift_table)])
    fitted = basis([shift_fit[k] for k in sorted(shift_fit)])
    report["held_out"] = {}
    for k in both:
        entry = {"nothing": identify(k, test[k], torch.zeros(0, D)), "shifts_of_table_voices": identify(k, test[k], table_only),
                 "shifts_of_cloned_voices": identify(k, test[k], fitted)}
        for number in (4, 8, 16, 32, 64):
            entry[f"shifts+{number}"] = identify(k, test[k], torch.cat([fitted, directions(fit, shift_fit, fitted, number)]))
        report["held_out"][LANGUAGES[k]] = entry
        print("HELD_OUT", LANGUAGES[k], json.dumps(entry), flush=True)
    # Same voice in the same language, for scale: single clips of the home language against the centre of the rest.
    if args.judge == "wavlm":
        scale = (normalize(vectors[own], dim=-1) * normalize(mean[owner[own], H], dim=-1)).sum(-1).mean()
        report["home_clip_to_own_centre"] = round(float(scale), 4)
# The table voices: recordings in one language against the same voice and the other voice in the home language.
report["table"] = {}
for name, found in table.items():
    voice, language = voice_of(name), language_of(name)
    entry = {}
    for label, rows_ in (("nothing", torch.zeros(0, D)), ("shifts_of_cloned_voices", basis([shift_clone[k] for k in sorted(shift_clone)])),
                         ("shifts_of_other_table_voice", basis([table_mean[f"{o}_{language}"] - table_mean[f"{o}_{home}"] for o in table_voices
                                                                if o != voice and language != home and f"{o}_{language}" in table_mean]))):
        entry[label] = {other: round(float((strip(found, rows_) @ strip(table_mean[f"{other}_{home}"], rows_)).mean()), 4) for other in table_voices}
    report["table"][name] = entry
    print("TABLE", name, json.dumps(entry), flush=True)

# 4. What training uses: mean shifts first (cloned voices where there are clips, table voices elsewhere), then the
# main directions of single voices.
final = {**shift_table, **shift_clone}
shifts = basis([final[k] for k in sorted(final)])
extra = directions(both, shift_clone, shifts, args.directions) if both else torch.zeros(0, D)
nuisance = basis(list(extra), shifts)
report.update(shifts=len(shifts), directions=len(nuisance), shift_source={LANGUAGES[k]: "cloned" if k in shift_clone else "table" for k in sorted(final)})
report["judge"] = args.judge
torch.save({"voices": names, "languages": list(LANGUAGES), "home": home, "centroid": centroid.half(), "count": count.short(),
            "nuisance": nuisance, "shifts": len(shifts), "report": report}, args.output)
print("LANGUAGE_VECTORS", json.dumps(report, ensure_ascii=False), flush=True)
