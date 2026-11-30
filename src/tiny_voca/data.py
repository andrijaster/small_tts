"""Training data: acoustic feature files joined with the annotation layer.

Tokens, stress and durations come ONLY from an annotation manifest written by
``tiny_voca.annotate``. The ``tokens`` tensor inside a feature file is a stale
byte encoding from the old front end and is never read here.
"""

import hashlib
import json
from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence

from .text import PHONE_IDS, SYMBOL_TO_ID, VOWELS, frontend_fingerprint

VOWEL_IDS = frozenset(SYMBOL_TO_ID[v] for v in VOWELS)


def continuous_pitch(pitch, voiced, default=0.0, window=5, tolerance=0.45):
    """Clean a pitch track and make it continuous.

    ``pitch`` is log(F0/reference) on voiced frames. Values further than
    ``tolerance`` (about 0.65 octave) from the local median are tracker errors
    (octave jumps); they stay voiced but their value is not trusted. Untrusted
    and unvoiced frames are filled by linear interpolation so the oscillator and
    the pitch predictor see one smooth curve. Returns ``(curve, trusted)``.
    """
    voiced = voiced > 0.5
    trusted = voiced.clone()
    if int(voiced.sum()) >= 3:
        values = pitch[voiced]
        padded = torch.nn.functional.pad(values[None, None], (window // 2, window // 2), mode="replicate")[0, 0]
        median = padded.unfold(0, window, 1).median(dim=1).values
        trusted[voiced.nonzero().squeeze(1)[(values - median).abs() > tolerance]] = False
    index = trusted.nonzero().squeeze(1)
    if index.numel() == 0:
        return torch.full_like(pitch, default), trusted.float()
    position = torch.arange(pitch.numel())
    right = torch.searchsorted(index, position).clamp(max=index.numel() - 1)
    left = (torch.searchsorted(index, position, right=True) - 1).clamp(min=0)
    a, b = index[left], index[right]
    span = (b - a).clamp(min=1).float()
    weight = ((position - a).float() / span).clamp(0, 1)
    curve = pitch[a] * (1 - weight) + pitch[b] * weight
    return curve, trusted.float()


class AnnotatedDataset:
    def __init__(self, manifest, config, acoustic_root=None, cache=True, voiced_vowels=False, silent_pauses=False, edge_frames=None, pitch_outliers=0.0):
        self.manifest = Path(manifest)
        metadata_path = self.manifest.parent / "annotations.json"
        if not metadata_path.exists():
            raise ValueError("not an annotation manifest (legacy byte-token manifests are stale): run tiny_voca.annotate")
        metadata = json.loads(metadata_path.read_text())
        if not metadata.get("complete"):
            raise ValueError("annotation run is incomplete; finish it with --resume before training")
        self.annotation = metadata["fingerprint"]
        self.root = Path(acoustic_root or metadata["acoustic_root"])
        self.fingerprint = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        # Physical LF-delimited records: Unicode separators inside text are data.
        self.rows = [json.loads(line) for line in self.manifest.read_text(encoding="utf-8").split("\n") if line.strip()]
        self.config = config
        if not self.rows:
            raise ValueError("empty dataset")
        frontend = frontend_fingerprint()
        for row in self.rows:
            if "durations" not in row or row.get("frontend") != frontend:
                raise ValueError("tokens were produced by a different front end; re-run annotation")
            if row.get("acoustic") != config.acoustic_fingerprint:
                raise ValueError("acoustic feature settings differ from this configuration")
            if row.get("annotation") != self.annotation:
                raise ValueError("manifest rows come from a different annotation run")
            if len(row["tokens"]) != len(row["durations"]) or len(row["tokens"]) != len(row["stress"]):
                raise ValueError(f"token/duration length mismatch: {row['id']}")
            if sum(row["durations"]) != row["frames"] or min(row["durations"]) < 0:
                raise ValueError(f"durations do not cover the frames exactly: {row['id']}")
            if any(d < 1 for t, d in zip(row["tokens"], row["durations"]) if t in PHONE_IDS):
                raise ValueError(f"phoneme without frames: {row['id']}")
            if not 0 < len(row["tokens"]) <= config.max_tokens or not 0 < row["frames"] <= config.max_frames:
                raise ValueError(f"utterance exceeds model limits: {row['id']}")
            if max(row["tokens"]) >= config.vocab_size or min(row["tokens"]) < 1 or row["speaker"] not in config.speakers:
                raise ValueError(f"invalid token or speaker: {row['id']}")
        ids = [r["id"] for r in self.rows]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate IDs in manifest")
        # Recordings of real readers start and end with a second or more of room silence. ``edge_frames`` = (lead,
        # tail) keeps that many frames of the first and the last pause and cuts the rest, here, with the alignment:
        # the stored features stay whole, ``frames`` and ``durations`` of the rows describe the cut clip.
        self.edges = [(0, 0)] * len(self.rows)
        if edge_frames is not None:
            for index, row in enumerate(self.rows):
                tokens, durations = row["tokens"], list(row["durations"])
                lead = max(0, durations[0] - edge_frames[0]) if tokens[0] not in PHONE_IDS else 0
                tail = max(0, durations[-1] - edge_frames[1]) if tokens[-1] not in PHONE_IDS and len(tokens) > 1 else 0
                durations[0] -= lead
                durations[-1] -= tail
                row["durations"], row["frames"] = durations, row["frames"] - lead - tail
                self.edges[index] = (lead, tail)
        self.lengths = [r["frames"] for r in self.rows]
        self._cache = {} if cache else None
        self.voiced_vowels = voiced_vowels
        self.silent_pauses = silent_pauses
        self.pitch_outliers = pitch_outliers

    def __len__(self):
        return len(self.rows)

    def preload(self, indices=None, workers=8):
        """Read feature files into memory up front (about 10 ms each otherwise
        lands on the first training steps). Needs ``cache=True``."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(self.__getitem__, range(len(self)) if indices is None else indices))

    def __getitem__(self, index):
        if self._cache is not None and index in self._cache:
            return self._cache[index]
        row, c = self.rows[index], self.config
        path = (self.root / row["path"]).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("feature file escapes the acoustic root")
        stored = torch.load(path, map_location="cpu", weights_only=True)
        lead, tail = self.edges[index]
        t = row["frames"] + lead + tail
        if stored["mel"].shape != (t, c.n_mels) or stored["prosody"].shape != (t, 3) or stored["wave"].shape != (t * c.hop,):
            raise ValueError(f"feature dimensions differ from the manifest: {path.name}")
        if any(not torch.isfinite(stored[k]).all() for k in ("mel", "prosody", "wave")):
            raise ValueError("non-finite features")
        if lead or tail:
            stored = {"mel": stored["mel"][lead:t - tail], "prosody": stored["prosody"][lead:t - tail], "wave": stored["wave"][lead * c.hop:(t - tail) * c.hop]}
        voiced = stored["prosody"][:, 1]
        raw = stored["prosody"][:, 0]
        pause = torch.repeat_interleave(torch.tensor([token not in PHONE_IDS for token in row["tokens"]]), torch.tensor(row["durations"]))
        spoken = raw[~pause & (voiced > 0.5)]
        if self.silent_pauses:
            # In room noise the pitch tracker reports "voiced" at its lowest pitch (50-60 Hz): on real recordings
            # 15-55% of the pause frames, and a model trained on that hums in pauses and bends the pitch of the
            # neighbouring words down. A pause is unvoiced by definition; only a frame whose pitch is the reader's
            # own (within the tolerance of the median over the spoken frames) stays, for a word edge that the
            # alignment put a few frames into the pause.
            if spoken.numel():
                voiced = torch.where(pause & ((raw - spoken.median()).abs() > 0.45), torch.zeros_like(voiced), voiced)
            else:
                voiced = torch.where(pause, torch.zeros_like(voiced), voiced)
        measured = voiced
        if self.pitch_outliers and spoken.numel() >= 10:
            # Inside speech the tracker still drops an octave for a few frames in a row (1-4% of the voiced frames of
            # many real readers), which the local median below cannot see. Such frames stay voiced, but their pitch
            # is not trusted: they inflate the pitch spread of a clip (by a quarter on average for the English readers of
            # FLEURS-R, twofold for some), and the spread is a training target.
            measured = torch.where((raw - spoken.median()).abs() > self.pitch_outliers, torch.zeros_like(voiced), voiced)
        pitch, trusted = continuous_pitch(raw, measured)
        if self.voiced_vowels:
            # The pitch tracker misses low, creaky vowels (12% of M2's vowel frames),
            # and a model trained on those labels drops whole vowels. A vowel is voiced
            # by definition: mark its frames voiced. Their pitch stays interpolated and
            # untrusted, so the pitch loss still ignores what the tracker did not measure.
            vowel = torch.repeat_interleave(torch.tensor([t in VOWEL_IDS for t in row["tokens"]]), torch.tensor(row["durations"]))
            voiced = torch.maximum(voiced, vowel.to(voiced.dtype))
        item = {
            "tokens": torch.tensor(row["tokens"], dtype=torch.long), "stress": torch.tensor(row["stress"], dtype=torch.long),
            "durations": torch.tensor(row["durations"], dtype=torch.long), "speaker": c.speakers.index(row["speaker"]), "id": row["id"],
            "wave": stored["wave"], "mel": stored["mel"],
            # Continuous log pitch, voiced flag, normalized log energy.
            "prosody": torch.stack((pitch, voiced, (stored["prosody"][:, 2] - c.energy_mean) / c.energy_scale), dim=-1),
            "pitch_trusted": trusted,
        }
        if self._cache is not None:
            self._cache[index] = item
        return item


def collate(items, device="cpu"):
    batch = {key: pad_sequence([x[key] for x in items], batch_first=True).to(device)
             for key in ("tokens", "stress", "durations", "mel", "prosody", "pitch_trusted", "wave")}
    batch["token_lengths"] = torch.tensor([x["tokens"].numel() for x in items], device=device)
    batch["frame_lengths"] = torch.tensor([x["mel"].shape[0] for x in items], device=device)
    batch["speakers"] = torch.tensor([x["speaker"] for x in items], device=device)
    batch["ids"] = [x["id"] for x in items]
    return batch


class BucketSampler:
    """Random batches of similar length under a padded-frame budget.

    Sampling is with replacement from pools; the generator state and the
    not-yet-used batches are checkpointed, so a resumed run sees the same data.
    """

    def __init__(self, lengths, frame_budget, max_batch, seed, pool=256):
        self.lengths, self.frame_budget, self.max_batch, self.pool = lengths, frame_budget, max_batch, pool
        self.generator = torch.Generator().manual_seed(seed)
        self.pending = []

    def next(self):
        if not self.pending:
            indices = sorted(torch.randint(len(self.lengths), (self.pool,), generator=self.generator).tolist(), key=lambda i: self.lengths[i])
            batches, current = [], []
            for index in indices:
                if current and (len(current) == self.max_batch or (len(current) + 1) * self.lengths[index] > self.frame_budget):
                    batches.append(current)
                    current = []
                current.append(index)
            batches.append(current)
            self.pending = [batches[i] for i in torch.randperm(len(batches), generator=self.generator).tolist()]
        return self.pending.pop()

    def state(self):
        return {"generator": self.generator.get_state(), "pending": [list(b) for b in self.pending]}

    def load_state(self, state):
        self.generator.set_state(state["generator"].cpu())
        self.pending = [list(b) for b in state["pending"]]


class VoiceBook:
    """Speaker embeddings of the clips of cloned voices (file from ``scripts/voice_vectors.py``).

    A training row of a cloned voice is not conditioned on its own recording: it gets the mean embedding of a few
    other clips of that voice, or the embedding of a recording of the real speaker the voice was copied from. That
    is what the model meets in use (a reference that says something else), and the embedding cannot carry the
    words. ``vectors`` [N, D] unit length; ``owner`` [N] voice of each row; ``reference`` [N] real recordings."""

    COUNTS = (1, 1, 2, 3, 4, 6)       # clips averaged for one condition: references of about 2 to 15 seconds

    def __init__(self, path, device="cpu"):
        stored = torch.load(path, map_location="cpu", weights_only=True)
        self.names = stored["voices"]
        self.vectors = stored["vectors"].float().to(device)
        self.rows = {name: number for number, name in enumerate(stored["ids"])}
        self.owner = stored["owner"].long()
        reference = stored["reference"].bool()
        count = int(self.owner.max()) + 1
        self.clips = [[] for _ in range(count)]
        self.references = [[] for _ in range(count)]
        for number, (voice, real) in enumerate(zip(self.owner.tolist(), reference.tolist())):
            (self.references if real else self.clips)[voice].append(number)
        total = torch.zeros(count, self.vectors.shape[1], device=device).index_add_(0, self.owner[~reference].to(device), self.vectors[~reference])
        self.centroid = torch.nn.functional.normalize(total, dim=-1)       # the voice as its training clips have it
        self.size = self.vectors.shape[1]
        self.owners = [owner for owner, clips in enumerate(self.clips) if clips]
        self.elsewhere, self.speaking, self.second, self.colour = None, {}, None, None

    def other_languages(self, path):
        """The voices in other languages (file from ``scripts/language_vectors.py``): the centre of a voice's
        speaker embeddings in each language it has clips in. Returns the stored file."""
        stored = torch.load(path, map_location="cpu", weights_only=True)
        if stored["voices"] != self.names:
            raise ValueError("the voices in other languages are not the voices of the embeddings")
        self.elsewhere = stored["centroid"].float().to(self.vectors.device)        # [V, L, D], zeros: no clips
        present = (self.elsewhere != 0).any(-1).cpu()
        known = set(self.owners)
        for number, language in enumerate(stored["languages"]):
            if language != stored["home"]:
                voices = [owner for owner in present[:, number].nonzero()[:, 0].tolist() if owner in known]
                if voices:
                    self.speaking[number] = voices
        return stored

    def second_judge(self, path):
        """The voices as a second speaker network hears them, per language (``scripts/language_vectors.py --judge
        ecapa``): targets of ``voice.SecondVoiceLoss`` for the rows ``stranger`` gives a voice in their own language."""
        stored = torch.load(path, map_location="cpu", weights_only=True)
        if stored["voices"] != self.names:
            raise ValueError("the voices of the second judge are not the voices of the embeddings")
        self.second = stored["centroid"].float().to(self.vectors.device)

    def balance(self, path):
        """How the energy of every voice is spread over the spectrum where it was recorded (file from
        ``scripts/voice_balance.py``), for ``losses.BalanceLoss``. Returns the stored file."""
        stored = torch.load(path, map_location="cpu", weights_only=True)
        if stored["voices"] != self.names:
            raise ValueError("the voices of the balance file are not the voices of the embeddings")
        self.colour = stored["voice"].float().to(self.vectors.device)             # [V, bands], zeros: no clips
        return stored

    def stranger(self, languages, generator, reference_share=0.3):
        """One cloned voice picked at random for every row (``languages``: the language index of each row):
        ``(voice, target, same)``, the first two as in ``condition``. For rows that are spoken once more through a
        cloned voice (a sentence in a language no cloned voice recorded). Where voices have a centre in the row's
        language the voice is one of them and ``target`` is that centre (``same``); elsewhere it is the voice as
        its own clips have it, in their language. Then ``owners``, the number of each picked voice. With a second
        judge a fifth value: its targets for the rows that are ``same`` (zeros elsewhere)."""
        draw = lambda n: int(torch.randint(n, (1,), generator=generator))
        count = len(languages)
        voice = torch.zeros(count, self.size, device=self.vectors.device)
        target = torch.zeros_like(voice)
        same = torch.zeros(count, dtype=torch.bool, device=self.vectors.device)
        second = None if self.second is None else torch.zeros(count, self.second.shape[-1], device=self.vectors.device)
        picked = torch.zeros(count, dtype=torch.long, device=self.vectors.device)
        for row in range(count):
            owners = self.speaking.get(int(languages[row]))
            same[row] = owners is not None
            owner = (owners or self.owners)[draw(len(owners or self.owners))]
            picked[row] = owner
            if self.references[owner] and float(torch.rand(1, generator=generator)) < reference_share:
                chosen = [self.references[owner][draw(len(self.references[owner]))]]
            else:
                clips = self.clips[owner]
                chosen = [clips[draw(len(clips))] for _ in range(min(self.COUNTS[draw(len(self.COUNTS))], len(clips)))]
            voice[row] = torch.nn.functional.normalize(self.vectors[chosen].sum(0), dim=0)
            target[row] = self.elsewhere[owner, int(languages[row])] if owners is not None else self.centroid[owner]
            if second is not None and owners is not None:
                second[row] = self.second[owner, int(languages[row])]
        return (voice, target, same, picked) if second is None else (voice, target, same, picked, second)

    def condition(self, identifiers, generator, speakers=None, anchors=None, mix=0.0, reference_share=0.3):
        """For the rows ``identifiers``: ``(voice, target)``, both [B, D]. ``voice`` is what the model is given
        (zeros = the table voice of the row's condition), ``target`` the voice the audio should have (zeros = the
        anchor of the condition). A table-voice row is given its anchor instead with probability ``mix``, so that
        the embedding path also learns the languages only the table voices speak. A table voice whose own clips
        are in the book (``voice_vectors.py --table``: real readers, each in one language) is given, with that
        probability, the embedding of other clips of that reader instead, like a cloned voice."""
        voice = torch.zeros(len(identifiers), self.size, device=self.vectors.device)
        target = torch.zeros_like(voice)
        draw = lambda n: int(torch.randint(n, (1,), generator=generator))
        for row, name in enumerate(identifiers):
            number = self.rows.get(name)
            if number is None:
                if anchors is not None and mix > 0 and float(torch.rand(1, generator=generator)) < mix:
                    voice[row] = anchors[speakers[row]]
                continue
            if not name.startswith("klon_") and not float(torch.rand(1, generator=generator)) < mix:
                continue            # a table voice with clips in the book: its table row the rest of the time
            owner = int(self.owner[number])
            others = [k for k in self.clips[owner] if k != number] or [number]
            if self.references[owner] and float(torch.rand(1, generator=generator)) < reference_share:
                chosen = [self.references[owner][draw(len(self.references[owner]))]]
            else:
                chosen = [others[draw(len(others))] for _ in range(min(self.COUNTS[draw(len(self.COUNTS))], len(others)))]
            voice[row] = torch.nn.functional.normalize(self.vectors[chosen].sum(0), dim=0)
            target[row] = self.centroid[owner]
        return voice, target
