"""Training-only "same voice" loss.

A frozen speaker-verification network (WavLM x-vector) embeds windows of the
generated audio; the loss is their cosine distance to the mean embedding of the
anchor condition's recordings. It pulls every condition of the model towards
one voice, which the reconstruction losses cannot do when the recordings of the
conditions themselves sound different (one voice's Serbian and English recordings
are 0.77 alike on this scale, two recordings in one language 0.98).
"""

import torch
from torch import nn
from torch.nn import functional as F

NAME = "microsoft/wavlm-base-plus-sv"
CONTENT = "facebook/wav2vec2-lv-60-espeak-cv-ft"
RATE = 16000


class VoiceLoss(nn.Module):
    def __init__(self, sample_rate, seconds=3.0, windows=8):
        super().__init__()
        import torchaudio
        from transformers import AutoFeatureExtractor, WavLMForXVector
        self.network = WavLMForXVector.from_pretrained(NAME).eval().requires_grad_(False)
        self.normalize = bool(AutoFeatureExtractor.from_pretrained(NAME).do_normalize)
        self.resample = torchaudio.transforms.Resample(sample_rate, RATE)
        self.size, self.windows = int(seconds * sample_rate), windows
        self.minimum = sample_rate          # shorter utterances carry too little of a voice
        self.register_buffer("anchor", torch.zeros(1, self.network.config.xvector_output_dim))   # one row per condition
        self.nuisance = None                # [K, D] orthonormal rows: what a language adds to a speaker embedding

    def train(self, mode=True):             # the judge never leaves evaluation mode
        return super().train(False)

    def embed(self, wave):
        """Unit-length speaker embeddings [B, D] of equally long audio [B, S]."""
        wave = self.resample(wave.float())
        if self.normalize:
            wave = (wave - wave.mean(1, keepdim=True)) / wave.std(1, keepdim=True).clamp_min(1e-5)
        return F.normalize(self.network(input_values=wave).embeddings, dim=-1)

    @torch.no_grad()
    def set_anchor(self, groups):
        """``groups``: for every condition, the recordings that define its voice
        (lists of 1-D tensors on the module's device). Equal lists may be shared."""
        done, rows = {}, []
        for waves in groups:
            if id(waves) not in done:
                total = self.anchor.new_zeros(self.anchor.shape[1])
                for wave in waves:
                    total += self.embed(wave[None, :4 * self.size])[0]
                done[id(waves)] = F.normalize(total, dim=0)
            rows.append(done[id(waves)])
        self.anchor = torch.stack(rows)

    def forward(self, wave, lengths, speakers, targets=None, clean=None):
        """Returns (loss, similarity per chosen row, chosen rows), or None when the batch is too short.
        ``targets`` [B, D]: the voice a row should have (unit length); a row of zeros keeps the anchor of its condition.
        ``clean`` [B] bool: rows whose target is the voice in another language than the row's: both embeddings are
        compared without the directions of ``nuisance``."""
        size = min(self.size, int(lengths.min()))
        if size < self.minimum:
            return None
        rows = torch.randperm(len(lengths), device=wave.device)[:self.windows]
        start = (torch.rand(len(rows), device=wave.device) * (lengths[rows] - size + 1)).long()
        index = start[:, None] + torch.arange(size, device=wave.device)
        wanted = self.anchor[speakers[rows]]
        if targets is not None:
            wanted = torch.where((targets[rows] != 0).any(-1, keepdim=True), targets[rows].to(wanted.dtype), wanted)
        heard = self.embed(wave[rows].gather(1, index))
        if clean is not None and self.nuisance is not None and len(self.nuisance):
            strip = lambda x: F.normalize(x - (x @ self.nuisance.T) @ self.nuisance, dim=-1)
            chosen = clean[rows][:, None]
            heard, wanted = torch.where(chosen, strip(heard), heard), torch.where(chosen, strip(wanted), wanted)
        similarity = (heard * wanted).sum(-1)
        return (1 - similarity).mean(), similarity.detach(), rows


def second_network(folder):
    """A second speaker network, not related to the first: ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb, files in
    ``folder``). Returns its three steps: filterbank, normalisation over the utterance, embedding."""
    from speechbrain.inference.speaker import EncoderClassifier
    loaded = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(folder), run_opts={"device": "cpu"})
    return nn.ModuleList([loaded.mods.compute_features, loaded.mods.mean_var_norm, loaded.mods.embedding_model]).eval().requires_grad_(False)


def second_embed(network, wave):
    """Unit-length embeddings [B, D] of equally long audio [B, S] at 16 kHz."""
    features = network[1](network[0](wave), torch.ones(len(wave), device=wave.device))
    return F.normalize(network[2](features)[:, 0], dim=-1)


class SecondVoiceLoss(nn.Module):
    """Training-only "same voice" loss with a second judge. The first judge (WavLM x-vector) is also what a cloned
    voice is given as, and it stops telling voices apart where this one still does. Rows are judged only where
    there is a target (the voice in the language of the row)."""

    def __init__(self, sample_rate, folder, seconds=3.0, windows=8):
        super().__init__()
        import torchaudio
        self.network = second_network(folder)
        self.resample = torchaudio.transforms.Resample(sample_rate, RATE)
        self.size, self.windows, self.minimum = int(seconds * sample_rate), windows, sample_rate

    def train(self, mode=True):
        return super().train(False)

    def forward(self, wave, lengths, targets):
        """``targets`` [B, D], unit length; rows of zeros are not judged. Returns (loss, similarity) or None."""
        rows = (targets != 0).any(-1).nonzero()[:, 0]
        if not len(rows):
            return None
        rows = rows[torch.randperm(len(rows), device=wave.device)[:self.windows]]
        size = min(self.size, int(lengths[rows].min()))
        if size < self.minimum:
            return None
        start = (torch.rand(len(rows), device=wave.device) * (lengths[rows] - size + 1)).long()
        index = start[:, None] + torch.arange(size, device=wave.device)
        similarity = (second_embed(self.network, self.resample(wave[rows].gather(1, index).float())) * targets[rows]).sum(-1)
        return (1 - similarity).mean(), similarity.detach()


class SecondVoiceEncoder:
    """Embeddings of recordings from the second speaker network: the interface of ``VoiceEncoder``."""

    def __init__(self, folder, device="cpu"):
        self.device, self.network, self.size = device, second_network(folder).to(device), 192

    @torch.inference_mode()
    def embed(self, waves, sample_rate):
        import torchaudio
        wave = torch.as_tensor(waves, dtype=torch.float32).to(self.device)
        wave = wave[None] if wave.ndim == 1 else wave
        if sample_rate != RATE:
            wave = torchaudio.functional.resample(wave, sample_rate, RATE)
        return second_embed(self.network, wave)


class ContentLoss(nn.Module):
    """Training-only "same words" loss for audio that has no recording in its own voice.

    A frozen phoneme recogniser (wav2vec 2.0 with a CTC head over the phonemes of many languages) hears the same
    window of the generated audio and of the recording of that sentence in another voice. The loss is the divergence
    between what it hears in the two, frame by frame: the generated audio must say the same sounds at the same
    places, in whatever voice. The model is given the durations of the recording, so the two are aligned."""

    def __init__(self, sample_rate, seconds=3.0, windows=8):
        super().__init__()
        import torchaudio
        from transformers import Wav2Vec2ForCTC
        self.network = Wav2Vec2ForCTC.from_pretrained(CONTENT).eval().requires_grad_(False)
        self.resample = torchaudio.transforms.Resample(sample_rate, RATE)
        self.size, self.windows, self.minimum = int(seconds * sample_rate), windows, sample_rate

    def train(self, mode=True):
        return super().train(False)

    def hear(self, wave):
        """Log-probabilities of the phonemes [B, T, P] in equally long audio [B, S]."""
        wave = self.resample(wave.float())
        wave = (wave - wave.mean(1, keepdim=True)) / wave.std(1, keepdim=True).clamp_min(1e-5)
        return F.log_softmax(self.network(input_values=wave).logits.float(), dim=-1)

    def forward(self, wave, recorded, lengths):
        """Returns (loss, share of frames heard as the same phoneme), or None when the batch is too short."""
        size = min(self.size, int(lengths.min()))
        if size < self.minimum:
            return None
        rows = torch.randperm(len(lengths), device=wave.device)[:self.windows]
        start = (torch.rand(len(rows), device=wave.device) * (lengths[rows] - size + 1)).long()
        index = start[:, None] + torch.arange(size, device=wave.device)
        with torch.no_grad():
            meant = self.hear(recorded[rows].gather(1, index))
        said = self.hear(wave[rows].gather(1, index))
        same = (said.argmax(-1) == meant.argmax(-1)).float().mean()
        return F.kl_div(said, meant, log_target=True, reduction="none").sum(-1).mean(), same


class VoiceEncoder:
    """Speaker embeddings of recordings: what a cloned voice is given as (``Config.voice_dim`` numbers, unit length).
    The same frozen network and the same preparation as ``VoiceLoss``."""

    def __init__(self, device="cpu"):
        from transformers import AutoFeatureExtractor, WavLMForXVector
        self.device = device
        self.network = WavLMForXVector.from_pretrained(NAME).eval().requires_grad_(False).to(device)
        self.normalize = bool(AutoFeatureExtractor.from_pretrained(NAME).do_normalize)
        self.size = int(self.network.config.xvector_output_dim)

    @torch.inference_mode()
    def embed(self, waves, sample_rate):
        """Equally long recordings [B, S] (or one [S]) at ``sample_rate`` -> [B, D]."""
        import torchaudio
        wave = torch.as_tensor(waves, dtype=torch.float32).to(self.device)
        wave = wave[None] if wave.ndim == 1 else wave
        if sample_rate != RATE:
            wave = torchaudio.functional.resample(wave, sample_rate, RATE)
        if self.normalize:
            wave = (wave - wave.mean(1, keepdim=True)) / wave.std(1, keepdim=True).clamp_min(1e-5)
        return F.normalize(self.network(input_values=wave).embeddings, dim=-1)

    def reference(self, paths, seconds=20.0):
        """One voice from one or more recordings (files): the mean of their embeddings, unit length [D]."""
        import soundfile as sf
        total = torch.zeros(self.size, device=self.device)
        for path in [paths] if isinstance(paths, (str, bytes)) or hasattr(paths, "__fspath__") else paths:
            wave, rate = sf.read(str(path), dtype="float32")
            wave = wave if wave.ndim == 1 else wave.mean(1)
            total += self.embed(wave[:int(seconds * rate)], rate)[0]
        return F.normalize(total, dim=0).cpu()
