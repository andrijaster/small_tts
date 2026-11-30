from dataclasses import asdict, dataclass
import hashlib
import json

CHECKPOINT_FORMAT = 4  # 2-3: byte tokens + learned aligner (rejected explicitly).
ANNOTATION_VERSION = 3


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Config:
    # Acoustic features (unchanged since feature schema 2; existing files are reused).
    sample_rate: int = 24000
    hop: int = 256
    n_fft: int = 1024
    n_mels: int = 80
    f0_min: float = 50.0
    f0_max: float = 600.0
    # Two voices, two languages: one entry of upstream's "speaker" embedding per
    # (voice, language) pair. Names are <voice>_<language>; the language part
    # selects the front end (see tiny_voca.text.language_of).
    speakers: tuple[str, ...] = ("anna_sr", "anna_en", "karl_sr", "karl_en")
    # Phoneme tokens from tiny_voca.text.SYMBOLS: upstream's 76 + 12 Serbian + 9 French + 26 Mandarin
    # + 6 German + 14 Russian + 8 Arabic symbols.
    vocab_size: int = 151
    # Values of the stress feature (text.STRESS_LEVELS): stress and Mandarin tones.
    stress_levels: int = 8
    # Text encoder and frame-level transformer.
    channels: int = 192
    heads: int = 4
    feedforward: int = 640
    kernel: int = 7
    encoder_layers: int = 4
    prosody_layers: int = 2
    acoustic_layers: int = 5
    dropout: float = 0.1
    predictor_channels: int = 128
    # Source-filter waveform head: harmonic branch and noise branch STFT sizes,
    # causal/anticausal complex-cepstrum orders.
    synth_fft: int = 512
    synth_hop: int = 128
    noise_fft: int = 256
    noise_hop: int = 64
    cep_causal: int = 80
    cep_anti: int = 16
    noise_cep: int = 32
    harmonic_limit: float = 0.47
    max_tokens: int = 512
    max_frames: int = 3000
    mel_mean: float = -5.0
    mel_scale: float = 5.0
    energy_mean: float = -4.0
    energy_scale: float = 2.0
    pitch_reference_hz: float = 200.0
    # One voice that speaks several languages: the conditions of a voice share its
    # voice embeddings, and only the token encoder is told the language (model.py).
    shared_voice: bool = False
    # log-F0 added per condition at synthesis. Training fills it in so that the
    # conditions share one median pitch (train.py --voice-anchor); empty = none.
    pitch_offsets: tuple[float, ...] = ()
    # Streaming: text that arrives a few words at a time (the output of a language
    # model) is spoken as it arrives. The utterance is cut into chunks at word starts,
    # and every token and every frame sees its own chunk and everything before it,
    # never a later chunk (model.Stream). The value is the number of words per chunk
    # used when nothing else is said; training draws chunk borders at random.
    # 0 = everything sees the whole utterance, as before. Same weights either way.
    chunk_words: int = 0
    # Voice cloning: size of the speaker embedding of a reference recording (voice.reference_vector; 512 for the
    # WavLM x-vector). A row that comes with such a vector takes its voice from it instead of from the voice table.
    # 0 = table voices only.
    voice_dim: int = 0
    # Width of the hidden layer of the three projections of the speaker embedding; 0 = channels (and then the entry
    # is left out of to_dict, so earlier configurations read and compare as before). The model on free recordings
    # keeps 88 table voices and a finer envelope beside cloning: 176 keeps it under five million parameters.
    voice_hidden: int = 0
    # Smooth pitch: the predicted log pitch is the mean of the pitch head's last ``pitch_filter`` outputs, weighted as
    # a triangle. Recorded pitch turns about seven times a second; the head alone turns three times as often (a
    # frame-by-frame zigzag, heard as a flutter in low voices), and the oscillator is trained on recorded pitch only.
    # The filter is part of the model in training and in use, and looks backwards only, so streaming needs no
    # extra delay. 0 = off (the models up to run8).
    pitch_filter: int = 0

    def __post_init__(self):
        from .text import LANGUAGES, SYMBOLS, language_of
        if any(language_of(name) not in LANGUAGES for name in self.speakers):
            raise ValueError(f"speaker names must end in one of the languages {LANGUAGES}")
        if self.vocab_size != len(SYMBOLS):
            raise ValueError(f"vocab_size must equal the phoneme inventory size {len(SYMBOLS)}")
        if self.channels % self.heads or (self.channels // self.heads) % 2:
            raise ValueError("channels must be divisible by heads with an even head width")
        if self.voice_dim and not self.shared_voice:
            raise ValueError("voice_dim needs shared_voice (voice and language apart)")
        if self.chunk_words < 0:
            raise ValueError("chunk_words cannot be negative")
        if self.pitch_offsets and len(self.pitch_offsets) != len(self.speakers):
            raise ValueError("pitch_offsets needs one value per speaker")
        if not self.speakers or len(set(self.speakers)) != len(self.speakers):
            raise ValueError("speaker names must be unique and nonempty")
        for fft, hop in ((self.synth_fft, self.synth_hop), (self.noise_fft, self.noise_hop)):
            if fft != 4 * hop or self.hop % hop:
                raise ValueError("synthesis windows need 4x overlap and a hop dividing the acoustic hop")
        if self.cep_causal + self.cep_anti >= self.synth_fft // 2 or self.noise_cep >= self.noise_fft // 2:
            raise ValueError("cepstrum orders must be well below half the synthesis FFT size")
        if min(self.encoder_layers, self.prosody_layers, self.acoustic_layers, self.kernel) < 1 or not self.kernel % 2:
            raise ValueError("layer counts must be positive and the kernel odd")
        if min(self.mel_scale, self.energy_scale) <= 0 or not 0 < self.harmonic_limit < 0.5:
            raise ValueError("invalid normalization scale or harmonic limit")

    def to_dict(self):
        value = asdict(self)
        if not value["voice_hidden"]:
            del value["voice_hidden"]
        return value

    @classmethod
    def from_dict(cls, value):
        return cls(**{**value, "speakers": tuple(value["speakers"]), "pitch_offsets": tuple(value.get("pitch_offsets", ()))})

    @property
    def fingerprint(self):
        return _digest(self.to_dict())

    @property
    def acoustic_config(self):
        """Settings that determine stored wave/mel/prosody tensors. Tokens and
        durations are versioned separately by the annotation layer."""
        fields = ("sample_rate", "hop", "n_fft", "n_mels", "f0_min", "f0_max")
        return {**{key: getattr(self, key) for key in fields}, "feature_version": 2,
                "pitch_reference_hz": 200, "log_floor": 1e-5}

    @property
    def acoustic_fingerprint(self):
        return _digest(self.acoustic_config)

    @property
    def legacy_feature_fingerprint(self):
        """Fingerprint written by the byte-token preparation (front end 2).

        Feature files carrying it hold compatible acoustics and STALE tokens;
        only the annotation step may read them, and it ignores their tokens.
        """
        fields = ("sample_rate", "hop", "n_fft", "n_mels", "f0_min", "f0_max", "speakers")
        return _digest({**{key: getattr(self, key) for key in fields}, "vocab_size": 259, "feature_version": 2,
                        "frontend_version": 2, "pitch_reference_hz": 200, "log_floor": 1e-5})
