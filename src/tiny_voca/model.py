"""tiny-voca v2: feed-forward transformer with a pitch-driven source-filter head.

All weights start random. Tensor conventions: hidden [B,T,C], frame features
[B,T], waveform [B,S]. Acoustic frame i is centred on sample ``i * hop``.

    phoneme + stress + voice -> transformer encoder -> duration predictor
        -> repeat tokens by duration (supervised durations while training)
        -> frame transformer A -> pitch / voicing / energy
        -> frame transformer B -> filter parameters
        -> harmonic pulse train (from pitch) and noise, each shaped by its
           time-varying filter in the STFT domain -> 24 kHz waveform

The waveform head has no neural upsampling network. The oscillator supplies the
periodicity that a tiny decoder cannot render reliably on its own; the network
only has to predict slowly varying spectral envelopes (complex cepstra), which
is what keeps the voice from sounding buzzy or unstable at this size.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .config import Config
from .text import LANGUAGES, PHONE_IDS, SYMBOL_TO_ID, VOWELS, language_of, voice_of


class UtteranceTooLong(ValueError):
    """The utterance needs more frames than ``max_frames``: split the input."""


def length_mask(lengths, size=None):
    size = int(lengths.max()) if size is None else size
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


def rotary_table(size, width, device):
    inverse = 1.0 / (10000 ** (torch.arange(0, width, 2, device=device, dtype=torch.float32) / width))
    angle = torch.arange(size, device=device, dtype=torch.float32)[:, None] * inverse[None]
    return angle.cos(), angle.sin()


def rotate(x, table):
    cos, sin = table[0].to(x.dtype), table[1].to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def bounded_conv(conv, x, end):
    """``conv`` over x [B, C, T] where a kernel tap at or past ``end[b, t]`` reads
    zero: position t then depends on nothing after its chunk. ``end=None``: plain."""
    if end is None:
        return conv(x)
    half = conv.kernel_size[0] // 2
    reach = torch.arange(x.shape[2], device=x.device)[:, None] + torch.arange(-half, half + 1, device=x.device)[None]
    windows = F.pad(x, (half, half)).unfold(2, 2 * half + 1, 1) * (reach[None] < end[..., None])[:, None].to(x.dtype)   # [B, C, T, kernel]
    if conv.groups == 1:
        y = torch.einsum("bctk,ock->bot", windows, conv.weight.to(x.dtype))
    else:       # depthwise
        y = (windows * conv.weight[:, 0][None, :, None, :].to(x.dtype)).sum(-1)
    return y + conv.bias[None, :, None].to(x.dtype)


def step_conv(conv, x, state, key):
    """The same for one chunk [1, n, C] of a stream: earlier chunks on the left, zeros on the right."""
    half = conv.kernel_size[0] // 2
    before = state.get(key)
    if before is None:
        before = x.new_zeros(1, half, x.shape[-1])
    state[key] = torch.cat((before, x), dim=1)[:, -half:]
    y = torch.cat((before, x, x.new_zeros(1, half, x.shape[-1])), dim=1).transpose(1, 2)
    return F.conv1d(y, conv.weight, conv.bias, groups=conv.groups).transpose(1, 2)


class Attention(nn.Module):
    """Self-attention with rotary (relative) positions: no absolute position
    table, so utterances longer than those seen in training stay in range."""

    def __init__(self, channels, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(channels, 3 * channels)
        self.out = nn.Linear(channels, channels)

    def forward(self, x, mask, table, end=None):
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        allowed = mask[:, None, None, :]
        if end is not None:
            see = torch.arange(t, device=x.device)[None, None] < end[..., None]            # [B, T, T]
            # A padded position may look anywhere, or a row without a single key would be NaN.
            allowed = (allowed & see[:, None]) | ~mask[:, None, :, None]
        y = F.scaled_dot_product_attention(rotate(q, table), rotate(k, table), v, attn_mask=allowed,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(b, t, c))

    def step(self, seen, count):
        """The last ``count`` positions of ``seen`` [1, T, C] attend to all of it."""
        b, t, c = seen.shape
        q, k, v = self.qkv(seen).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        table = rotary_table(t, c // self.heads, seen.device)      # positions are relative: any origin will do
        y = F.scaled_dot_product_attention(rotate(q, table)[:, :, -count:], rotate(k, table), v)
        return self.out(y.transpose(1, 2).reshape(b, count, c))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.channels)
        self.attention = Attention(c.channels, c.heads, c.dropout)
        self.norm2 = nn.LayerNorm(c.channels)
        self.depthwise = nn.Conv1d(c.channels, c.channels, c.kernel, padding=c.kernel // 2, groups=c.channels)
        self.expand = nn.Linear(c.channels, c.feedforward)
        self.project = nn.Linear(c.feedforward, c.channels)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, mask, table, end=None):
        keep = mask[..., None]
        x = (x + self.dropout(self.attention(self.norm1(x), mask, table, end))) * keep
        # Mask before the convolution so padded positions cannot leak back in.
        y = bounded_conv(self.depthwise, (self.norm2(x) * keep).transpose(1, 2), end).transpose(1, 2)
        y = self.project(self.dropout(F.gelu(self.expand(y))))
        return (x + self.dropout(y)) * keep

    def step(self, x, state):
        """One chunk [1, n, C]; ``state`` carries what the earlier chunks left behind."""
        own = self.norm1(x)
        state["seen"] = seen = own if "seen" not in state else torch.cat((state["seen"], own), dim=1)
        x = x + self.attention.step(seen, x.shape[1])
        return x + self.project(F.gelu(self.expand(step_conv(self.depthwise, self.norm2(x), state, "tail"))))


class Stack(nn.Module):
    def __init__(self, c, layers):
        super().__init__()
        self.blocks = nn.ModuleList(Block(c) for _ in range(layers))
        self.norm = nn.LayerNorm(c.channels)
        self.width = c.channels // c.heads

    def forward(self, x, mask, end=None):
        """``end`` [B, T]: position t sees positions before ``end[b, t]`` only (the
        end of its chunk); None = the whole utterance."""
        table = rotary_table(x.shape[1], self.width, x.device)
        for block in self.blocks:
            x = block(x, mask, table, end)
        return self.norm(x) * mask[..., None]

    def step(self, x, state):
        """The next chunk [1, n, C] of one utterance. ``state`` is a list the caller
        keeps between calls (empty at first). Gives what ``forward`` gives for the
        same positions when ``end`` marks the same chunks."""
        if not state:
            state.extend({} for _ in self.blocks)
        for block, own in zip(self.blocks, state):
            x = block.step(x, own)
        return self.norm(x)


class Predictor(nn.Module):
    def __init__(self, c, outputs):
        super().__init__()
        p = c.predictor_channels
        self.conv1 = nn.Conv1d(c.channels, p, 3, padding=1)
        self.conv2 = nn.Conv1d(p, p, 3, padding=1)
        self.norm1, self.norm2 = nn.LayerNorm(p), nn.LayerNorm(p)
        self.drop = nn.Dropout(c.dropout)
        self.out = nn.Linear(p, outputs)

    def forward(self, x, mask, end=None):
        x = bounded_conv(self.conv1, (x * mask[..., None]).transpose(1, 2), end).transpose(1, 2)
        x = self.drop(self.norm1(F.gelu(x))) * mask[..., None]
        x = bounded_conv(self.conv2, x.transpose(1, 2), end).transpose(1, 2)
        x = self.drop(self.norm2(F.gelu(x)))
        return self.out(x) * mask[..., None]

    def step(self, x, state):
        x = self.norm1(F.gelu(step_conv(self.conv1, x, state, "first")))
        return self.out(self.norm2(F.gelu(step_conv(self.conv2, x, state, "second"))))


def pulse_train(f0, sample_rate, hop, limit=0.47, phase=None):
    """Band-limited pulse train [B, T*hop] with unit power for f0 [B, T] in Hz.

    Frame values sit at samples i*hop and are interpolated in the log domain.
    The sum of all harmonics below ``limit * sample_rate`` has the closed form
    sin((K+1/2)x) / (2 sin(x/2)) - 1/2; the top harmonic fades in and out so the
    signal stays continuous while the pitch glides. Float64 keeps the phase exact.
    """
    frames = f0.shape[1]
    knots = torch.log(f0.double().clamp_min(1.0))
    knots = torch.cat((knots, knots[:, -1:]), dim=1)
    position = torch.arange(frames * hop, device=f0.device, dtype=torch.float64) / hop
    low = position.floor().long()
    weight = position - low
    frequency = torch.exp(knots[:, low] * (1 - weight) + knots[:, low + 1] * weight)
    theta = 2 * math.pi * torch.cumsum(frequency / sample_rate, dim=1)
    if phase is not None:
        theta = theta + phase.double()[:, None]
    theta = torch.remainder(theta, 2 * math.pi)
    harmonics = (limit * sample_rate / frequency).clamp_min(1.0)
    whole = torch.floor(harmonics)
    denominator = 2 * torch.sin(theta / 2)
    tiny = denominator.abs() < 1e-7
    core = torch.where(tiny, whole, torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(denominator), denominator) - 0.5)
    wave = core + (harmonics - whole) * torch.cos((whole + 1) * theta)
    return (wave * torch.sqrt(2.0 / harmonics)).float()


def filtered(source, response, fft, hop, window):
    """Time-varying filtering: response [B, frames, bins] multiplies the STFT."""
    spectrum = torch.stft(source, fft, hop, window=window, center=True, pad_mode="constant", return_complex=True)
    if spectrum.shape[-1] != response.shape[1]:
        raise ValueError("filter frames do not match the source")
    return torch.istft(spectrum * response.transpose(1, 2), fft, hop, window=window, center=True, length=source.shape[-1])


def cepstrum_response(causal, anticausal, fft):
    """Complex frequency response exp(FFT(cepstrum)). Causal coefficients give a
    minimum-phase filter; anticausal ones add a maximum-phase part (glottal pulse)."""
    buffer = causal.new_zeros(*causal.shape[:-1], fft)
    buffer[..., :causal.shape[-1]] = causal
    if anticausal is not None:
        buffer[..., fft - anticausal.shape[-1]:] = anticausal.flip(-1)
    spectrum = torch.fft.rfft(buffer, dim=-1)
    return torch.polar(torch.exp(spectrum.real.clamp(-14, 6)), spectrum.imag)


class SourceFilter(nn.Module):
    """Harmonic-plus-noise synthesis controlled per frame by two linear heads."""

    def __init__(self, c):
        super().__init__()
        self.config = c
        self.harmonic_steps, self.noise_steps = c.hop // c.synth_hop, c.hop // c.noise_hop
        self.harmonic = nn.Linear(c.channels, c.cep_causal + c.cep_anti + self.harmonic_steps)
        self.noise = nn.Linear(c.channels, c.noise_cep + self.noise_steps)
        for head, level in ((self.harmonic, -1.5), (self.noise, -2.5)):   # start quiet and spectrally flat
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            head.bias.data[0] = level

        def lifter(size, first):
            scale = 1.0 / (1.0 + torch.arange(first, first + size, dtype=torch.float32) / 4)
            if first == 0:
                scale[0] = 2.0      # coefficient 0 is the log gain and needs range
            return scale
        self.register_buffer("causal_lifter", lifter(c.cep_causal, 0), persistent=False)
        self.register_buffer("anti_lifter", lifter(c.cep_anti, 1), persistent=False)
        self.register_buffer("noise_lifter", lifter(c.noise_cep, 0), persistent=False)
        self.register_buffer("synth_window", torch.hann_window(c.synth_fft), persistent=False)
        self.register_buffer("noise_window", torch.hann_window(c.noise_fft), persistent=False)

    @staticmethod
    def _take(values, index):
        return values.gather(1, index[..., None].expand(-1, -1, values.shape[-1]))

    def _subframes(self, frames, lengths, steps):
        """Sub-frame j uses frame j // steps; indices past an utterance's end
        repeat its last sub-frame so padding never changes real audio. Two extra
        sub-frames cover the half window of zeros appended to the source."""
        sub = torch.arange(steps * frames + 3, device=lengths.device)[None].expand(len(lengths), -1)
        return torch.minimum(sub, (steps * lengths - 1).clamp_min(0)[:, None])

    @staticmethod
    def _shape(source, response, fft, hop, window):
        # Half a window of trailing zeros: the frames around an utterance's end are
        # then the same whether it stands alone or is padded inside a batch.
        return filtered(F.pad(source, (0, fft // 2)), response, fft, hop, window)[:, :source.shape[-1]]

    def forward(self, hidden, f0, lengths, noise=None, phase=None):
        c = self.config
        frames = hidden.shape[1]
        samples = frames * c.hop
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden = hidden.float()
            audible = length_mask(lengths * c.hop, samples)
            last = (lengths - 1).clamp_min(0)[:, None]
            # Harmonic branch: envelope interpolated between frames, one gain per sub-frame.
            h = self.harmonic(hidden)
            split = c.cep_causal + c.cep_anti
            sub = self._subframes(frames, lengths, self.harmonic_steps)
            here, following = sub // self.harmonic_steps, torch.minimum((sub + 1) // self.harmonic_steps, last)
            causal = 0.5 * (self._take(h[..., :c.cep_causal], here) + self._take(h[..., :c.cep_causal], following)) * self.causal_lifter
            anti = 0.5 * (self._take(h[..., c.cep_causal:split], here) + self._take(h[..., c.cep_causal:split], following)) * self.anti_lifter
            causal = torch.cat((causal[..., :1] + h[..., split:].flatten(1).gather(1, sub)[..., None], causal[..., 1:]), dim=-1)
            harmonic_response = cepstrum_response(causal, anti, c.synth_fft)
            # Noise branch: one envelope per frame, four gains per frame for sharp consonants.
            n = self.noise(hidden)
            sub = self._subframes(frames, lengths, self.noise_steps)
            shape = self._take(n[..., :c.noise_cep], sub // self.noise_steps) * self.noise_lifter
            shape = torch.cat((shape[..., :1] + n[..., c.noise_cep:].flatten(1).gather(1, sub)[..., None], shape[..., 1:]), dim=-1)
            noise_response = cepstrum_response(shape, None, c.noise_fft)
            # Hold the last real pitch value through padding: the pitch glide inside an
            # utterance's final frame must not depend on what the batch was padded with.
            f0 = f0.float().gather(1, torch.minimum(torch.arange(frames, device=f0.device)[None], last))
            pulses = pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit, phase) * audible
            if noise is None:
                noise = torch.randn(hidden.shape[0], samples, device=hidden.device)
            wave = (self._shape(pulses, harmonic_response, c.synth_fft, c.synth_hop, self.synth_window)
                    + self._shape(noise * audible, noise_response, c.noise_fft, c.noise_hop, self.noise_window))
            return wave * audible


class TinyVoca(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = c = config
        self.tokens = nn.Embedding(c.vocab_size, c.channels, padding_idx=0)
        self.stress = nn.Embedding(c.stress_levels, c.channels)
        if c.shared_voice:
            # A condition is a voice and a language. Both voice embeddings are indexed by
            # the voice alone; the language reaches the model only as one more embedding
            # at the token level, where pronunciation and rhythm are decided.
            # Voices in the order they first appear (for the two table voices that is the alphabetical order the
            # earlier models were trained with), so a voice added at the end of the list does not move the others.
            names = list(dict.fromkeys(voice_of(name) for name in c.speakers))
            self.register_buffer("voice_index", torch.tensor([names.index(voice_of(name)) for name in c.speakers]), persistent=False)
            self.register_buffer("language_index", torch.tensor([LANGUAGES.index(language_of(name)) for name in c.speakers]), persistent=False)
            self.voices = nn.Embedding(len(names), c.channels)
            self.languages = nn.Embedding(len(LANGUAGES), c.channels)
        else:
            self.voices = nn.Embedding(len(c.speakers), c.channels)
        self.register_buffer("pitch_offset", torch.tensor(c.pitch_offsets or [0.0] * len(c.speakers)), persistent=False)
        if c.voice_dim:
            # Cloned voices. The speaker embedding of a reference recording takes the place of the table rows: once
            # where pronunciation and rhythm are decided (tokens), once where pitch is (frames), and once more
            # before the acoustic layers, which shape the timbre (that one starts at zero, so a model branched
            # from a table-voice model begins as the same function).
            def projection():
                hidden = c.voice_hidden or c.channels
                return nn.Sequential(nn.Linear(c.voice_dim, hidden), nn.SiLU(), nn.Linear(hidden, c.channels))
            self.voice_projection, self.frame_voice_projection, self.acoustic_voice_projection = projection(), projection(), projection()
            nn.init.zeros_(self.acoustic_voice_projection[-1].weight)
            nn.init.zeros_(self.acoustic_voice_projection[-1].bias)
        self.encoder = Stack(c, c.encoder_layers)
        # Outputs per token: log(1 + frames) and, for pause-capable tokens, a
        # "has frames at all" logit. A pause is absent more often than present, so
        # one regression would average both cases into a pause that is too short.
        self.duration = Predictor(c, 2)
        self.frame_voices = nn.Embedding(self.voices.num_embeddings, c.channels)
        self.frame_position = nn.Linear(3, c.channels)
        self.prosody_stack = Stack(c, c.prosody_layers)
        # Outputs: continuous log(F0/reference), voiced logit, normalized log RMS energy.
        self.prosody_head = nn.Linear(c.channels, 3)
        self.prosody_projection = nn.Linear(3, c.channels)
        self.acoustic_stack = Stack(c, c.acoustic_layers)
        self.vocoder = SourceFilter(c)
        phones = torch.zeros(c.vocab_size, dtype=torch.bool)
        phones[sorted(PHONE_IDS)] = True
        self.register_buffer("phone_tokens", phones, persistent=False)
        vowels = torch.zeros(c.vocab_size, dtype=torch.bool)
        vowels[[SYMBOL_TO_ID[v] for v in VOWELS]] = True
        self.register_buffer("vowel_tokens", vowels, persistent=False)

    def voice_input(self, voice):
        """Unit-length speaker embeddings [B, D] scaled to unit variance per entry, and which rows have one."""
        return voice * self.config.voice_dim ** 0.5, (voice != 0).any(-1, keepdim=True)

    def token_condition(self, speakers, voice=None):
        """``voice`` [B, voice_dim]: speaker embeddings; a row of zeros keeps its table voice."""
        if not self.config.shared_voice:
            return self.voices(speakers)
        own = self.voices(self.voice_index[speakers])
        if voice is not None:
            scaled, cloned = self.voice_input(voice)
            own = torch.where(cloned, self.voice_projection(scaled).to(own.dtype), own)
        return own + self.languages(self.language_index[speakers])

    def frame_condition(self, speakers, voice=None):
        own = self.frame_voices(self.voice_index[speakers] if self.config.shared_voice else speakers)
        if voice is not None:
            scaled, cloned = self.voice_input(voice)
            own = torch.where(cloned, self.frame_voice_projection(scaled).to(own.dtype), own)
        return own

    def acoustic_condition(self, voice):
        """What a cloned voice adds before the acoustic layers [B, C]; zero for table voices."""
        scaled, cloned = self.voice_input(voice)
        return self.acoustic_voice_projection(scaled) * cloned

    def chunk_ends(self, tokens, lengths, rate=None):
        """For every token the index one past its chunk [B, N]. A chunk starts at the
        first phoneme of a word, so the marks and the pause after a word belong to the
        chunk of that word. ``rate`` [B]: each word start opens a chunk with this
        probability (training); None: every ``chunk_words`` words."""
        size = tokens.shape[1]
        mask = length_mask(lengths, size)
        phone = self.phone_tokens[tokens] & mask
        start = phone & ~F.pad(phone, (1, 0))[:, :-1]
        word = start.cumsum(1)
        if rate is None:
            border = start & (word > 1) & ((word - 1) % self.config.chunk_words == 0)
        else:
            border = start & (word > 1) & (torch.rand(tokens.shape, device=tokens.device) < rate[:, None])
        index = torch.arange(size, device=tokens.device)[None].expand_as(tokens)
        following = torch.where(border, index, size).flip(1).cummin(1).values.flip(1)          # nearest border at or after
        end = torch.cat((following[:, 1:], following.new_full((len(lengths), 1), size)), dim=1)
        return torch.where(mask, torch.minimum(end, lengths[:, None]), size)

    @staticmethod
    def frame_ends(durations, end, size):
        """The same for frames [B, size]: the frame one past the chunk of the token a frame belongs to."""
        total = durations.cumsum(1)
        frame = torch.arange(size, device=durations.device)[None].expand(len(durations), size).contiguous()
        owner = torch.searchsorted(total, frame, right=True).clamp(max=durations.shape[1] - 1)
        return total.gather(1, end.gather(1, owner) - 1)

    def encode(self, tokens, stress, lengths, speakers, end=None, voice=None):
        if tokens.ndim != 2 or stress.shape != tokens.shape or lengths.shape != (tokens.shape[0],) or speakers.shape != lengths.shape:
            raise ValueError("expected tokens[B,N], stress[B,N], lengths[B], speakers[B]")
        if tokens.shape[1] > self.config.max_tokens or bool((lengths < 1).any()) or bool((lengths > tokens.shape[1]).any()):
            raise ValueError("invalid token length")
        mask = length_mask(lengths, tokens.shape[1])
        x = (self.tokens(tokens) + self.stress(stress) + self.token_condition(speakers, voice)[:, None]) * mask[..., None]
        return self.encoder(x, mask, end), mask

    def expand(self, hidden, durations, token_mask, speakers, voice=None):
        """Repeat token states by integer durations (zero is allowed for pause
        tokens) and add each frame's position inside its token."""
        if durations.shape != token_mask.shape or bool((durations < 0).any()) or bool((durations[~token_mask] != 0).any()):
            raise ValueError("invalid durations")
        lengths = durations.sum(1)
        if bool((lengths < 1).any()):
            raise ValueError("utterance has no frames")
        if bool((lengths > self.config.max_frames).any()):
            raise UtteranceTooLong("utterance exceeds max_frames; split the input")
        size = int(lengths.max())
        ends = durations.cumsum(1)
        frame = torch.arange(size, device=hidden.device)[None].expand(hidden.shape[0], size).contiguous()
        index = torch.searchsorted(ends, frame, right=True).clamp(max=durations.shape[1] - 1)
        owned = durations.gather(1, index).clamp_min(1)
        offset = frame - (ends.gather(1, index) - durations.gather(1, index))
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1 - relative, torch.log1p(owned.to(hidden.dtype)) / 4), dim=-1)
        mask = frame < lengths[:, None]
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        expanded = expanded + self.frame_position(features) + self.frame_condition(speakers, voice)[:, None]
        return expanded * mask[..., None], mask, lengths

    def pitch_taps(self, device, dtype=torch.float32):
        """Weights of the pitch filter, oldest frame first (a triangle that sums to one)."""
        size = self.config.pitch_filter
        taps = torch.minimum(torch.arange(1, size + 1), torch.arange(size, 0, -1)).to(device=device, dtype=dtype)
        return taps / taps.sum()

    def smooth_pitch(self, pitch, before=None):
        """The pitch filter over raw pitch [B, T]. ``before`` [B, pitch_filter - 1]: the raw values of the frames
        before these (streaming); at the start of an utterance the first value stands in for them."""
        size = self.config.pitch_filter
        if size <= 1:
            return pitch
        if before is None:
            before = pitch[:, :1].expand(-1, size - 1)
        taps = self.pitch_taps(pitch.device)
        return F.conv1d(torch.cat((before, pitch), dim=1).float()[:, None], taps[None, None])[:, 0].to(pitch.dtype)

    def predict_prosody(self, frames, frame_mask, end=None):
        hidden = self.prosody_stack(frames, frame_mask, end)
        prosody = self.prosody_head(hidden)
        if self.config.pitch_filter > 1:
            prosody = torch.cat((self.smooth_pitch(prosody[..., 0])[..., None], prosody[..., 1:]), dim=-1)
        return hidden, prosody * frame_mask[..., None]

    @staticmethod
    def hard_prosody(prediction):
        """What the decoder is conditioned on when it is not teacher-forced."""
        return torch.stack((prediction[..., 0].clamp(-2.0, 1.5), (prediction[..., 1] > 0).to(prediction.dtype),
                            prediction[..., 2].clamp(-4.5, 3.0)), dim=-1)

    def decode(self, prosody_hidden, condition, frame_mask, end=None, voice=None):
        hidden = prosody_hidden + self.prosody_projection(condition)
        if voice is not None:
            hidden = hidden + self.acoustic_condition(voice)[:, None].to(hidden.dtype)
        return self.acoustic_stack(hidden * frame_mask[..., None], frame_mask, end)

    def frequency(self, log_f0):
        c = self.config
        return (c.pitch_reference_hz * torch.exp(log_f0.float())).clamp(c.f0_min, c.f0_max)

    def predict_durations(self, hidden, mask, tokens, speed=1.0, end=None):
        return self.durations_of(self.duration(hidden, mask, end).float(), tokens, speed) * mask

    def durations_of(self, output, tokens, speed=1.0):
        frames = torch.round(torch.expm1(output[..., 0].clamp(0, math.log1p(400))) / speed).long().clamp_min(1)
        # Every phoneme is audible for at least one frame. A pause-capable token
        # (edge, punctuation, word boundary) lasts its predicted length when the
        # presence logit says there is a pause, and vanishes otherwise.
        present = self.phone_tokens[tokens] | (output[..., 1] > 0)
        return torch.where(present, frames, torch.zeros_like(frames))

    @staticmethod
    def widen_pitch(prosody, frame_mask, pitch_range):
        """Scale the predicted pitch movement around each utterance's voiced mean.
        Regression predicts a flatter contour than the recordings; values above 1
        restore range (1.0 leaves the prediction untouched)."""
        if pitch_range == 1.0:
            return prosody
        voiced = ((prosody[..., 1] > 0) & frame_mask).to(prosody.dtype)
        mean = (prosody[..., 0] * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
        pitch = mean + (prosody[..., 0] - mean) * pitch_range
        return torch.cat((pitch[..., None], prosody[..., 1:]), dim=-1) * frame_mask[..., None]

    @staticmethod
    def pitch_wobble(shape, semitones, seed, device):
        """Small random pitch movement for the oscillator only (log-F0 units).
        Recorded pitch has cycle-to-cycle irregularity that a predicted contour
        lacks; two thirds of the wobble is slow drift, one third frame-level."""
        generator = torch.Generator().manual_seed(seed + 7919)
        fast = torch.randn(shape, generator=generator)
        slow = F.avg_pool1d(torch.randn(shape[0], 1, shape[1] + 16, generator=generator), 17, stride=1)[:, 0]
        slow = slow / slow.std().clamp_min(1e-6)
        return ((2 * slow + fast) / 5 ** 0.5 * semitones * math.log(2) / 12).to(device)

    @torch.inference_mode()
    def synthesize(self, tokens, stress, lengths, speakers, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, pitch_jitter=0.0,
                   voiced_vowels=True, voice=None):
        """Free-running synthesis: predicted durations, pitch, voicing and energy."""
        if not math.isfinite(speed) or not 0.25 <= speed <= 4 or not math.isfinite(pitch_shift) or not 0 <= pitch_range <= 3:
            raise ValueError("speed must be between 0.25 and 4, pitch_shift finite and pitch_range between 0 and 3")
        # A streaming model speaks a whole utterance as it would speak it in chunks of chunk_words words.
        end = self.chunk_ends(tokens, lengths) if self.config.chunk_words else None
        hidden, mask = self.encode(tokens, stress, lengths, speakers, end, voice)
        durations = self.predict_durations(hidden, mask, tokens, speed, end)
        frames, frame_mask, frame_lengths = self.expand(hidden, durations, mask, speakers, voice)
        frame_end = self.frame_ends(durations, end, frames.shape[1]) if end is not None else None
        prosody_hidden, prosody = self.predict_prosody(frames, frame_mask, frame_end)
        if voiced_vowels:
            # The pitch tracker missed creaky vowels in the recordings, and the
            # voicing predictor learned to drop whole vowels (heard as a whispered
            # word). A vowel is voiced by definition, so its frames are kept voiced.
            ends = durations.cumsum(1)
            frame = torch.arange(frames.shape[1], device=tokens.device)[None].expand(len(lengths), -1).contiguous()
            owner = torch.searchsorted(ends, frame, right=True).clamp(max=tokens.shape[1] - 1)
            vowel = self.vowel_tokens[tokens].gather(1, owner) & frame_mask
            prosody = torch.cat((prosody[..., :1], torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1])[..., None],
                                 prosody[..., 2:]), dim=-1)
        prosody = self.widen_pitch(prosody, frame_mask, pitch_range)
        acoustic = self.decode(prosody_hidden, self.hard_prosody(prosody), frame_mask, frame_end, voice)
        # One noise stream per row, drawn at the row's own length, so batching or
        # padding never changes a row's audio.
        noise = nn.utils.rnn.pad_sequence([torch.randn(int(n) * self.config.hop, generator=torch.Generator().manual_seed(seed + row))
                                           for row, n in enumerate(frame_lengths)], batch_first=True)
        pitch = prosody[..., 0] + pitch_shift + self.pitch_offset[speakers][:, None]
        if pitch_jitter > 0:
            pitch = pitch + self.pitch_wobble(pitch.shape, pitch_jitter, seed, pitch.device)
        wave = self.vocoder(acoustic, self.frequency(pitch), frame_lengths, noise=noise.to(hidden.device))
        return wave, frame_lengths * self.config.hop, {"durations": durations, "prosody": prosody, "frame_mask": frame_mask}


class Stream:
    """One utterance spoken while its tokens are still arriving.

        stream = Stream(model, speaker)
        audio = stream.feed(ids, stress)              # a few words; waveform [samples], playable at once
        audio = stream.feed(ids, stress, last=True)   # the rest of the utterance

    Every chunk has to start at the first phoneme of a word (the first one at
    <bos>), as the chunks of training do (TinyVoca.chunk_ends). A chunk is computed
    from itself and from what earlier chunks left behind, so the pieces, joined,
    are what ``synthesize`` gives for the same chunk borders. The audio runs
    ``HOLD`` frames behind the tokens: the waveform head needs the pitch of the
    next frame and half a synthesis window on each side."""

    HOLD = 3

    def __init__(self, model, speaker, speed=1.0, pitch_shift=0.0, seed=0, voiced_vowels=True, noise=None, voice=None):
        if not model.config.chunk_words:
            raise ValueError("this model was not trained for streaming (chunk_words is 0)")
        c, device = model.config, next(model.parameters()).device
        self.model, self.speed, self.pitch_shift, self.voiced_vowels = model, speed, pitch_shift, voiced_vowels
        self.speaker = torch.as_tensor([speaker], device=device)
        self.voice = None if voice is None else torch.as_tensor(voice, dtype=torch.float32, device=device).reshape(1, -1)   # a cloned voice
        self.generator = None if noise is not None else torch.Generator().manual_seed(seed)
        self.noise = torch.zeros(1, 0, device=device) if noise is None else noise.to(device)[None]
        self.encoder, self.duration, self.prosody, self.decoder = [], {}, [], []
        self.acoustic = torch.zeros(1, 0, c.channels, device=device)
        self.f0 = torch.zeros(1, 0, device=device)
        self.phases = torch.zeros(1, dtype=torch.float64, device=device)       # oscillator phase at the start of each frame
        self.played, self.durations, self.done = 0, [], False
        self.pitch_tail = None          # raw pitch of the last frames, for the pitch filter

    @torch.inference_mode()
    def feed(self, ids, stress, last=False):
        if self.done:
            raise ValueError("the utterance is finished")
        m, c, device = self.model, self.model.config, self.speaker.device
        self.done = last
        tokens = torch.as_tensor(list(ids), dtype=torch.long, device=device)[None]
        if tokens.shape[1]:
            x = m.tokens(tokens) + m.stress(torch.as_tensor(list(stress), dtype=torch.long, device=device)[None]) + m.token_condition(self.speaker, self.voice)[:, None]
            hidden = m.encoder.step(x, self.encoder)
            durations = m.durations_of(m.duration.step(hidden, self.duration).float(), tokens, self.speed)
            self.durations.append(durations[0])
            if int(durations.sum()):
                frames = m.expand(hidden, durations, torch.ones_like(tokens, dtype=torch.bool), self.speaker, self.voice)[0]
                hidden = m.prosody_stack.step(frames, self.prosody)
                prosody = m.prosody_head(hidden)
                if c.pitch_filter > 1:          # the same filter as in predict_prosody, carried over the chunk borders
                    raw = prosody[..., 0]
                    before = self.pitch_tail if self.pitch_tail is not None else raw[:, :1].expand(-1, c.pitch_filter - 1)
                    prosody = torch.cat((m.smooth_pitch(raw, before)[..., None], prosody[..., 1:]), dim=-1)
                    self.pitch_tail = torch.cat((before, raw), dim=1)[:, -(c.pitch_filter - 1):]
                if self.voiced_vowels:
                    vowel = torch.repeat_interleave(m.vowel_tokens[tokens[0]], durations[0])[None]
                    prosody = torch.cat((prosody[..., :1], torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1])[..., None],
                                         prosody[..., 2:]), dim=-1)
                condition = m.prosody_projection(m.hard_prosody(prosody))
                if self.voice is not None:
                    condition = condition + m.acoustic_condition(self.voice)[:, None]
                own = m.acoustic_stack.step(hidden + condition, self.decoder)
                pitch = prosody[..., 0] + self.pitch_shift + m.pitch_offset[self.speaker][:, None]
                self.acoustic = torch.cat((self.acoustic, own.float()), dim=1)
                self.f0 = torch.cat((self.f0, m.frequency(pitch)), dim=1)
                if self.generator is not None:
                    self.noise = torch.cat((self.noise, torch.randn(1, frames.shape[1] * c.hop, generator=self.generator).to(device)), dim=1)
                # Phase at the start of every frame that has a successor: pulse_train glides from a frame's pitch to the next one's.
                knots = torch.log(self.f0[0, len(self.phases) - 1:].double().clamp_min(1.0))
                if len(knots) > 1:
                    glide = torch.arange(c.hop, dtype=torch.float64, device=device) / c.hop
                    cycles = torch.exp(knots[:-1, None] * (1 - glide) + knots[1:, None] * glide).sum(1) / c.sample_rate
                    self.phases = torch.cat((self.phases, self.phases[-1] + 2 * math.pi * torch.cumsum(cycles, 0)))
        total = self.acoustic.shape[1]
        until = total if last else total - self.HOLD
        if until <= self.played:
            return torch.zeros(0)
        first = max(0, self.played - self.HOLD)
        wave = m.vocoder(self.acoustic[:, first:], self.f0[:, first:], torch.tensor([total - first], device=device),
                         noise=self.noise[:, first * c.hop:total * c.hop], phase=torch.remainder(self.phases[first:first + 1], 2 * math.pi))
        piece = wave[0, (self.played - first) * c.hop:(until - first) * c.hop]
        self.played = until
        return piece.cpu()
