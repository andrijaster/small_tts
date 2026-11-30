"""From-scratch training on validated durations. Running this starts paid compute.

There is no learned aligner and no alignment loss: token durations come from
the annotation layer and must cover the acoustic frames exactly. The waveform
discriminators and the auxiliary mel head are training-only. No model or data
downloads and no infrastructure management happen here.
"""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import time
import torch
from torch import nn
from torch.nn import functional as F
from .config import CHECKPOINT_FORMAT, Config
from .data import AnnotatedDataset, BucketSampler, VoiceBook, collate
from .losses import Discriminators, SpectralLoss, discriminator_loss, generator_gan_loss, magnitude, masked_mean
from .model import TinyVoca
from .text import frontend_fingerprint, frontend_identity

WEIGHTS = {"duration": 1.0, "pause": 1.0, "pitch": 2.0, "pitch_spread": 2.0, "voicing": 1.0, "energy": 1.0, "mel_head": 2.0,
           "stft": 2.0, "mel": 10.0,
           # How pitch and energy move from one frame to the next (first and second difference), against the recording.
           # Without these the predicted pitch turns three times as often as recorded pitch does (a frame-by-frame
           # zigzag, heard as a flutter in low voices), while the oscillator is trained on recorded, smooth pitch only.
           # 0 = off (the models up to run8).
           "pitch_delta": 0.0, "pitch_bend": 0.0, "energy_delta": 0.0,
           # The fast part of the predicted pitch curve alone: the curve minus its own five-frame mean. Slow movement
           # (the melody) costs nothing. The delta terms above follow the recorded curve, which the pitch tracker
           # gives in steps (flat, then a jump), and so they also flatten the melody (measured: -16 %).
           "pitch_smooth": 0.0}
SEMITONES = 12 / math.log(2)


def envelope_spread(wave, recording, voiced, window):
    """The acoustic decoder's spectral envelope is smoother than a recorded one: an absolute-error fit gives the average
    of what the text does not tell, formant contrast comes out at 70-85 % of the recordings', and low voices buzz
    (rad/DNEVNIK.md 9.22). The classic global-variance correction, on the envelope: over the voiced frames of an
    utterance, each low-quefrency cepstral coefficient of the generated sound (0.27-3.3 ms; log spectrum up to 7.5 kHz,
    2048 window) should vary as much as that of the recording. Returns ``(loss, mean ratio of the spreads)``; the
    oscillator follows the recorded pitch, so the harmonics themselves are the same on both sides."""
    with torch.autocast(device_type=wave.device.type, enabled=False):
        frames = voiced.shape[1]
        cepstrum = lambda x: torch.fft.irfft(magnitude(x, 2048, 256, window)[:, :641, :frames]
                                             .clamp_min(1e-5).log(), dim=1)[:, 4:51].transpose(1, 2)
        mask = voiced.float()[..., None]
        count = mask.sum(1).clamp_min(1)

        def spread(value):
            mean = (value * mask).sum(1) / count
            return (((value - mean[:, None]).square() * mask).sum(1) / count + 1e-8).sqrt()
        generated, recorded = spread(cepstrum(wave)), spread(cepstrum(recording))
        enough = (voiced.sum(1) >= 20).float()
        return (masked_mean((generated.log() - recorded.log()).abs().mean(-1), enough),
                masked_mean((generated / recorded).mean(-1), enough))


def pulse_shape(wave, recording, voiced, hop, sample_rate, bands=((100, 1000), (1000, 2000), (2000, 4000), (4000, 8000))):
    """How peaked the sound is inside a pitch period, against the recording (rad/DNEVNIK.md 9.20, 9.23): in each band,
    the Hilbert envelope smoothed over 1 ms, its standard deviation over its mean inside 30 ms windows that are voiced
    throughout. The spectral losses do not see this (their shortest window holds two periods of a low voice) and the
    oscillator starts at a random phase, so a point-by-point comparison inside the period is not possible; this number
    does not depend on where in the window the pulses fall. A buzzing low voice has it 10-25 % too high below 2 kHz.
    Returns ``(loss, generated / recorded in the lowest band)``."""
    with torch.autocast(device_type=wave.device.type, enabled=False):
        size, step, samples = int(0.03 * sample_rate), int(0.015 * sample_rate), wave.shape[-1]
        frequency = torch.fft.fftfreq(samples, 1 / sample_rate, device=wave.device)
        inside = voiced.float().repeat_interleave(hop, dim=1)[:, :samples].unfold(1, size, step).amin(-1)

        def peaked(x):
            spectrum, out = torch.fft.fft(x.float()), []
            for low, high in bands:
                gain = ((frequency - low) / (0.2 * low)).clamp(0, 1) * ((high - frequency) / (0.1 * high)).clamp(0, 1)
                envelope = torch.view_as_real(torch.fft.ifft(2 * spectrum * gain)).square().sum(-1).add(1e-10).sqrt()
                windows = F.avg_pool1d(envelope[:, None], 25, 1, 12)[:, 0].unfold(1, size, step)
                out.append(windows.std(-1) / (windows.mean(-1) + 1e-5))
            return torch.stack(out, 1)                                # [B, bands, windows]
        generated, recorded = peaked(wave), peaked(recording)
        mask = inside[:, None].expand_as(generated)
        return (masked_mean((generated - recorded).abs(), mask),
                masked_mean(generated[:, 0], inside) / masked_mean(recorded[:, 0], inside).clamp_min(1e-4))


def masked_std(value, mask):
    """Standard deviation per row over the masked positions, [B]."""
    count = mask.sum(1).clamp_min(1)
    mean = (value * mask).sum(1) / count
    return (((value - mean[:, None]).square() * mask).sum(1) / count + 1e-8).sqrt()


class TrainingSystem(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = TinyVoca(config)
        self.mel_head = nn.Linear(config.channels, config.n_mels)   # auxiliary, not exported
        self.spectral = SpectralLoss(config.sample_rate)
        self.register_buffer("envelope_window", torch.hann_window(2048), persistent=False)

    def objective(self, batch, teacher_probability, weights=WEIGHTS, random_phase=True):
        """Loss on full utterances. Returns ``(loss, terms, auxiliary)``.

        ``teacher_probability`` is the per-utterance chance that the acoustic
        decoder is conditioned on recorded pitch/voicing/energy; otherwise it
        gets the model's own (detached) predictions, exactly as at inference.
        The oscillator always follows the recorded pitch here, because the
        waveform target does.
        """
        m, c = self.model, self.model.config
        # A streaming model: chunk borders at random word starts, between about one word
        # and seven words per chunk on average, so that any chunking works when it
        # speaks. Validation uses chunk_words words per chunk.
        ends = None
        if c.chunk_words:
            rate = torch.empty(len(batch["token_lengths"]), device=batch["tokens"].device).uniform_(0.15, 0.8) if self.training else None
            ends = m.chunk_ends(batch["tokens"], batch["token_lengths"], rate)
        voice_vectors = batch.get("voice")        # speaker embeddings of cloned voices (zeros: table voice)
        hidden, token_mask = m.encode(batch["tokens"], batch["stress"], batch["token_lengths"], batch["speakers"], ends, voice_vectors)
        output = m.duration(hidden, token_mask, ends).float()
        # Length is learned only where a token has frames; whether a pause-capable
        # token has any is a separate yes/no target.
        present = batch["durations"] > 0
        duration = masked_mean((output[..., 0] - torch.log1p(batch["durations"].float())).square(), token_mask & present)
        pausable = token_mask & ~m.phone_tokens[batch["tokens"]]
        pause = masked_mean(F.binary_cross_entropy_with_logits(output[..., 1], present.float(), reduction="none"), pausable)
        frames, frame_mask, lengths = m.expand(hidden, batch["durations"], token_mask, batch["speakers"], voice_vectors)
        if not torch.equal(lengths, batch["frame_lengths"]):
            raise ValueError("durations do not sum to the acoustic frame count")
        frame_ends = m.frame_ends(batch["durations"], ends, frames.shape[1]) if ends is not None else None
        prosody_hidden, prediction = m.predict_prosody(frames, frame_mask, frame_ends)
        prediction, target = prediction.float(), batch["prosody"]
        trusted = batch["pitch_trusted"]
        # Recorded pitch counts fully; interpolated stretches only keep the curve continuous.
        pitch = masked_mean((prediction[..., 0] - target[..., 0]).abs(), frame_mask * (trusted + 0.1 * (1 - trusted)))
        # An absolute-error fit alone predicts a flatter contour than people speak
        # (about three quarters of the recorded spread on held-out text). Match each
        # utterance's pitch spread as well, the classic global-variance correction.
        sung = frame_mask * target[..., 1] * trusted
        enough = (sung.sum(1) >= 10).float()
        predicted_spread, recorded_spread = masked_std(prediction[..., 0], sung), masked_std(target[..., 0], sung)
        pitch_spread = masked_mean((predicted_spread - recorded_spread).abs(), enough)
        # The spread above can be met with a wobble (a few turns per second, about a semitone) instead of the melody
        # of the sentence; readers whose melody the text does not give away get exactly that. The same correction on
        # the slow part of the curve only (a 25-frame average, about a quarter of a second) cannot be met that way.
        inside = frame_mask.float()
        slow = lambda curve: (F.avg_pool1d((curve * inside)[:, None], 25, 1, 12, count_include_pad=True)[:, 0]
                              / F.avg_pool1d(inside[:, None], 25, 1, 12, count_include_pad=True)[:, 0].clamp_min(1e-4))
        pitch_swing = masked_mean((masked_std(slow(prediction[..., 0]), sung) - masked_std(slow(target[..., 0]), sung)).abs(), enough)
        voicing = masked_mean(F.binary_cross_entropy_with_logits(prediction[..., 1], target[..., 1], reduction="none"), frame_mask)
        energy = masked_mean((prediction[..., 2] - target[..., 2]).abs(), frame_mask)
        step = lambda value: value[:, 1:] - value[:, :-1]
        both = frame_mask[:, 1:] & frame_mask[:, :-1] if frame_mask.dtype == torch.bool else frame_mask[:, 1:] * frame_mask[:, :-1]
        steady = trusted[:, 1:] * trusted[:, :-1]
        pitch_delta = masked_mean((step(prediction[..., 0]) - step(target[..., 0])).abs(), both * (steady + 0.1 * (1 - steady)))
        inner = both[:, 1:] * both[:, :-1] if both.dtype != torch.bool else both[:, 1:] & both[:, :-1]
        pitch_bend = masked_mean((step(step(prediction[..., 0])) - step(step(target[..., 0]))).abs(), inner * (steady[:, 1:] * steady[:, :-1] + 0.1))
        energy_delta = masked_mean((step(prediction[..., 2]) - step(target[..., 2])).abs(), both)
        curve = prediction[..., 0]
        centre = (curve[:, :-4] + curve[:, 1:-3] + curve[:, 2:-2] + curve[:, 3:-1] + curve[:, 4:]) / 5
        pitch_smooth = masked_mean((curve[:, 2:-2] - centre).abs(), frame_mask[:, 4:])      # all five frames inside the utterance
        teacher = torch.rand(len(lengths), device=lengths.device) < teacher_probability
        condition = torch.where(teacher[:, None, None], target, m.hard_prosody(prediction.detach()))
        acoustic = m.decode(prosody_hidden, condition.to(prosody_hidden.dtype), frame_mask, frame_ends, voice_vectors)
        mel_target = (batch["mel"] - c.mel_mean) / c.mel_scale
        mel_head = masked_mean((self.mel_head(acoustic).float() - mel_target).abs().mean(-1), frame_mask)
        phase = 2 * math.pi * torch.rand(len(lengths), device=lengths.device) if random_phase else None
        wave = m.vocoder(acoustic, m.frequency(target[..., 0]), lengths, phase=phase)
        stft, mel = self.spectral(wave, batch["wave"], lengths * c.hop)
        envelope, envelope_ratio = envelope_spread(wave, batch["wave"], frame_mask.float() * target[..., 1], self.envelope_window)
        pulse, pulse_ratio = pulse_shape(wave, batch["wave"], frame_mask.float() * target[..., 1], c.hop, c.sample_rate)
        terms = dict(duration=duration, pause=pause, pitch=pitch, pitch_spread=pitch_spread, voicing=voicing, energy=energy,
                     mel_head=mel_head, stft=stft, mel=mel, pitch_delta=pitch_delta, pitch_bend=pitch_bend, energy_delta=energy_delta,
                     pitch_smooth=pitch_smooth, pitch_swing=pitch_swing, envelope_spread=envelope, pulse_shape=pulse)
        loss = sum(weights.get(name, 0.0) * value for name, value in terms.items())
        with torch.no_grad():
            voiced = sung
            predicted = m.predict_durations(hidden, token_mask, batch["tokens"], end=ends)
            predicted_frames = predicted.sum(1)
            pause_frames = (batch["durations"] * pausable).sum().clamp_min(1)
            terms.update(
                base_loss=loss.detach(), teacher_fraction=teacher.float().mean(), envelope_spread_ratio=envelope_ratio, pulse_shape_ratio=pulse_ratio,
                pitch_error_semitones=SEMITONES * masked_mean((prediction[..., 0] - target[..., 0]).abs(), voiced),
                pitch_spread_ratio=masked_mean(predicted_spread / recorded_spread.clamp_min(1e-3), enough),
                voicing_accuracy=masked_mean(((prediction[..., 1] > 0) == target[..., 1].bool()).float(), frame_mask),
                pause_accuracy=masked_mean(((output[..., 1] > 0) == present).float(), pausable),
                pause_length_ratio=(predicted * pausable).sum() / pause_frames,
                duration_length_ratio=(predicted_frames / lengths).mean(),
                duration_length_error=((predicted_frames - lengths).abs() / lengths).mean())
        return loss, terms, {"wave": wave, "reconstruction": weights["stft"] * stft + weights["mel"] * mel}


def speak(system, batch):
    """Audio of the rows as the model speaks in use: its own pitch, voicing and energy (recorded durations).
    Returns ``(wave, frame lengths)``; the pitch and the conditions of the decoder carry no gradient."""
    m, c = system.model, system.model.config
    ends = None
    if c.chunk_words:
        rate = torch.empty(len(batch["token_lengths"]), device=batch["tokens"].device).uniform_(0.15, 0.8) if system.training else None
        ends = m.chunk_ends(batch["tokens"], batch["token_lengths"], rate)
    voice = batch.get("voice")
    hidden, token_mask = m.encode(batch["tokens"], batch["stress"], batch["token_lengths"], batch["speakers"], ends, voice)
    frames, frame_mask, lengths = m.expand(hidden, batch["durations"], token_mask, batch["speakers"], voice)
    frame_ends = m.frame_ends(batch["durations"], ends, frames.shape[1]) if ends is not None else None
    prosody_hidden, prediction = m.predict_prosody(frames, frame_mask, frame_ends)
    prediction = prediction.float().detach()
    acoustic = m.decode(prosody_hidden, m.hard_prosody(prediction).to(prosody_hidden.dtype), frame_mask, frame_ends, voice)
    pitch = prediction[..., 0] + m.pitch_offset[batch["speakers"]][:, None]
    wave = m.vocoder(acoustic, m.frequency(pitch), lengths, phase=2 * math.pi * torch.rand(len(lengths), device=lengths.device))
    return wave, lengths


def crops(fake, real, lengths, size, count):
    """Aligned random windows [B*count, size] from generated and recorded audio,
    plus the sample indices they cover ([B, count*size])."""
    size = min(size, int(lengths.min()))
    start = (torch.rand(len(lengths), count, device=fake.device) * (lengths[:, None] - size + 1)).long()
    index = (start[..., None] + torch.arange(size, device=fake.device)).flatten(1)
    return fake.gather(1, index).view(-1, size), real.gather(1, index).view(-1, size), index


def learning_rate(step, base, warmup, half_life, start=0):
    """Linear warm-up from ``start`` (0, or the step a run was branched at),
    then halving every ``half_life`` steps."""
    return base * min(1.0, (step - start + 1) / max(warmup, 1)) * 0.5 ** (step / half_life)


def teacher_probability(step, hold, ramp, final):
    """1 while the prosody predictor is still poor, then down to ``final``."""
    return 1.0 if step < hold else max(final, 1.0 - (1.0 - final) * (step - hold) / max(ramp, 1))


def optimize_step(system, critics, optimizer, critic_optimizer, batch, step, recipe, voice=None, content=None, second=None, balance=None, reference=None):
    weights = recipe["weights"]
    start = (recipe.get("branched_from") or {}).get("step", 0)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(step, recipe["learning_rate"], recipe["warmup"], recipe["lr_half_life"], start)
    for group in critic_optimizer.param_groups:
        group["lr"] = learning_rate(step, recipe["learning_rate"], 1, recipe["lr_half_life"], start)
    optimizer.zero_grad(set_to_none=True)
    probability = teacher_probability(step, recipe["teacher_hold"], recipe["teacher_ramp"], recipe["teacher_final"])
    loss, metrics, auxiliary = system.objective(batch, probability, weights)
    judged = voice(auxiliary["wave"], batch["frame_lengths"] * system.model.config.hop, batch["speakers"], batch.get("voice_target")) if voice is not None and step >= recipe["voice_start"] else None
    reconstruction_norm = None
    if judged is not None:
        # Same balancing as for the adversarial term below: the voice gradient at the
        # waveform is ``voice_ratio`` times the reconstruction gradient.
        distance, similarity, rows = judged
        reconstruction_norm = torch.autograd.grad(auxiliary["reconstruction"], auxiliary["wave"], retain_graph=True)[0].norm()
        voice_norm = torch.autograd.grad(distance, auxiliary["wave"], retain_graph=True)[0].norm()
        ramp = min(1.0, (step - recipe["voice_start"] + 1) / max(recipe["voice_ramp"], 1))
        voice_scale = (recipe["voice_ratio"] * ramp * reconstruction_norm / voice_norm.clamp_min(1e-12)).clamp(max=recipe["voice_scale_max"]).detach()
        loss = loss + voice_scale * distance
        metrics.update(voice_distance=distance, voice_scale=voice_scale)
        for number, name in enumerate(system.model.config.speakers):
            chosen = batch["speakers"][rows] == number
            if bool(chosen.any()):
                metrics["voice_similarity_" + name] = similarity[chosen].mean()
    swap, extra, swap_terms, spoken = batch.get("swap"), [], [], None
    if swap is not None and voice is not None and step >= recipe["voice_start"]:
        # Sentences of the table voices in the languages no cloned voice recorded, spoken once more through a cloned
        # voice as in use. There is no recording to compare with: only the speaker embedding of the result is judged.
        swapped, swapped_lengths = speak(system, swap)
        judged = voice(swapped, swapped_lengths * system.model.config.hop, swap["speakers"], swap["voice_target"], swap.get("clean"))
        if judged is not None:
            if reconstruction_norm is None:
                reconstruction_norm = torch.autograd.grad(auxiliary["reconstruction"], auxiliary["wave"], retain_graph=True)[0].norm()
            swap_norm = torch.autograd.grad(judged[0], swapped, retain_graph=True)[0].norm()
            ramp = min(1.0, (step - max(start, recipe["voice_start"]) + 1) / max(recipe["voice_ramp"], 1))
            swap_scale = (recipe["voice_swap"] * ramp * reconstruction_norm / swap_norm.clamp_min(1e-12)).clamp(max=recipe["voice_scale_max"]).detach()
            if recipe.get("voice_swap_scope", "all") == "voice":
                # Only the layers that turn a speaker embedding into the model's voice learn from this term; the
                # layers that pronounce do not, so it cannot buy similarity by changing how a language sounds.
                chosen = [p for name, p in system.model.named_parameters() if "voice_projection" in name]
                extra = list(zip(chosen, torch.autograd.grad(swap_scale * judged[0], chosen, allow_unused=True)))
            else:
                swap_terms.append(swap_scale * judged[0])
            metrics.update(swap_distance=judged[0], swap_similarity=judged[1].mean(), swap_scale=swap_scale)
            heard = second(swapped, swapped_lengths * system.model.config.hop, swap["second_target"]) if second is not None and "second_target" in swap else None
            if heard is not None:
                # A second speaker network judges the rows that have the voice in their own language as the target.
                second_norm = torch.autograd.grad(heard[0], swapped, retain_graph=True)[0].norm()
                second_scale = (recipe["voice_swap_second"] * ramp * reconstruction_norm / second_norm.clamp_min(1e-12)).clamp(max=recipe["voice_scale_max"]).detach()
                swap_terms.append(second_scale * heard[0])
                metrics.update(swap_second_distance=heard[0], swap_second_similarity=heard[1].mean(), second_scale=second_scale)
            said = content(swapped, swap["wave"], torch.minimum(swapped_lengths, swap["frame_lengths"]) * system.model.config.hop) if content is not None else None
            if said is not None:
                # The recording of the sentence, in the table voice, holds the words in place: a frozen phoneme
                # recogniser must hear the same sounds in the swapped audio. Balanced like the other terms.
                content_norm = torch.autograd.grad(said[0], swapped, retain_graph=True)[0].norm()
                content_scale = (recipe["voice_swap_content"] * ramp * reconstruction_norm / content_norm.clamp_min(1e-12)).clamp(max=recipe["voice_scale_max"]).detach()
                swap_terms.append(content_scale * said[0])
                metrics.update(swap_content=said[0], swap_same_phoneme=said[1], content_scale=content_scale)
            if balance is not None and "rows" in swap:
                # The same sentences as the model speaks them in the voice they were recorded in (rows of this batch,
                # held by their recordings) say how the energy lies over the spectrum; the other voice may move it by
                # what the two voices differ in where both were recorded. Not spared from the vocoder: it is a hold.
                # With ``reference`` (the model the run started from, frozen) the measure is that model speaking the
                # same rows through the same voices: the fence then only says "not further from there than the margin".
                # Its weight comes from the gradient of the plain distance, which is never zero: balanced on the
                # fence itself, one row a hair over the margin would be pushed as hard as the whole reconstruction
                # (and a plain distance as the loss, always on, cost the voices: its target is only that exact).
                samples = torch.minimum(swapped_lengths, swap["frame_lengths"]) * system.model.config.hop
                if reference is not None:
                    with torch.no_grad():
                        measure = speak(reference, swap)[0]
                else:
                    measure = auxiliary["wave"][swap["rows"]].detach()
                size = min(swapped.shape[-1], measure.shape[-1])
                fence, spread, together = balance(swapped[:, :size], measure[:, :size], samples, swap["shift"], recipe["voice_swap_balance_margin"])
                balance_norm = torch.autograd.grad(spread, swapped, retain_graph=True)[0].norm()
                balance_scale = (recipe["voice_swap_balance"] * ramp * reconstruction_norm / balance_norm.clamp_min(1e-12)).clamp(max=recipe["voice_scale_max"]).detach()
                loss = loss + balance_scale * fence
                metrics.update(swap_balance=spread, swap_balance_together=together, swap_balance_fence=fence, balance_scale=balance_scale)
            spoken = (swapped, swapped_lengths * system.model.config.hop, ramp)
    if swap_terms and recipe.get("voice_swap_spare") == "vocoder":
        # The judges of the swapped audio hear a waveform, and the cheapest way to please them is in the layers that
        # draw the waveform (measured: 10-13 dB more energy above 6 kHz, heard as noise). The vocoder has no voice
        # input: who speaks is decided before it. So their gradient passes through the vocoder but does not train it.
        chosen = [p for name, p in system.model.named_parameters() if not name.startswith("vocoder.") and p.requires_grad]
        gradients = torch.autograd.grad(sum(swap_terms), chosen, allow_unused=True, retain_graph=True)
        extra += [(p, g) for p, g in zip(chosen, gradients)]
    elif swap_terms:
        loss = loss + sum(swap_terms)
    if step >= recipe["gan_start"]:
        wave = auxiliary["wave"]
        fake, real, index = crops(wave, batch["wave"], batch["frame_lengths"] * system.model.config.hop, recipe["crop_samples"], recipe["crops"])
        critic_optimizer.zero_grad(set_to_none=True)
        d_loss = discriminator_loss(critics(real), critics(fake.detach()))
        swap_gan = recipe.get("voice_swap_gan", 0.0) if spoken is not None else 0.0
        if swap_gan > 0:
            # The swapped audio has no recording, so no spectral term holds it; the critics are the only ones who
            # can say that it does not sound recorded. They learn it as generated audio, and the generator below
            # must pass them with it too.
            swapped_crops = crops(spoken[0], spoken[0], spoken[1], recipe["crop_samples"], recipe["crops"])[0]
            seen = critics(swapped_crops.detach())
            d_loss = d_loss + sum(f.square().mean() for f, _ in seen) / len(seen)
        d_loss.backward()
        nn.utils.clip_grad_norm_(critics.parameters(), 10, error_if_nonfinite=True)
        critic_optimizer.step()
        critics.requires_grad_(False)
        try:
            with torch.no_grad():
                real_features = critics(real)
            adversarial, matching = generator_gan_loss(real_features, critics(fake))
            gan = adversarial + recipe["feature_matching"] * matching
            # Fixed weights cannot balance these terms: measured at the waveform, the
            # adversarial gradient was under 1% of the spectral one, i.e. switched off.
            # Scale the GAN term so that, inside the windows the critics saw, its
            # gradient is ``gan_ratio`` times the reconstruction gradient.
            reconstruction_gradient = torch.autograd.grad(auxiliary["reconstruction"], wave, retain_graph=True)[0].gather(1, index)
            gan_gradient = torch.autograd.grad(gan, wave, retain_graph=True)[0].gather(1, index)
            ramp = min(1.0, (step - recipe["gan_start"] + 1) / max(recipe["gan_ramp"], 1))
            scale = (recipe["gan_ratio"] * ramp * reconstruction_gradient.norm() / gan_gradient.norm().clamp_min(1e-12))
            scale = scale.clamp(max=recipe["gan_scale_max"]).detach()
            loss = loss + scale * gan
            metrics.update(discriminator=d_loss, adversarial=adversarial, feature_matching=matching, gan_scale=scale)
            if swap_gan > 0:
                outputs = critics(swapped_crops)
                swap_adversarial = sum((f - 1).square().mean() for f, _ in outputs) / len(outputs)
                swap_gan_norm = torch.autograd.grad(swap_adversarial, spoken[0], retain_graph=True)[0].norm()
                swap_gan_scale = (swap_gan * spoken[2] * reconstruction_norm / swap_gan_norm.clamp_min(1e-12)).clamp(max=recipe["gan_scale_max"]).detach()
                loss = loss + swap_gan_scale * swap_adversarial
                metrics.update(swap_adversarial=swap_adversarial, swap_gan_scale=swap_gan_scale)
            loss.backward()
        finally:
            critics.requires_grad_(True)
    else:
        loss.backward()
    for parameter, gradient in extra:
        if gradient is not None:
            parameter.grad = gradient if parameter.grad is None else parameter.grad + gradient
    grad = nn.utils.clip_grad_norm_(system.parameters(), recipe["grad_clip"], error_if_nonfinite=True)
    optimizer.step()
    return {**{k: float(v.detach()) for k, v in metrics.items()}, "loss": float(loss.detach()), "grad_norm": float(grad),
            "frames": int(batch["frame_lengths"].sum()), "utterances": len(batch["frame_lengths"])}


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def export_model(model, path, step, annotation=None):
    atomic_save({"format_version": CHECKPOINT_FORMAT, "config": model.config.to_dict(), "step": step,
                 "frontend": {**frontend_identity(), "fingerprint": frontend_fingerprint()}, "annotation": annotation,
                 "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, path)


def load_compatible(module, state):
    """Load weights for a branched run. A tensor that grew (same rank, every
    dimension at least as large) keeps the old values in its leading block and
    its fresh initialisation elsewhere. Returns what was not an exact copy."""
    current = module.state_dict()
    report = {"grown": [], "new": [], "dropped": sorted(set(state) - set(current))}
    for name, tensor in current.items():
        if name not in state:
            report["new"].append(name)
        elif state[name].shape == tensor.shape:
            current[name] = state[name]
        elif state[name].ndim == tensor.ndim and all(a <= b for a, b in zip(state[name].shape, tensor.shape)):
            merged = tensor.clone()
            merged[tuple(slice(0, size) for size in state[name].shape)] = state[name]
            current[name] = merged
            report["grown"].append(name)
        else:
            raise ValueError(f"cannot branch: {name} changed shape from {tuple(state[name].shape)} to {tuple(tensor.shape)}")
    module.load_state_dict(current)
    return report


def balanced_indices(dataset, limit):
    """Stable round-robin over voices, independent of manifest order."""
    groups = defaultdict(list)
    for i, row in enumerate(dataset.rows):
        groups[row["speaker"]].append(i)
    limit = min(max(limit, len(groups)), len(dataset.rows))
    selected = []
    for offset in range(limit):
        for voice in sorted(groups):
            if offset < len(groups[voice]):
                selected.append(groups[voice][offset])
                if len(selected) == limit:
                    return selected
    return selected


def check_leakage(train, validation):
    ids = {r["id"] for r in train.rows}
    texts = defaultdict(list)
    for row in train.rows:
        texts[row["text_hash"]].append(row["id"])
    collisions = []
    for row in validation.rows:
        if row["id"] in ids or row["text_hash"] in texts:
            collisions.append({"validation_id": row["id"], "train_ids": texts.get(row["text_hash"], [])[:3], "text": row.get("text", "")[:160]})
            if len(collisions) == 5:
                break
    if collisions:
        raise ValueError("train/validation leakage; split by sentence/text_id across BOTH voices. Examples: " + json.dumps(collisions, ensure_ascii=False))


@torch.no_grad()
def validate(system, dataset, indices, device, weights=WEIGHTS, batch_size=8, prepare=None):
    """Held-out metrics on a fixed balanced subset.

    ``teacher_forced`` conditions the decoder on recorded prosody, ``predicted``
    on the model's own; both use recorded durations and pitch for the oscillator
    so the spectra are comparable with the recording. Durations, pauses, pitch
    and voicing errors are those of the free-running predictors. This is a
    training monitor; pronunciation is judged separately with ASR and by listening.
    """
    system.eval()
    order = sorted(indices, key=lambda i: dataset.lengths[i])
    totals, weight = defaultdict(float), 0
    for start in range(0, len(order), batch_size):
        batch = collate([dataset[i] for i in order[start:start + batch_size]], device)
        if prepare is not None:
            batch = prepare(batch)
        size = len(batch["frame_lengths"])
        for name, probability in (("teacher_forced", 1.0), ("predicted", 0.0)):
            _, metrics, _ = system.objective(batch, probability, weights, random_phase=False)
            totals[f"validation_{name}_mel"] += float(metrics["mel"]) * size
            totals[f"validation_{name}_stft"] += float(metrics["stft"]) * size
        for key in ("envelope_spread_ratio", "pulse_shape_ratio", "duration", "pause_accuracy", "pause_length_ratio", "pitch_error_semitones", "pitch_spread_ratio", "voicing_accuracy",
                    "duration_length_ratio", "duration_length_error"):
            totals["validation_" + key] += float(metrics[key]) * size
        weight += size
    system.train()
    return {key: value / weight for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="Annotation manifest (train.jsonl)")
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--batch-frames", type=int, default=9000, help="Padded acoustic frames per batch")
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--lr-half-life", type=float, default=100000)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--weights", type=json.loads, default={}, help="JSON overrides for the loss weights, e.g. '{\"mel\": 5}'")
    parser.add_argument("--gan-start", type=int, default=8000)
    parser.add_argument("--gan-ratio", type=float, default=0.7, help="Adversarial gradient as a fraction of the reconstruction gradient at the waveform")
    parser.add_argument("--gan-ramp", type=int, default=3000, help="Steps over which the adversarial term fades in while the critics warm up")
    parser.add_argument("--feature-matching", type=float, default=30.0, help="Feature-matching weight inside the adversarial term")
    parser.add_argument("--gan-scale-max", type=float, default=2000.0)
    parser.add_argument("--crop-samples", type=int, default=8192)
    parser.add_argument("--crops", type=int, default=2, help="Discriminator windows per utterance")
    parser.add_argument("--teacher-hold", type=int, default=3000, help="Steps with recorded prosody conditioning only")
    parser.add_argument("--teacher-ramp", type=int, default=7000)
    parser.add_argument("--teacher-final", type=float, default=0.0, help="Share of utterances still conditioned on recorded prosody "
                        "after the ramp (0 = the decoder sees only what it gets at inference)")
    parser.add_argument("--subset", type=int, help="Train on the first N utterances (balanced by voice): memorisation check")
    parser.add_argument("--validation-size", type=int, default=32)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--keep-every", type=int, default=10000, help="Keep a numbered checkpoint at this interval and at the GAN boundary")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--max-seconds", type=float, default=3600, help="Wall-time cap per invocation; save and exit at a step boundary")
    parser.add_argument("--deadline-file", type=Path, help="Budget JSON with an absolute 'deadline'; training saves and exits before it")
    parser.add_argument("--deadline-margin", type=float, default=300)
    parser.add_argument("--resume", type=Path, help="Continue the same run exactly (same recipe, data and configuration)")
    parser.add_argument("--init-from", type=Path, help="Start a NEW run from another run's checkpoint with a changed recipe: "
                        "weights, step counter and already-trained critics are taken over; the data order starts fresh")
    parser.add_argument("--new-data", action="store_true", help="With --init-from: the checkpoint comes from a different annotation "
                        "run or front end (same symbol inventory)")
    parser.add_argument("--stop-file", type=Path, help="Save and exit after a step when this file appears")
    parser.add_argument("--silent-pauses", action="store_true", help="Pause frames are unvoiced whatever the pitch tracker "
                        "says (it reports its lowest pitch in room noise); for recordings of real readers")
    parser.add_argument("--pitch-outliers", type=float, default=0.0, help="Voiced frames further than this (log pitch) from "
                        "the median of the clip's spoken frames keep their voicing but their pitch is not trusted; 0.55 for real readers")
    parser.add_argument("--trim-edges", type=int, nargs=2, default=None, metavar=("LEAD", "TAIL"),
                        help="Keep this many frames of the silence before and after each clip and cut the rest")
    parser.add_argument("--recorded-voicing", action="store_true", help="Use the pitch tracker's voicing as it is, "
                        "without marking vowel frames voiced")
    parser.add_argument("--voice-anchor", help="'own': every condition is pulled to its own recordings. Or the condition whose recordings define the voice, e.g. anna_sr: every condition gets "
                        "a pitch offset to its median pitch and, with --voice-ratio, is pulled to its speaker embedding")
    parser.add_argument("--voice-ratio", type=float, default=0.0, help="Speaker-similarity gradient as a fraction of the "
                        "reconstruction gradient at the waveform (0 = no such loss)")
    parser.add_argument("--voice-start", type=int, default=8000)
    parser.add_argument("--voice-ramp", type=int, default=3000)
    parser.add_argument("--voice-scale-max", type=float, default=2000.0)
    parser.add_argument("--voices", type=Path, help="Voice cloning: speaker embeddings of the clips of cloned voices "
                        "(scripts/voice_vectors.py); needs voice_dim in the configuration")
    parser.add_argument("--voice-mix", type=float, default=0.3, help="With --voices: how often a table-voice row is given the "
                        "speaker embedding of its voice instead of the table row")
    parser.add_argument("--voice-swap", type=float, default=0.0, help="With --voices and --voice-ratio: sentences of the table voices in "
                        "languages no cloned voice recorded are spoken once more through a random cloned voice, and the speaker "
                        "embedding of that audio is pulled to the cloned voice. Gradient as a fraction of the reconstruction gradient")
    parser.add_argument("--voice-swap-scope", choices=("all", "voice"), default="all", help="What --voice-swap trains: the whole model, or "
                        "only the layers that turn a speaker embedding into the voice (the layers that pronounce stay as they are)")
    parser.add_argument("--voice-swap-rows", type=int, default=8, help="Rows of a batch spoken once more for --voice-swap")
    parser.add_argument("--voice-swap-targets", type=Path, help="With --voice-swap: the cloned voices in other languages "
                        "(scripts/language_vectors.py). Where voices have clips in the language of a swapped row, the row is "
                        "pulled to the voice as it sounds in that language")
    parser.add_argument("--voice-swap-clean", type=int, default=-1, help="With --voice-swap-targets: rows that are still compared "
                        "with a voice in another language are compared without what the language adds to a speaker embedding: "
                        "0 = the mean shift of every language, N = and the N main directions of single voices; -1 = off")
    parser.add_argument("--voice-swap-second", type=Path, help="With --voice-swap-targets: the same voices as a second speaker "
                        "network hears them (scripts/language_vectors.py --judge ecapa). Rows with the voice in their own "
                        "language as the target are judged by that network too")
    parser.add_argument("--voice-swap-second-ratio", type=float, default=0.3, help="Gradient of the second judge as a fraction of "
                        "the reconstruction gradient")
    parser.add_argument("--voice-swap-second-model", type=Path, help="Folder with the files of the second speaker network")
    parser.add_argument("--voice-swap-gan", type=float, default=0.0, help="With --voice-swap: the critics judge the swapped audio "
                        "too (it has no recording, so nothing else says how it must sound). Gradient of that term at the "
                        "waveform as a fraction of the reconstruction gradient")
    parser.add_argument("--voice-swap-spare", choices=("nothing", "vocoder"), default="nothing", help="With --voice-swap: layers "
                        "the judges of the swapped audio (voice, second judge, content) do not train")
    parser.add_argument("--voice-swap-balance", type=float, default=0.0, help="With --voice-swap: the swapped audio keeps the spread "
                        "of energy over the spectrum that the same sentence has in the recorded voice, moved by the difference of "
                        "the two voices (--voice-swap-balance-file), within --voice-swap-balance-margin. Weight: what gives the plain "
                        "distance this fraction of the reconstruction gradient")
    parser.add_argument("--voice-swap-balance-margin", type=float, default=3.0, help="dB a band of a swapped row may be off before "
                        "--voice-swap-balance acts")
    parser.add_argument("--voice-swap-balance-file", type=Path, help="File from scripts/voice_balance.py")
    parser.add_argument("--voice-swap-balance-from", type=Path, help="Instead of --voice-swap-balance-file: a checkpoint (the one the "
                        "run started from). That model, frozen, speaks the swapped rows too and is the measure")
    parser.add_argument("--voice-swap-content", type=float, default=0.0, help="With --voice-swap: a frozen phoneme recogniser must "
                        "hear in the swapped audio what it hears in the recording of the sentence. Gradient as a fraction of the "
                        "reconstruction gradient")
    parser.add_argument("--no-preload", action="store_true", help="Load feature files lazily instead of before the first step")
    args = parser.parse_args()
    if min(args.steps, args.batch_frames, args.max_batch, args.save_every, args.keep_every, args.log_every, args.crops, args.gan_ramp) < 1:
        parser.error("steps, batch limits and intervals must be positive")
    if args.max_seconds <= 0 or args.learning_rate <= 0 or args.lr_half_life <= 0 or not 0 <= args.teacher_final <= 1:
        parser.error("time cap, learning rate and half life must be positive; teacher_final in [0, 1]")
    if set(args.weights) - set(WEIGHTS) - {"pitch_swing", "envelope_spread", "pulse_shape"} or min(args.gan_ratio, args.feature_matching, args.gan_scale_max) < 0:
        parser.error(f"--weights may only override {sorted(WEIGHTS)}; GAN settings must be non-negative")
    if args.resume and args.init_from:
        parser.error("--init-from starts a new run; --resume continues one")

    # The budget file is re-read while training so a deliberate extension (or cut) takes effect.
    budget = {"deadline": math.inf, "checked": time.time()}
    if args.deadline_file:
        budget["deadline"] = float(json.loads(args.deadline_file.read_text())["deadline"]) - args.deadline_margin

    def deadline():
        if args.deadline_file and time.time() - budget["checked"] > 30:
            budget["checked"] = time.time()
            try:
                budget["deadline"] = float(json.loads(args.deadline_file.read_text())["deadline"]) - args.deadline_margin
            except (OSError, ValueError, KeyError):
                pass    # keep the last valid deadline while the file is being rewritten
        return budget["deadline"]
    if time.time() >= deadline():
        raise SystemExit("the cloud budget deadline has passed (or is too close); not starting")
    c = Config.from_dict(json.loads(args.config.read_text())) if args.config else Config()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    train = AnnotatedDataset(args.train, c, voiced_vowels=not args.recorded_voicing, silent_pauses=args.silent_pauses, edge_frames=args.trim_edges, pitch_outliers=args.pitch_outliers)
    validation = AnnotatedDataset(args.validation, c, voiced_vowels=not args.recorded_voicing, silent_pauses=args.silent_pauses, edge_frames=args.trim_edges, pitch_outliers=args.pitch_outliers)
    check_leakage(train, validation)
    if train.annotation != validation.annotation:
        raise ValueError("train and validation manifests come from different annotation runs")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError("output directory is not empty; use --resume or a new directory")
    pool = balanced_indices(train, args.subset) if args.subset else list(range(len(train)))
    validation_indices = balanced_indices(validation, args.validation_size)
    if not args.no_preload:
        train.preload(pool)
        validation.preload(validation_indices)
    voice = None
    if args.voice_anchor:
        # A condition (every condition is pulled to it) or a language: then each voice
        # is pulled to its own recordings in that language (anna_* to anna_sr, ...).
        from .text import LANGUAGES, voice_of
        if args.voice_anchor == "own":
            # Readers recorded in one language each: a condition is pulled to its own recordings, and a condition
            # without recordings (a voice in a language it never spoke) to that voice's condition with most clips.
            clips = defaultdict(int)
            for i in pool:
                clips[train.rows[i]["speaker"]] += 1
            home = {}
            for name in sorted(clips, key=clips.get):
                home[voice_of(name)] = name
            targets = [c.speakers.index(name if name in clips else home[voice_of(name)]) if name in clips or voice_of(name) in home else None
                       for name in c.speakers]
        else:
            targets = [c.speakers.index(f"{voice_of(name)}_{args.voice_anchor}" if args.voice_anchor in LANGUAGES else args.voice_anchor)
                       if (f"{voice_of(name)}_{args.voice_anchor}" if args.voice_anchor in LANGUAGES else args.voice_anchor) in c.speakers else None
                       for name in c.speakers]
        if None in targets:
            parser.error(f"--voice-anchor must be 'own', a language every voice has, or one of {c.speakers}")
        # Median recorded pitch per condition, over measured voiced frames of the training data.
        values = defaultdict(list)
        for i in pool:
            item = train[i]
            values[item["speaker"]].append(item["prosody"][:, 0][(item["prosody"][:, 1] > 0.5) & (item["pitch_trusted"] > 0.5)])
        median = {speaker: float(torch.cat(parts).median()) for speaker, parts in values.items()}
        offsets = tuple(round(median[target] - median.get(number, median[target]), 4) if target in median else 0.0
                        for number, target in enumerate(targets))
        if c.pitch_offsets and c.pitch_offsets != offsets:
            raise ValueError("the configuration already holds other pitch offsets")
        c = replace(c, pitch_offsets=offsets)
        print(json.dumps({"median_log_pitch": {c.speakers[k]: round(v, 4) for k, v in sorted(median.items())}, "pitch_offsets": offsets}), flush=True)
        if args.voice_ratio > 0:
            from .voice import VoiceLoss
            voice = VoiceLoss(c.sample_rate).to(args.device)
            recordings = {}
            for target in sorted(set(targets)):
                chosen = [i for i in pool if train.rows[i]["speaker"] == c.speakers[target] and train.lengths[i] * c.hop >= 4 * c.sample_rate]
                recordings[target] = [train[i]["wave"].to(args.device) for i in chosen[::max(len(chosen) // 200, 1)][:200]]
            voice.set_anchor([recordings[target] for target in targets])
    book = None
    if args.voices:
        book = VoiceBook(args.voices, args.device)
        if book.size != c.voice_dim:
            parser.error(f"--voices holds embeddings of size {book.size}, the configuration has voice_dim {c.voice_dim}")
    book_generator = torch.Generator().manual_seed(args.seed + 17)

    swap_to, content, second, balance, table_colour, reference = None, None, None, None, None, None
    if args.voice_swap > 0:
        if book is None or voice is None:
            parser.error("--voice-swap needs --voices and a voice loss (--voice-anchor, --voice-ratio)")
        from .text import language_of, voice_of
        # Cloned rows only: the book may also hold clips of table voices (voice_vectors.py --table), see VoiceBook.condition.
        cloned = [train.rows[i]["speaker"] for i in pool if train.rows[i]["id"] in book.rows and train.rows[i]["id"].startswith("klon_")]
        names, covered = {voice_of(name) for name in cloned}, {language_of(name) for name in cloned}
        if len(names) != 1:
            parser.error(f"--voice-swap needs the rows of cloned voices under one voice name, found {sorted(names)}")
        clone = names.pop()
        # For every condition of a table voice: the condition a cloned voice speaks that language through, or -1.
        swap_to = torch.tensor([c.speakers.index(f"{clone}_{language_of(name)}")
                                if voice_of(name) != clone and language_of(name) not in covered and f"{clone}_{language_of(name)}" in c.speakers else -1
                                for name in c.speakers], device=args.device)
        from .text import LANGUAGES
        language_index = torch.tensor([LANGUAGES.index(language_of(name)) for name in c.speakers])
        elsewhere = None
        if args.voice_swap_targets:
            elsewhere = book.other_languages(args.voice_swap_targets)
            if args.voice_swap_clean >= 0:
                voice.nuisance = elsewhere["nuisance"][:elsewhere["shifts"] + args.voice_swap_clean].float().to(args.device)
        elif args.voice_swap_clean >= 0:
            parser.error("--voice-swap-clean needs --voice-swap-targets")
        if args.voice_swap_second:
            if elsewhere is None or args.voice_swap_scope != "all" or not args.voice_swap_second_model:
                parser.error("--voice-swap-second needs --voice-swap-targets and --voice-swap-second-model, and trains the whole model")
            from .voice import SecondVoiceLoss
            book.second_judge(args.voice_swap_second)
            second = SecondVoiceLoss(c.sample_rate, args.voice_swap_second_model).to(args.device)
        if args.voice_swap_content > 0:
            if args.voice_swap_scope != "all":
                parser.error("--voice-swap-content trains the whole model: not with --voice-swap-scope voice")
            from .voice import ContentLoss
            content = ContentLoss(c.sample_rate).to(args.device)
        if args.voice_swap_balance > 0:
            if bool(args.voice_swap_balance_file) == bool(args.voice_swap_balance_from):
                parser.error("--voice-swap-balance needs --voice-swap-balance-file or --voice-swap-balance-from")
            from .losses import BalanceLoss
        if args.voice_swap_balance > 0 and args.voice_swap_balance_from:
            balance = BalanceLoss(c.sample_rate).to(args.device)
        elif args.voice_swap_balance > 0:
            stored = book.balance(args.voice_swap_balance_file)
            balance = BalanceLoss(c.sample_rate, stored["bands"]).to(args.device)
            # For every condition: its table voice in the language the cloned voices were recorded in.
            homes = [f"{voice_of(name)}_{stored['home']}" for name in c.speakers]
            missing = sorted({home for home, target in zip(homes, swap_to.tolist()) if target >= 0 and home not in stored["table"]})
            if missing:
                parser.error(f"the balance file has no table voice {missing}")
            table_colour = torch.stack([stored["table"].get(home, torch.zeros(stored["bands"])).float() for home in homes]).to(args.device)
        print(json.dumps({"voice_swap": args.voice_swap, "clone_languages": sorted(covered),
                          "swapped_conditions": [name for name, target in zip(c.speakers, swap_to.tolist()) if target >= 0],
                          "same_language_targets": {LANGUAGES[k]: len(v) for k, v in book.speaking.items()},
                          "cleaned_directions": None if voice.nuisance is None else len(voice.nuisance),
                          "content": args.voice_swap_content, "second_judge": args.voice_swap_second_ratio if second is not None else None,
                          "balance": args.voice_swap_balance}), flush=True)

    def with_voices(batch, generator, mix):
        if book is not None:
            batch["voice"], batch["voice_target"] = book.condition(batch["ids"], generator, batch["speakers"],
                                                                   voice.anchor if voice is not None else None, mix)
        if swap_to is not None:
            wanted = swap_to[batch["speakers"]]
            rows = (wanted >= 0).nonzero()[:, 0]
            rows = rows[torch.randperm(len(rows), generator=generator)[:args.voice_swap_rows].to(rows.device)]
            if len(rows):
                size = int(batch["token_lengths"][rows].max())
                given, target, same, owners, *judged_twice = book.stranger(language_index[wanted[rows].cpu()], generator)
                batch["swap"] = {"tokens": batch["tokens"][rows, :size], "stress": batch["stress"][rows, :size], "durations": batch["durations"][rows, :size],
                                 "token_lengths": batch["token_lengths"][rows], "speakers": wanted[rows], "voice": given, "voice_target": target,
                                 "clean": ~same, "wave": batch["wave"][rows], "frame_lengths": batch["frame_lengths"][rows]}
                if judged_twice:
                    batch["swap"]["second_target"] = judged_twice[0]
                if balance is not None:
                    batch["swap"].update(rows=rows, shift=book.colour[owners] - table_colour[batch["speakers"][rows]] if table_colour is not None else 0.0)
        return batch
    system, critics = TrainingSystem(c).to(args.device), Discriminators().to(args.device)
    if balance is not None and args.voice_swap_balance_from:
        reference = TrainingSystem(c).to(args.device)
        load_compatible(reference, torch.load(args.voice_swap_balance_from, map_location=args.device, weights_only=True)["system"])
        reference.requires_grad_(False)
        reference.train()        # as the model that learns: the same dropout and chunking at random, so no gap between the two
    count = sum(p.numel() for p in system.model.parameters())
    if count > 5_000_000:
        raise ValueError(f"inference parameter budget exceeded: {count:,}")
    optimizer = torch.optim.AdamW(system.parameters(), lr=args.learning_rate, betas=(0.8, 0.99), weight_decay=0.01)
    critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=args.learning_rate, betas=(0.8, 0.99), weight_decay=0.0)
    sampler = BucketSampler([train.lengths[i] for i in pool], args.batch_frames, args.max_batch, args.seed)
    fingerprints = [train.fingerprint, validation.fingerprint]
    recipe = {key: getattr(args, key) for key in ("batch_frames", "max_batch", "learning_rate", "warmup", "lr_half_life", "grad_clip",
                                                   "gan_start", "gan_ratio", "gan_ramp", "feature_matching", "gan_scale_max",
                                                   "crop_samples", "crops", "teacher_hold", "teacher_ramp", "teacher_final",
                                                   "subset", "validation_size", "seed",
                                                   "voice_anchor", "voice_ratio", "voice_start", "voice_ramp", "voice_scale_max")}
    recipe["voiced_vowel_targets"] = not args.recorded_voicing
    if args.silent_pauses or args.trim_edges:          # absent in the recipes of the runs before these options
        recipe["silent_pauses"], recipe["trim_edges"] = args.silent_pauses, args.trim_edges
    if args.pitch_outliers:
        recipe["pitch_outliers"] = args.pitch_outliers
    if args.voices:
        recipe.update(voices=str(args.voices), voice_mix=args.voice_mix)
    if args.voice_swap > 0:
        recipe.update(voice_swap=args.voice_swap, voice_swap_rows=args.voice_swap_rows)
        if args.voice_swap_scope != "all":
            recipe.update(voice_swap_scope=args.voice_swap_scope)
        if args.voice_swap_targets:
            recipe.update(voice_swap_targets=str(args.voice_swap_targets), voice_swap_clean=args.voice_swap_clean)
        if args.voice_swap_content > 0:
            recipe.update(voice_swap_content=args.voice_swap_content)
        if args.voice_swap_second:
            recipe.update(voice_swap_second=args.voice_swap_second_ratio, voice_swap_second_targets=str(args.voice_swap_second))
        if args.voice_swap_gan > 0:
            recipe.update(voice_swap_gan=args.voice_swap_gan)
        if args.voice_swap_balance > 0:
            recipe.update(voice_swap_balance=args.voice_swap_balance, voice_swap_balance_margin=args.voice_swap_balance_margin,
                          **({"voice_swap_balance_from": str(args.voice_swap_balance_from)} if args.voice_swap_balance_from
                             else {"voice_swap_balance_file": str(args.voice_swap_balance_file)}))
        if args.voice_swap_spare != "nothing":
            recipe.update(voice_swap_spare=args.voice_swap_spare)
    recipe["weights"] = {**WEIGHTS, **{key: float(value) for key, value in args.weights.items()}}
    recipe["branched_from"] = None
    step = 0

    def compatible(state, what, same_data=True):
        if state.get("format_version") != CHECKPOINT_FORMAT:
            raise ValueError(f"checkpoint predates phoneme tokens and supervised durations (format < 4); it cannot be {what}")
        if same_data and (state["frontend"] != frontend_fingerprint() or state["annotation"] != train.annotation):
            raise ValueError("checkpoint was trained with a different front end or annotation run "
                             "(branch with --init-from and --new-data to fine-tune on new annotations)")
        saved, current = dict(state["config"]), c.to_dict()
        # Same weights either way: a branch may turn streaming on.
        saved["chunk_words"] = current["chunk_words"] if what == "branched" else saved.get("chunk_words", 0)
        # A branch may add voice cloning (the projections of the speaker embedding are new modules).
        saved["voice_dim"] = current["voice_dim"] if what == "branched" else saved.get("voice_dim", 0)
        if what == "branched" and "voice_hidden" in current and not dict(state["config"]).get("voice_dim", 0):
            saved["voice_hidden"] = current["voice_hidden"]      # the projections are new modules of the branch
        saved["pitch_filter"] = current["pitch_filter"] if what == "branched" else saved.get("pitch_filter", 0)      # a branch may add the pitch filter
        if what == "branched" and saved["stress_levels"] <= current["stress_levels"]:
            saved["stress_levels"] = current["stress_levels"]      # a branch may add stress levels; load_compatible grows the table
        if what == "branched":
            # A branch may add languages: new phonemes at the end of the inventory and new voice conditions at the
            # end of the speaker list (load_compatible grows the tables; the new rows start untrained).
            count = len(saved["speakers"])
            if saved["vocab_size"] <= current["vocab_size"] and list(saved["speakers"]) == list(current["speakers"])[:count]:
                saved.update(vocab_size=current["vocab_size"], speakers=current["speakers"], pitch_offsets=current.get("pitch_offsets"))
        if saved != current:
            raise ValueError("checkpoint was trained with a different model configuration")
    if args.resume:
        state = torch.load(args.resume, map_location=args.device, weights_only=True)
        compatible(state, "resumed")
        recipe["branched_from"] = state["recipe"].get("branched_from")
        if state["datasets"] != fingerprints or state["recipe"] != recipe:
            raise ValueError("resume recipe or dataset mismatch (use --init-from to branch a new run with a changed recipe)")
        system.load_state_dict(state["system"])
        critics.load_state_dict(state["critics"])
        optimizer.load_state_dict(state["optimizer"])
        critic_optimizer.load_state_dict(state["critic_optimizer"])
        sampler.load_state(state["sampler"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if str(args.device).startswith("cuda") and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda_rng"]])
        step = state["step"]
    elif args.init_from:
        state = torch.load(args.init_from, map_location=args.device, weights_only=True)
        # The symbol inventory is fixed (vocabulary size is part of the configuration),
        # so a checkpoint can be fine-tuned on another annotation run or front end.
        compatible(state, "branched", same_data=not args.new_data)
        step = state["step"]
        loaded = load_compatible(system, state["system"])
        # Critics that have already been trained are taken over, otherwise a branch
        # in the adversarial phase would hand full-strength gradients from untrained
        # critics to the generator. Optimizer moments are kept when no tensor changed.
        loaded["critics"] = step > state["recipe"]["gan_start"]
        if loaded["critics"]:
            critics.load_state_dict(state["critics"])
            critic_optimizer.load_state_dict(state["critic_optimizer"])
        loaded["optimizer"] = not loaded["grown"] and not loaded["new"] and not loaded["dropped"]
        if loaded["optimizer"]:
            optimizer.load_state_dict(state["optimizer"])
        recipe["branched_from"] = {"step": step, "recipe": state["recipe"], "datasets": state["datasets"], "loaded": loaded}
        if args.new_data:
            recipe["branched_from"].update(frontend=state["frontend"], annotation=state["annotation"])
    if step >= args.steps:
        raise ValueError("checkpoint already reached requested total steps")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(c.to_dict(), indent=2) + "\n")
    (args.output / "recipe.json").write_text(json.dumps({**recipe, "annotation": train.annotation, "frontend": frontend_fingerprint(),
                                                         "train_utterances": len(pool), "datasets": fingerprints}, indent=2) + "\n")
    print(json.dumps({"inference_parameters": count, "training_only_parameters": sum(p.numel() for p in system.mel_head.parameters())
                      + sum(p.numel() for p in critics.parameters()), "train_utterances": len(pool), "start_step": step,
                      "branched": bool(args.init_from), "resumed": bool(args.resume)}), flush=True)
    start = time.monotonic()
    system.train()

    def snapshot():
        return {"format_version": CHECKPOINT_FORMAT, "config": c.to_dict(), "frontend": frontend_fingerprint(), "annotation": train.annotation,
                "step": step, "datasets": fingerprints, "recipe": recipe, "system": system.state_dict(), "critics": critics.state_dict(),
                "optimizer": optimizer.state_dict(), "critic_optimizer": critic_optimizer.state_dict(), "sampler": sampler.state(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if str(args.device).startswith("cuda") else None}
    if step == args.gan_start and not args.resume:
        atomic_save(snapshot(), args.output / f"step-{step:08d}.pt")
    window, seen, window_steps, window_start = defaultdict(float), defaultdict(int), 0, time.monotonic()
    while step < args.steps:
        batch = with_voices(collate([train[pool[i]] for i in sampler.next()], args.device), book_generator, args.voice_mix)
        metrics = optimize_step(system, critics, optimizer, critic_optimizer, batch, step, recipe, voice, content, second, balance, reference)
        step += 1
        for key, value in metrics.items():
            window[key] += value
            seen[key] += 1
        window_steps += 1
        elapsed = time.monotonic() - start
        should_stop = (elapsed >= args.max_seconds or step == args.steps or time.time() >= deadline()
                       or (args.stop_file is not None and args.stop_file.exists()))
        retain = step == args.gan_start or step % args.keep_every == 0
        save = step % args.save_every == 0 or should_stop or retain
        if step % args.log_every == 0 or save:
            if str(args.device).startswith("cuda"):
                torch.cuda.synchronize()
            seconds = time.monotonic() - window_start
            record = {key: (value if key in ("frames", "utterances") else value / seen[key]) for key, value in window.items()}
            record.update(step=step, elapsed_seconds=elapsed, steps_per_second=window_steps / max(seconds, 1e-9),
                          audio_seconds_per_second=window["frames"] * c.hop / c.sample_rate / max(seconds, 1e-9),
                          learning_rate=optimizer.param_groups[0]["lr"])
            if save:
                fixed = torch.Generator().manual_seed(0)
                record.update(validate(system, validation, validation_indices, args.device, recipe["weights"],
                                       prepare=lambda batch: with_voices(batch, fixed, 0.0)))
                state = snapshot()
                atomic_save(state, args.output / "last.pt")
                export_model(system.model, args.output / "inference.pt", step, train.annotation)
                if retain:
                    atomic_save(state, args.output / f"step-{step:08d}.pt")
                    if step % 50000 == 0:          # a model to listen to at this step
                        export_model(system.model, args.output / f"inference-{step:08d}.pt", step, train.annotation)
            with (args.output / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            window, seen, window_steps, window_start = defaultdict(float), defaultdict(int), 0, time.monotonic()
        if should_stop:
            break


if __name__ == "__main__":
    main()
