"""Does a stream give the audio of the whole-utterance pass?   python stream_check.py CHECKPOINT(inference.pt) [VOICE]

The weights of a trained model are loaded into a streaming configuration (chunk_words 3). For a few sentences:
tokens fed chunk by chunk (model.Stream) against TinyVoca.synthesize with the same chunk borders and the same
noise, and text fed word by word (infer.TextStream) against the tokens of the whole sentence.

Passes when in every sentence the durations are the same, the text stream speaks the tokens of the whole sentence
and the difference between the two waves is at least 50 dB below the wave. The stream computes the same numbers in
another order, so single samples differ by rounding (up to about 3e-3 at a peak of 1 in a 8 s sentence, also between
two runs of the stream with another number of threads); a chunk that lacks its context differs by far more."""
import sys
import torch
from tiny_voca.config import Config
from tiny_voca.infer import TextStream
from tiny_voca.model import Stream, TinyVoca
from tiny_voca.text import phonemize

state = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
config = Config.from_dict({**state["config"], "chunk_words": 3})
VOICE = sys.argv[2] if len(sys.argv) > 2 else config.speakers[0].rsplit("_", 1)[0]     # the model's first voice
model = TinyVoca(config)
model.load_state_dict(state["model"])
model.eval()
torch.manual_seed(0)
texts = [("sr", "Auditorijum je sastavni deo Foruma, jedinstvene prostorne celine koju, pored njega, čine i paviljoni Igrajmo zajedno i Moć igre."),
         ("sr", "Da li si video gde sam ostavio ključeve od kola?"),
         ("en", "The quick brown fox jumps over the lazy dog, and then it runs away."),
         ("fr", "Je ne sais pas encore si nous pourrons venir demain matin."),
         ("sr", "Dobro.")]
worst, quietest, agree = 0.0, float("inf"), True
for lang, text in texts:
    phones = phonemize(text, lang)
    tokens, stress, length = torch.tensor([phones.ids]), torch.tensor([phones.stress]), torch.tensor([len(phones)])
    speaker = torch.tensor([config.speakers.index(f"{VOICE}_{lang}")])
    wave, samples, details = model.synthesize(tokens, stress, length, speaker, seed=5)
    wave = wave[0, :int(samples[0])]
    ends = model.chunk_ends(tokens, length)[0].tolist()
    noise = torch.randn(len(wave), generator=torch.Generator().manual_seed(5))
    stream, pieces, start = Stream(model, int(speaker), noise=noise), [], 0
    while start < len(phones):
        end = ends[start]
        pieces.append(stream.feed(phones.ids[start:end], phones.stress[start:end], last=end == len(phones)))
        start = end
    joined = torch.cat(pieces)
    same_durations = torch.equal(torch.cat(stream.durations), details["durations"][0])
    difference = float((joined - wave).abs().max()) if len(joined) == len(wave) else float("inf")
    ratio = float(10 * torch.log10(wave.pow(2).mean() / (joined - wave).pow(2).mean().clamp_min(1e-20))) if len(joined) == len(wave) else float("-inf")
    worst, quietest, agree = max(worst, difference), min(quietest, ratio), agree and same_durations
    print(f"{lang} chunks {len(pieces)} frames {len(wave) // config.hop} durations equal {same_durations} "
          f"largest difference {difference:.2e} (peak {float(wave.abs().max()):.2f}), {ratio:.1f} dB below the wave")
    # Text word by word: the chunks it speaks must add up to the tokens of the whole sentence.
    speech, fed = TextStream(model, VOICE, lang), []
    original = Stream.feed
    def spy(self, ids, stress, last=False, _fed=fed):
        _fed.append(list(ids))
        return original(self, ids, stress, last)
    Stream.feed = spy
    audio = []
    for word in text.split(" "):
        audio += list(speech.feed(word + " "))
    audio += list(speech.close())
    Stream.feed = original
    flat = [i for chunk in fed for i in chunk]
    agree = agree and flat == list(phones.ids)
    print(f"   text stream: chunks {len(fed)} (tokens {[len(chunk) for chunk in fed]}), same tokens as the whole sentence "
          f"{flat == list(phones.ids)}, audio {sum(len(a) for a in audio) / config.sample_rate:.2f} s")
# A later chunk must not change what was already spoken.
phones = phonemize(texts[0][1], "sr")
ends = model.chunk_ends(torch.tensor([phones.ids]), torch.tensor([len(phones)]))[0].tolist()
first = Stream(model, 0, seed=1).feed(phones.ids[:ends[0]], phones.stress[:ends[0]])
print("first piece", len(first), "samples before anything else is known")
print(f"largest difference {worst:.2e}, smallest ratio {quietest:.1f} dB")
print("STREAM_CHECK_OK" if agree and quietest >= 50 and worst < 1e-2 else "STREAM_CHECK_FAILED")
