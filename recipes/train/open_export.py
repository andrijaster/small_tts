"""The inference checkpoint of the model on free recordings with EVERY voice in EVERY language (rad/DNEVNIK.md 9.24).
Training lists a reader only in the language of his or her recordings; a condition is a pair of rows (voice table,
language table), so the other pairs need no new weights, only their names in the configuration.
python open_export.py inference.pt inference_all.pt"""
import sys
import torch
from tiny_voca.config import Config
from tiny_voca.model import TinyVoca
from tiny_voca.text import LANGUAGES, voice_of
state = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
known = list(state["config"]["speakers"])
state["config"]["speakers"] = known + [f"{voice}_{language}" for voice in dict.fromkeys(voice_of(name) for name in known) for language in LANGUAGES
                                       if f"{voice}_{language}" not in known]
if state["config"].get("pitch_offsets"):
    state["config"]["pitch_offsets"] = list(state["config"]["pitch_offsets"]) + [0.0] * (len(state["config"]["speakers"]) - len(known))
model = TinyVoca(Config.from_dict(state["config"])); model.load_state_dict(state["model"], strict=True)
torch.save(state, sys.argv[2])
print("EXPORT", len(known), "->", len(state["config"]["speakers"]), "conditions,", len({voice_of(n) for n in known}), "voices,",
      sum(p.numel() for p in model.parameters()), "parameters")
