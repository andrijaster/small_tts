"""A checkpoint with a finer harmonic envelope: cep_causal grows from its value to --cep; the new cepstral coefficients
start at zero (the model's output is unchanged), the optimizer moments of the grown tensors are padded with zeros.
python open_widen.py --input last.pt --output last.pt --cep 200   (rad/DNEVNIK.md 9.20)"""
import argparse, torch
parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True); parser.add_argument("--output", required=True); parser.add_argument("--cep", type=int, default=200)
args = parser.parse_args()
state = torch.load(args.input, map_location="cpu", weights_only=True); config = state["config"]; old = config["cep_causal"]; add = args.cep - old
assert add > 0
def grow(tensor):
    return torch.cat((tensor[:old], tensor.new_zeros(add, *tensor.shape[1:]), tensor[old:]), dim=0)
names = [k for k in state["system"] if k.endswith("vocoder.harmonic.weight") or k.endswith("vocoder.harmonic.bias")]
assert len(names) == 2, names
shapes = {tuple(state["system"][k].shape) for k in names}
for k in names: state["system"][k] = grow(state["system"][k])
moments = 0
for entry in state["optimizer"]["state"].values():
    for key, value in entry.items():
        if torch.is_tensor(value) and tuple(value.shape) in shapes:
            entry[key] = grow(value); moments += 1
config["cep_causal"] = args.cep
torch.save(state, args.output)
print("WIDENED", {"step": state["step"], "tensors": names, "from": old, "to": args.cep, "optimizer_moments": moments, "keys": [k for k in state if k not in ("system", "critics", "optimizer", "critic_optimizer")]})
