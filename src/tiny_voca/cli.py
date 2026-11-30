"""One command for the whole way from recordings to a speaking model.

    voca check                                        is everything installed?
    voca meta  --wavs DIR --transcripts FILE --lang en --voice anna --out anna.jsonl
    voca data  --meta anna.jsonl [more.jsonl ...] --out data/mine
    voca train --data data/mine --out runs/mine [--preset paper|whole|smoke] [--steps N]
    voca speak --run runs/mine --voice anna --lang en --text "Hello." --out hello.wav
    voca finetune --run runs/mine --data data/new_speaker --out voices/new

Every step is an ordinary module of this package (``python -m tiny_voca.manifest`` and so on); ``voca`` only calls
them in order with the settings of a preset, prints each command before it runs it, and can be stopped and started
again: finished steps are skipped. A preset is a small JSON file (``voca presets`` lists them; ``--preset FILE``
takes your own).
"""
import argparse
import collections
import csv
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

PRESETS = Path(__file__).parent / "presets"
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"       # present in a checkout of the repository


def run(command, log=None):
    """Run one step as a child process; its command line is shown so that it can be repeated by hand."""
    print("\n$ " + " ".join(shlex.quote(str(part)) for part in command), flush=True)
    if log is None:
        code = subprocess.call([str(part) for part in command])
    else:
        with open(log, "a") as stream:
            code = subprocess.call([str(part) for part in command], stdout=stream, stderr=subprocess.STDOUT)
    if code:
        if log is not None:
            print("".join(open(log, errors="replace").readlines()[-25:]))
        sys.exit(f"step failed (exit code {code})" + (f"; full log: {log}" if log else ""))


def module(name, *arguments):
    return [sys.executable, "-m", f"tiny_voca.{name}", *arguments]


def preset(name):
    path = Path(name) if Path(name).is_file() else PRESETS / f"{name}.json"
    if not path.is_file():
        sys.exit(f"no preset {name!r}; known: {', '.join(sorted(p.stem for p in PRESETS.glob('*.json')))} (or the path of a JSON file)")
    return json.loads(path.read_text())


def flags(options):
    """{"gan-ratio": 0.7, "silent-pauses": true, "trim-edges": [6, 10], "weights": {...}} -> command-line arguments."""
    out = []
    for key, value in options.items():
        if value is False or value is None:
            continue
        out.append(f"--{key}")
        if value is True:
            continue
        out += [str(v) for v in value] if isinstance(value, list) else [json.dumps(value) if isinstance(value, dict) else str(value)]
    return out


def device(wanted):
    if wanted != "auto":
        return wanted
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def step_of(path):
    if not Path(path).is_file():
        return 0
    import torch
    return int(torch.load(path, map_location="cpu", weights_only=True)["step"])


# --------------------------------------------------------------------------------------------------------- check
def check(args):
    import torch
    from . import text
    print(f"python {sys.version.split()[0]}, torch {torch.__version__}, "
          + (f"graphics card: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "no graphics card (training will be slow; speaking is fine)"))
    wanted = {"soundfile": "reading audio", "librosa": "features (voca data)", "transformers": "forced alignment (voca data)",
              "torchaudio": "forced alignment (voca data)", "faster_whisper": "scoring (optional)", "jiwer": "scoring (optional)"}
    for name, purpose in wanted.items():
        print(f"  {'ok     ' if importlib.util.find_spec(name) else 'MISSING'} {name:15s} {purpose}")
    print("languages and their text front ends:")
    for language in text.LANGUAGES:
        try:
            phones = text.phonemize({"sr": "Dobar dan.", "en": "Good morning.", "fr": "Bonjour.", "zh": "你好。", "de": "Guten Tag.", "es": "Buenos días.",
                                     "ru": "Добрый день.", "ar": "مرحبا."}[language], language)
            print(f"  ok      {language}  ({len(phones)} symbols for the test phrase)")
        except Exception as error:      # a missing optional package, dictionary or program of that language
            print(f"  MISSING {language}  {type(error).__name__}: {str(error)[:110]}")
    if not os.environ.get(text.SERBIAN_ACCENT_VARIABLE):
        print(f"  note: {text.SERBIAN_ACCENT_VARIABLE} is not set; Serbian is read without pitch accents")


# ---------------------------------------------------------------------------------------------------------- meta
def meta(args):
    """A folder of recordings and a list of their texts -> the rows ``voca data`` reads."""
    import soundfile as sf
    wavs = {path.stem: path for path in sorted(args.wavs.rglob("*")) if path.suffix.lower() in (".wav", ".flac", ".ogg", ".mp3")}
    rows, missing = [], 0
    lines = args.transcripts.read_text(encoding="utf-8").splitlines()
    for line in lines:
        if not line.strip():
            continue
        if line.lstrip().startswith("{"):
            item = json.loads(line)
            name, text = item.get("id") or Path(item.get("path") or item["audio"]).stem, item["text"]
        else:
            parts = next(csv.reader([line], delimiter="|" if "|" in line else "\t", quoting=csv.QUOTE_NONE))
            name, text = Path(parts[0]).stem, parts[-1]         # LJSpeech: id|text|normalised text -> the last column
        path = wavs.get(name)
        if path is None:
            missing += 1
            continue
        info = sf.info(str(path))
        seconds = info.frames / info.samplerate
        if args.shortest <= seconds <= args.longest:
            rows.append({"path": str(path.resolve()), "lang": args.lang, "voice": args.voice, "text": text.strip(), "dur": round(seconds, 3)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    hours = sum(row["dur"] for row in rows) / 3600
    print(f"{len(rows)} clips, {hours:.2f} h of voice {args.voice!r} in {args.lang!r} -> {args.out}"
          + (f"   ({missing} lines had no recording)" if missing else "")
          + (f"   ({len(lines) - missing - len(rows)} outside {args.shortest}-{args.longest} s)" if len(lines) - missing - len(rows) > 0 else ""))


# ---------------------------------------------------------------------------------------------------------- data
def data(args):
    """meta.jsonl files -> configuration, split manifests, features (mel, pitch, energy) and forced alignment."""
    from .config import Config
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for path in args.meta for line in open(path, encoding="utf-8") if line.strip()]
    speakers = sorted({f"{row['voice']}_{row['lang']}" for row in rows})
    if not (out / "config.json").is_file():
        (out / "config.json").write_text(json.dumps(Config(speakers=tuple(speakers), shared_voice=True, stress_levels=13).to_dict()))
    hours = collections.Counter()
    for row in rows:
        hours[row["lang"]] += row["dur"] / 3600
    print(f"{len(rows)} clips, {len(speakers)} voice-language pairs; hours by language: " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(hours.items())))
    held = max(4, min(40, len(rows) // 50))             # held-out texts per language, small for small sets
    if not (out / "manifest/train.jsonl").is_file():
        run(module("manifest", "--meta", *args.meta, "--output", out / "manifest", "--config", out / "config.json", "--seed", args.seed,
                   "--validation-per-language", args.validation or held, "--test-per-language", args.test or max(2, held // 2)), log=out / "manifest.log")
    for split in ("train", "validation", "test"):
        run(module("prepare", "--inputs", out / f"manifest/{split}.jsonl", "--split", split, "--output", out / "features", "--config", out / "config.json",
                   "--workers", args.workers, "--peak", 0.95, "--resume"), log=out / "prepare.log")
    run(module("annotate", "--features", out / "features", "--output", out / "annotations", "--config", out / "config.json", "--dataset-revision", args.seed,
               "--device", device(args.device), "--resume"), log=out / "annotate.log")
    summary = json.loads((out / "annotations/summary.json").read_text())
    for name, value in summary["splits"].items():
        print(f"  {name:10s} accepted {value['accepted']:6d} clips, {value['accepted_hours']:.2f} h; rejected {value['rejected']} {value['rejection_reasons'] or ''}")
    print(f"data ready: {out}\nnext:  voca train --data {out} --out runs/NAME")


# --------------------------------------------------------------------------------------------------------- train
def export_all(source, target):
    """The inference checkpoint with every voice in every language: a condition is a pair of rows (voice table,
    language table), so the pairs without recordings need no new weights, only their names."""
    import torch
    from .text import LANGUAGES, voice_of
    state = torch.load(source, map_location="cpu", weights_only=True)
    known = list(state["config"]["speakers"])
    state["config"]["speakers"] = known + [f"{voice}_{language}" for voice in dict.fromkeys(voice_of(name) for name in known) for language in LANGUAGES
                                           if f"{voice}_{language}" not in known]
    if state["config"].get("pitch_offsets"):
        state["config"]["pitch_offsets"] = list(state["config"]["pitch_offsets"]) + [0.0] * (len(state["config"]["speakers"]) - len(known))
    torch.save(state, target)
    return sorted({voice_of(name) for name in known})


def train(args):
    recipe = preset(args.preset)
    out, model = args.out, args.out / "model"
    model.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.data / "config.json").read_text())
    config.update(recipe.get("model", {}))
    (out / "config.json").write_text(json.dumps(config))
    steps = args.steps or recipe["steps"]
    start = []
    if (model / "last.pt").is_file():
        start = ["--resume", model / "last.pt"]
    elif args.init:
        start = ["--init-from", args.init / "model/last.pt"] + (["--new-data"] if args.new_data else [])
        steps += step_of(args.init / "model/last.pt")
    options = {**recipe.get("train", {}), **json.loads(args.options or "{}")}
    if step_of(model / "inference.pt") < steps:
        print(f"preset {args.preset!r}: {recipe.get('about', '')}\ntraining to step {steps}; progress: {out / 'train.log'}  (one JSON line every few steps)")
        run(module("train", "--train", args.data / "annotations/train.jsonl", "--validation", args.data / "annotations/validation.jsonl",
                   "--config", out / "config.json", "--output", model, "--steps", steps, "--device", device(args.device),
                   "--max-seconds", int(args.hours * 3600), *flags(options), *start), log=out / "train.log")
    if step_of(model / "inference.pt") < steps:
        sys.exit(f"stopped at step {step_of(model / 'inference.pt')} of {steps} (time limit --hours {args.hours}); run the same command again to go on")
    voices = export_all(model / "inference.pt", model / "inference_all.pt")
    print(f"model ready: {model / 'inference_all.pt'}\nvoices: {', '.join(voices[:12])}{' ...' if len(voices) > 12 else ''}\n"
          f"next:  voca speak --run {out} --voice {voices[0]} --lang en --text \"Hello.\" --out hello.wav")


# --------------------------------------------------------------------------------------------------------- speak
def speak(args, rest):
    checkpoint = args.run / "model/inference_all.pt" if args.run.is_dir() else args.run
    run(module("infer", "--checkpoint", checkpoint, "--output", args.out, *rest))


# ------------------------------------------------------------------------------------------------------ finetune
def finetune(args, rest):
    script = SCRIPTS / "finetune_voice.py"
    if not script.is_file():
        sys.exit("voca finetune needs a checkout of the repository (scripts/finetune_voice.py); install with  pip install -e .")
    base = args.run / "model"
    run([sys.executable, script, "--checkpoint", base / "inference_all.pt", "--annotations", args.data / "annotations", "--config", args.data / "config.json",
         "--output", args.out, "--minutes", *args.minutes, "--steps", args.steps, "--mode", args.mode, "--device", device(args.device),
         *(["--critics", base / "last.pt"] if (base / "last.pt").is_file() and args.mode != "rows" else []),
         *(["--transfer", args.transfer / "annotations", "--transfer-config", args.transfer / "config.json", "--transfer-ratio", "1.0"] if args.transfer else []), *rest])
    print(f"voices: {args.out}/glas_<speaker>.pt  (each is a checkpoint for voca speak --run FILE)")


def main():
    parser = argparse.ArgumentParser(prog="voca", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="what is installed, which languages can be read")
    sub.add_parser("presets", help="list the training presets")
    p = sub.add_parser("meta", help="recordings + texts of one voice -> meta.jsonl")
    p.add_argument("--wavs", type=Path, required=True, help="folder with the recordings (searched in depth)")
    p.add_argument("--transcripts", type=Path, required=True, help="one line per recording: 'name|text' (LJSpeech metadata.csv), 'name<TAB>text', or JSON lines with id/path and text")
    p.add_argument("--lang", required=True); p.add_argument("--voice", required=True, help="a name for the voice, without spaces, ending in letters or digits")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shortest", type=float, default=1.5); p.add_argument("--longest", type=float, default=12.0)
    p = sub.add_parser("data", help="meta.jsonl files -> features and alignment")
    p.add_argument("--meta", nargs="+", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 4); p.add_argument("--device", default="auto")
    p.add_argument("--seed", default="voca-1", help="names the split: the same seed and texts give the same held-out sentences")
    p.add_argument("--validation", type=int, default=0, help="held-out texts per language (default: by the size of the set)"); p.add_argument("--test", type=int, default=0)
    p = sub.add_parser("train", help="train a model on prepared data")
    p.add_argument("--data", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--preset", default="paper"); p.add_argument("--steps", type=int, default=0, help="default: the preset's")
    p.add_argument("--init", type=Path, help="start from the weights of another run (its folder); --steps are then added to its steps")
    p.add_argument("--new-data", action="store_true", help="with --init: the data has other voices or languages than the run it starts from")
    p.add_argument("--hours", type=float, default=22.0, help="stop cleanly after this long; the same command continues")
    p.add_argument("--device", default="auto"); p.add_argument("--options", help='JSON with trainer options that override the preset, e.g. \'{"learning-rate": 0.0002}\'')
    p = sub.add_parser("speak", help="synthesise; other options go to tiny_voca.infer (--voice --lang --text --stream ...)")
    p.add_argument("--run", type=Path, required=True, help="a run folder or a checkpoint file"); p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("finetune", help="new voices from recordings in one language")
    p.add_argument("--run", type=Path, required=True); p.add_argument("--data", type=Path, required=True, help="folder made by voca data from the new speakers' recordings")
    p.add_argument("--out", type=Path, required=True); p.add_argument("--minutes", nargs="+", default=["0"], help="amounts of speech to try; 0 = all")
    p.add_argument("--steps", type=int, default=1000); p.add_argument("--mode", default="donor", choices=("rows", "timbre", "donor", "acoustic", "all"))
    p.add_argument("--transfer", type=Path, help="the data folder the model was trained on: its texts in the other languages are spoken with the new "
                   "voice during fine-tuning and pulled to its speaker embedding (experimental: in our measurements it made the voice more similar in the "
                   "other languages and the pronunciation there worse)")
    p.add_argument("--device", default="auto")
    args, rest = parser.parse_known_args()
    if rest and args.command not in ("speak", "finetune"):
        parser.error("unknown arguments: " + " ".join(rest))
    if args.command == "presets":
        for path in sorted(PRESETS.glob("*.json")):
            print(f"{path.stem:8s} {json.loads(path.read_text()).get('about', '')}")
    elif args.command in ("speak", "finetune"):
        globals()[args.command](args, rest)
    else:
        globals()[args.command](args)


if __name__ == "__main__":
    main()
