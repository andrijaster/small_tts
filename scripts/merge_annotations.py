"""Join annotation runs made with different speaker lists into one training set.

    python scripts/merge_annotations.py --config merged.json --output $V/run8/annotations --root $V \
        $V/run4c/annotations $V/run8new/annotations

A model that gains languages is branched from an older one, and the older languages' clips are already annotated
(run4c: tokens, accents, durations). Annotating them again would only repeat the alignment, so their rows are kept
and the rows of the new languages are added. This is sound because the inventory only ever grows at its end: every
row's token ids are checked here against its own symbols under the present inventory, and a row that does not
agree stops the merge. The acoustic features do not depend on the speaker list (only their fingerprint names it),
so the rows get the merged configuration's fingerprints. Feature paths become relative to --root, a folder above
all the feature folders.
"""
import argparse
import hashlib
import json
from pathlib import Path

from tiny_voca.config import Config
from tiny_voca.text import SYMBOL_TO_ID, frontend_fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, required=True, help="The merged model configuration (all speakers)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    config = Config.from_dict(json.loads(args.config.read_text()))
    root = args.root.resolve()
    metadata = [json.loads((source / "annotations.json").read_text()) for source in args.sources]
    if not all(m.get("complete") for m in metadata):
        raise SystemExit("an annotation run is incomplete")
    frontend = frontend_fingerprint()
    fingerprint = hashlib.sha256(json.dumps({"merged": [m["fingerprint"] for m in metadata], "frontend": frontend,
                                             "acoustic": config.acoustic_fingerprint}, sort_keys=True).encode()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        seen, count = set(), {}
        with open(args.output / f"{split}.jsonl", "w", encoding="utf-8") as out:
            for source, meta in zip(args.sources, metadata):
                features = Path(meta["acoustic_root"]).resolve()
                for line in (source / f"{split}.jsonl").read_text(encoding="utf-8").split("\n"):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if [SYMBOL_TO_ID.get(symbol) for symbol in row["symbols"].split(" ")] != row["tokens"]:
                        raise SystemExit(f"{row['id']}: tokens do not match the symbols under the present inventory")
                    if row["speaker"] not in config.speakers or row["id"] in seen:
                        raise SystemExit(f"{row['id']}: unknown speaker or repeated id")
                    seen.add(row["id"])
                    row.update(path=str((features / row["path"]).relative_to(root)), frontend=frontend,
                               acoustic=config.acoustic_fingerprint, annotation=fingerprint)
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    count[row["speaker"]] = count.get(row["speaker"], 0) + 1
        print("MERGED", split, json.dumps(dict(sorted(count.items()))), flush=True)
    (args.output / "annotations.json").write_text(json.dumps({
        "identity": {"merged": [m["fingerprint"] for m in metadata], "sources": [str(s) for s in args.sources]},
        "fingerprint": fingerprint, "complete": True, "acoustic_root": str(root)}))


if __name__ == "__main__":
    main()
