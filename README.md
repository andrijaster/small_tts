# A tiny multilingual streaming TTS model

A text-to-speech model with about 4.6 million parameters that

- speaks eight languages (English, French, Mandarin, German, Spanish, Russian, Arabic, Serbian),
- has a table of voices shared by all languages: any voice can read any language,
- clones a voice from a few seconds of speech (a second model, about 5.0 million parameters, released in two forms:
  plain, with the lowest word error, and pulled, in which the cloned voice is equally similar to its speaker in all
  eight languages),
- can be fine-tuned to a new voice from seconds to minutes of recordings,
- streams: text may arrive word by word, and the audio of a chunk of words equals the audio of the whole utterance,
- runs many times faster than real time on one processor core.

**Listen: <https://andrijaster.github.io/small_tts/samples/>** is a page with players: one voice reading all
eight languages, a cloned voice in all eight from one English sample, and the released model in every language.
The same clips are in [`samples/`](samples/README.md).

The published model is trained from scratch on freely licensed recordings only (123 hours, 88 voices).
The code is built on [tiny-voca](https://github.com/n4ze3m/tiny-voca) (Apache-2.0); see `NOTICE`. This repository is
for non-commercial use; see [Licences](#licences).

## Install

```bash
git clone https://github.com/andrijaster/small_tts && cd small_tts
python -m venv .venv && source .venv/bin/activate
pip install -e ".[own,prepare,annotate]"        # English and Serbian, data preparation, training
pip install -e ".[languages]"                   # the other six languages (optional)
voca check                                      # what is installed, which languages can be read
```

`voca check` prints one line per language. German also needs the pronunciation dictionary `german_mfa.dict`
(Montreal Forced Aligner, CC BY 4.0): put it in any folder and set `TINY_VOCA_DEPS` to that folder.
Serbian pitch accents are read from a dictionary named by `TINY_VOCA_SR_ACCENTS`; without it Serbian is read without accents.
The dictionary the released models were trained with, 1.8 million word forms, is in the release: see `SR_ACCENT_DICTIONARY.md`.

## The released models

Three files are attached to the [release](https://github.com/andrijaster/small_tts/releases/tag/v1.0):

| File | What it is |
|---|---|
| `small_tts_voices.pt` (18.5 MB) | The model of the paper: 4.6 million parameters, eight languages, 88 voices, every voice in every language. |
| `small_tts_clone_plain.pt` (20 MB) | The cloning model, 5.0 million parameters: a voice from a few seconds of speech; the lowest word error. |
| `small_tts_clone_pulled.pt` (20 MB) | The same with the cloned voice pulled to its speaker in every language: equally similar in all eight. |

```bash
curl -LO https://github.com/andrijaster/small_tts/releases/download/v1.0/small_tts_voices.pt
voca speak --run small_tts_voices.pt --voice thorsten_m1 --lang en --text "This voice was recorded in German." --out a.wav
voca speak --run small_tts_voices.pt --voice ljspeech_f1 --lang fr --text "Je ne sais pas encore." --stream --out b.wav

curl -LO https://github.com/andrijaster/small_tts/releases/download/v1.0/small_tts_clone_pulled.pt
voca speak --run small_tts_clone_pulled.pt --clone speaker.wav --lang de --text "Guten Tag." --out c.wav
```

The voices are `ljspeech_f1`, `thorsten_m1`, `siwis_f1`, `clartts_m1`, `sr_single_f1` and the FLEURS-R readers
`fleurs_<language>_<f|m><number>` (for example `fleurs_es_f01`). `--clone` takes one or more recordings of one speaker,
a few seconds each; the speaker embedding comes from `microsoft/wavlm-base-plus-sv`, fetched on first use.
Serbian was trained with pitch accents; for Serbian, download the accent dictionary as well
(`sr_accent.tsv.gz`, see `SR_ACCENT_DICTIONARY.md`) and set `TINY_VOCA_SR_ACCENTS` to it.

The weights are free for research and other non-commercial use; commercial use needs the agreement of Factory Group
(andrija.petrovic@factoryww.com),
and a person's voice may be cloned only with that person's consent. The full terms are in `MODEL_LICENSE.md`.

## Train your own model in four commands

You need recordings of one or more voices and their texts. One graphics card is enough; the data steps run on
the processor.

```bash
# 1. One voice = a folder of recordings and a file with a line "name|text" per recording (the LJSpeech layout works as is).
voca meta --wavs LJSpeech-1.1/wavs --transcripts LJSpeech-1.1/metadata.csv --lang en --voice anna --out meta/anna.jsonl
voca meta --wavs my_german/wavs    --transcripts my_german/texts.tsv       --lang de --voice karl --out meta/karl.jsonl

# 2. Features and forced alignment (repeat the command after an interruption: finished clips are skipped).
voca data --meta meta/anna.jsonl meta/karl.jsonl --out data/mine

# 3. Training with the recipe of the paper. Stops cleanly after --hours and continues when run again.
voca train --data data/mine --out runs/mine

# 4. Speak. Every voice can read every language, also those it has no recordings in.
voca speak --run runs/mine --voice anna --lang de --text "Guten Tag." --out hallo.wav
voca speak --run runs/mine --voice karl --lang en --text "Good morning." --stream --out morning.wav
```

`voca` prints every command it runs, so each step can be repeated or changed by hand (`python -m tiny_voca.prepare …`).

| Preset (`voca train --preset …`) | What it is |
|---|---|
| `paper` (default) | The recipe of the released model: streaming by chunks of three words, 60 000 steps. |
| `whole` | The same without streaming. |
| `smoke` | Thirty steps on a handful of clips, to check an installation. The result does not speak. |

A preset is a small JSON file (`src/tiny_voca/presets/`); `--preset my.json` takes your own, `--steps` and
`--options '{"learning-rate": 0.0002}'` change single settings, `--init runs/other` starts from another run's weights
(add `--new-data` when the voices or languages differ: this is how a language is added to a trained model).

**Try the installation first** (a few minutes on a processor, no graphics card):

```bash
head -60 LJSpeech-1.1/metadata.csv > few.csv
voca meta --wavs LJSpeech-1.1/wavs --transcripts few.csv --lang en --voice anna --out few.jsonl
voca data --meta few.jsonl --out data/few && voca train --data data/few --out runs/few --preset smoke
```

### A new voice for an existing model

```bash
voca meta --wavs new_speaker/wavs --transcripts new_speaker/texts.tsv --lang en --voice nina --out meta/nina.jsonl
voca data --meta meta/nina.jsonl --out data/nina
voca finetune --run runs/mine --data data/nina --out voices/nina   # about four minutes on one graphics card
voca speak --run voices/nina/glas_nina.pt --voice nina --lang sr --text "Dobar dan." --out dan.wav
```

### How much data, how long

| | |
|---|---|
| The released model | 123 hours, 88 voices, 8 languages; 60 000 steps, 3.4 hours on one graphics card (H200) |
| A voice | the released model has voices with one minute to 24 hours of speech (median 23 minutes) |
| A language | 5 to 30 hours in the released model |
| Clips | 1.5 to 12 seconds by default (`voca meta --longest`; the released model used up to 20), one speaker, the exact text; clips whose alignment fails are dropped and counted |

## Reproducing the paper

The released model, its evaluation and the diagnostics are run by the job files under `recipes/`, `eval/` and
`analysis/`. They are ordinary shell scripts with a Slurm header; each one's first comment says what it does and
which variables it takes. All of them read two variables:

```bash
export VOCA_REPO=/path/to/this/repository
export VOCA_WORK=/path/to/working/directory      # data, models (voca/<run>), logs, caches
cd $VOCA_WORK                                    # logs go to logs/
```

| Step | Job |
|---|---|
| Public corpora | `recipes/data/open_download.sbatch` |
| Readers of FLEURS-R (it has no reader labels) | `recipes/data/open_readers.sbatch` |
| Features and alignment | `recipes/data/open_prep.sbatch`, `recipes/data/open_add.sbatch` |
| The table-voice model | `NAME=open2_run DATA=$VOCA_WORK/voca/open2 CHUNK=3 CEP=200 STEPS=60000 sbatch $VOCA_REPO/recipes/train/open_train.sbatch` |
| The cloning model | `recipes/train/open_clone.sbatch` |
| The cloning model with the voice pulled to its reader in the languages the reader never recorded (two speaker networks as judges; targets from `scripts/home_targets.py`) | `recipes/train/open_clone_second.sbatch` |
| New voices by fine-tuning | `recipes/train/open_ft.sbatch` |
| Every voice in every language, streaming check, speed on one core | `recipes/train/open_stream.sbatch` |
| Word error, speaker similarity, confidence intervals | `eval/open_eval100.sbatch`, `eval/open_ci.sbatch` |
| Each voice against its hours of speech | `eval/open_voices.sbatch` |
| Every voice in every language (word error, similarity to the reader) | `eval/open_voices_all.sbatch` |
| One voice across languages: clips in other languages against the voice in its own language | `eval/voice_across_languages.py` |
| Throughput and memory on processor cores | `eval/open_capacity.sbatch` |
| Other systems on the same sentences | `eval/cmp_small.sbatch`, `eval/cmp_clone.sbatch` |
| Predicted naturalness (UTMOS) of all of the above | `eval/utmos.sbatch` |
| Two cloning runs paired on the same test (similarity loss on the output against the plain model) | `eval/clone_pair.sbatch` |
| Cloning runs on the same test: similarity to the own reader, to the other readers, their margin and the share of clips nearest to the own reader, with intervals | `eval/clone_margin.py` |
| Diagnostics of the vocoder and the acoustic stack | `analysis/` |
| Figures of the paper | `python paper/figures/make_figures.py` |

The cloning test set names its reference clips relative to the working directory; make the copy the jobs read once:

```bash
mkdir -p $VOCA_WORK/compare
sed "s#\"data/libri_refs/#\"$VOCA_WORK/data/libri_refs/#g" $VOCA_REPO/eval/clone_set.jsonl > $VOCA_WORK/compare/clone_set.jsonl
```

## Layout

| Folder | What is in it |
|---|---|
| `src/tiny_voca/` | The package: the `voca` command (`cli.py`, `presets/`), text front ends (`text.py`, `more.py`), features and forced alignment (`prepare.py`, `align.py`, `annotate.py`), the model (`model.py`), training (`train.py`, `losses.py`), inference and streaming (`infer.py`, `voice.py`), export (`export.py`). |
| `scripts/` | Tools on a prepared data set or a checkpoint: merging annotations, voice vectors for cloning, fine-tuning a voice, streaming check, ONNX check. |
| `recipes/` | The released model from public corpora: data, training, cloning, fine-tuning. |
| `eval/` | Test sentences, cloning test set, scoring, confidence intervals, runners for the systems we compare with. |
| `samples/` | Clips to listen to: the released models on test sentences. |
| `analysis/` | Diagnostics used in the paper. |
| `paper/` | The paper (LaTeX) and its figures. |

## Licences

Code: PolyForm Noncommercial License 1.0.0 (`LICENSE`); the parts taken from tiny-voca remain under Apache-2.0
(`LICENSE-tiny-voca`, `NOTICE`). Model weights: `MODEL_LICENSE.md` (non-commercial).
Any commercial use of the code or of the weights needs the prior written agreement of Factory Group. For a commercial
licence, contact Andrija Petrović, andrija.petrovic@factoryww.com.
Serbian accent dictionary: CC BY-SA 4.0 (`SR_ACCENT_DICTIONARY.md`).
Training data of the published model: LibriTTS-R, FLEURS-R, SIWIS, ClArTTS (CC BY 4.0), LJSpeech (public
domain), Thorsten-Voice (CC0), a single-speaker Serbian set (CC BY 4.0 as stated by its author). The cloning model takes
a speaker embedding from `microsoft/wavlm-base-plus-sv`; those weights are not part of this repository and carry their
own licence (CC BY-SA 3.0).
