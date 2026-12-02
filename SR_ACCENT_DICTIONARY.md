# Serbian accent dictionary

`sr_accent.tsv.gz` (5.9 MB, in the [v1.0 release](https://github.com/andrijaster/small_tts/releases/tag/v1.0))
gives the pitch accent and vowel length of 1,816,535 Serbian word forms. The released models were trained with it:
with the dictionary Serbian is read with its four accents, without it every syllable is read as unaccented and short.

```bash
curl -LO https://github.com/andrijaster/small_tts/releases/download/v1.0/sr_accent.tsv.gz
export TINY_VOCA_SR_ACCENTS=$PWD/sr_accent.tsv.gz        # read as it is; the unpacked .tsv works too
voca speak --run small_tts_voices.pt --voice sr_single_f1 --lang sr --text "Dobar dan, kako ste danas?" --out sr.wav
```

## Format

One form per line, in lower case and Latin script, then a tab, then one digit per syllable:

| Digit | Syllable |
|---|---|
| 0 | unaccented, short |
| 1 | unaccented, long |
| 2 | short falling accent |
| 3 | short rising accent |
| 4 | long falling accent |
| 5 | long rising accent |

`devojka	310` is a short rising accent on the first of three syllables, followed by a long syllable. A syllabic `r` counts as a syllable. A form
has one reading; where a spelling has several (`gore`, `para`), the dictionary holds only one of them.

## Sources and reliability

The forms are those of the inflectional lexicon srLex 1.3 (Nikola Ljubešić, CLARIN.SI,
<http://hdl.handle.net/11356/1233>, CC BY-SA 4.0). The accent of a form is taken from Wiktionary, read through
Wiktextract (<https://kaikki.org>, CC BY-SA), where Wiktionary lists it. For the other forms it is predicted: by a
model that reads the spelling, the lemma and the morphological tag of srLex, combined, for forms that occur in our
speech data, with a classifier of the accent as it was spoken; a few hundred frequent short words and the clitics
are set by rule or by hand.

The dictionary has not been verified by hand. The accents from Wiktionary are the reliable part; the predicted
ones are wrong for a noticeable share of words, most often in the kind of accent and less often in its place.
Corrections are welcome.

## Licence

Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0), as required by its sources. If you use
it, credit srLex 1.3, Wiktionary and this repository.
