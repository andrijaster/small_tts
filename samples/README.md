# Listening samples

Speech from the models of this repository. The first section is from two models of the same architecture that are not released. Nothing here was recorded: apart from the two reference samples in the cloning section, every clip is synthesised. **The same list as a page with players: <https://andrijaster.github.io/small_tts/samples/>.** A link below plays the clip in the browser.

## One voice in all eight languages

A female and a male voice, each reading all eight languages. These clips come from two models of the same architecture (4.6 million parameters each, one file per voice for all eight languages), trained on synthetic speech of the voice in every language; they are not part of the release. They were spoken as a language model writes, word by word; in Serbian the accent of every word is chosen from its sentence and made plain in pitch and length.

| Language | Text | Female voice | Male voice |
|---|---|---|---|
| English | Don't forget that Tom can't do that very well. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/one_voice/female/en_001.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/one_voice/male/en_001.wav) |
| French | N'être pas écouté, ce n'est pas une raison pour se taire. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/one_voice/female/fr_001.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/one_voice/male/fr_001.wav) |
| Mandarin | 你大得足够养活自己了。 | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/one_voice/female/zh_001.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/one_voice/male/zh_001.wav) |
| German | Wir glauben, dass sein Nachname Jackson ist. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/one_voice/female/de_001.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/one_voice/male/de_001.wav) |
| Spanish | No te quiero para nada. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/one_voice/female/es_001.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/one_voice/male/es_001.wav) |
| Russian | Новый спортивный комплекс большой и хороший. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/one_voice/female/ru_001.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/one_voice/male/ru_001.wav) |
| Arabic | كان ياني يحب ذلك المسجد. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/one_voice/female/ar_001.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/one_voice/male/ar_001.wav) |
| Serbian | Da li je ispit sutra? | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/one_voice/female/sr_001.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/one_voice/male/sr_001.wav) |

## A cloned voice in all eight languages

The cloning model of 5.0 million parameters speaks in the voice of a reader it never heard, from one sample of 7 to 13 seconds in English. Two readers of the cloning test set (LibriTTS-R, development set), the first woman and the first man in its order. *Plain* is the model trained on recordings only; *pulled* is the same model after the stage that pulls the cloned voice to its reader in the languages the reader never recorded. The plain model has the lower word error, the pulled model keeps the voice more alike across languages.

### Reader 84 (woman)

The sample the voice is taken from: [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/reference/84_a.wav)

| Language | Text | Plain | Pulled |
|---|---|---|---|
| English | Don't forget that Tom can't do that very well. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/plain/84_en_1.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/pulled/84_en_1.wav) |
| French | N'être pas écouté, ce n'est pas une raison pour se taire. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/plain/84_fr_1.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/pulled/84_fr_1.wav) |
| Mandarin | 你大得足够养活自己了。 | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/plain/84_zh_1.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/pulled/84_zh_1.wav) |
| German | Wir glauben, dass sein Nachname Jackson ist. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/plain/84_de_1.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/pulled/84_de_1.wav) |
| Spanish | No te quiero para nada. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/plain/84_es_1.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/pulled/84_es_1.wav) |
| Russian | Новый спортивный комплекс большой и хороший. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/plain/84_ru_1.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/pulled/84_ru_1.wav) |
| Arabic | كان ياني يحب ذلك المسجد. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/plain/84_ar_1.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/pulled/84_ar_1.wav) |
| Serbian | Da li je ispit sutra? | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/plain/84_sr_1.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/pulled/84_sr_1.wav) |

### Reader 174 (man)

The sample the voice is taken from: [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/reference/174_a.wav)

| Language | Text | Plain | Pulled |
|---|---|---|---|
| English | Tom, I think you should watch this movie. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/plain/174_en_1.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/pulled/174_en_1.wav) |
| French | Tu veux sortir d'ici, non ? | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/plain/174_fr_1.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/pulled/174_fr_1.wav) |
| Mandarin | 这不是个好惊喜吗？ | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/plain/174_zh_1.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/pulled/174_zh_1.wav) |
| German | Maria kann besser kochen als ihre Mutter. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/plain/174_de_1.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/pulled/174_de_1.wav) |
| Spanish | Estoy muy agradecido de que me hayan aceptado tan calurosamente. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/plain/174_es_1.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/pulled/174_es_1.wav) |
| Russian | Их сад - произведение искусства. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/plain/174_ru_1.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/pulled/174_ru_1.wav) |
| Arabic | من كم يوم تتالف السنة الكبيسة ؟ | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/plain/174_ar_1.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/pulled/174_ar_1.wav) |
| Serbian | Bez latinskog, ne bi postojala medicina. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/plain/174_sr_1.wav) | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/clone/pulled/174_sr_1.wav) |

All clips are the output of the models as it is, at 24 kHz, and the sentences were not chosen by ear: they are fixed by their number in the test sets (`eval/texts.jsonl`, `eval/clone_set.jsonl`). The two reference samples are recordings from LibriTTS-R (CC BY 4.0), which is derived from public-domain LibriVox audiobooks.

## Eight languages, native voices

The released model of 4.6 million parameters; every language is read by a voice recorded in that language. The sentences are test sentences the model never saw.

| Language | Voice from | Text | Audio |
|---|---|---|---|
| English | LJSpeech | Don't forget that Tom can't do that very well. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/native/en_001.wav) |
| English | LJSpeech | You should know that I'm in love with Mary. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/native/en_002.wav) |
| French | SIWIS | N'être pas écouté, ce n'est pas une raison pour se taire. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/native/fr_001.wav) |
| French | SIWIS | Ce sont eux mes préférés. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/native/fr_002.wav) |
| Mandarin | FLEURS-R | 你大得足够养活自己了。 | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/native/zh_001.wav) |
| Mandarin | FLEURS-R | 人生而自由，但无往不在枷锁之中。 | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/native/zh_002.wav) |
| German | Thorsten-Voice | Wir glauben, dass sein Nachname Jackson ist. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/native/de_001.wav) |
| German | Thorsten-Voice | Er arbeitete als Angestellter in einer Bank. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/native/de_002.wav) |
| Spanish | FLEURS-R | No te quiero para nada. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/native/es_001.wav) |
| Spanish | FLEURS-R | Ella y yo tenemos la misma edad. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/native/es_002.wav) |
| Russian | FLEURS-R | Новый спортивный комплекс большой и хороший. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/native/ru_001.wav) |
| Russian | FLEURS-R | Мы не должны спешить с этим. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/native/ru_002.wav) |
| Arabic | ClArTTS | كان ياني يحب ذلك المسجد. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/native/ar_001.wav) |
| Arabic | ClArTTS | أرى أن هذا المعجم مفيد للمبتدئين. | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/native/ar_002.wav) |
| Serbian | single-speaker Serbian set | Da li je ispit sutra? | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/native/sr_001.wav) |
| Serbian | single-speaker Serbian set | Šta ne možeš da mi kažeš? | [listen](https://raw.githubusercontent.com/andrijaster/small_tts/main/samples/native/sr_002.wav) |
