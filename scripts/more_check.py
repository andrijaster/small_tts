"""Tokens of sample sentences in the four new languages, and phones outside the inventory over the recorded texts.
python more_check.py [texts_<lang>.jsonl ...]"""
import collections, json, sys, time
from tiny_voca.text import SYMBOLS, UNK, detect_language, phonemize
T = {"de": ["Guten Tag, wie kann ich Ihnen helfen?", "Ich möchte einen Termin für Donnerstag um zehn Uhr vereinbaren.",
            "Die Straßenbahn fährt über die Brücke, obwohl es heute sehr stürmisch ist."],
     "es": ["Buenos días, ¿en qué puedo ayudarle?", "Quiero reservar una cita para el jueves a las diez.",
            "El niño pequeño llegó tarde porque llovía muchísimo en la ciudad.", "¿Cuánto cuesta el billete? La guitarra y el pingüino."],
     "ru": ["Добрый день, чем я могу вам помочь?", "Я хочу записаться на приём в четверг в десять часов.",
            "Молоко стоит дорого, а хорошего замка у нас нет.", "Конечно, сегодня мы всё сделаем. Что вы об этом думаете?"],
     "ar": ["مرحبا، كيف يمكنني مساعدتك؟", "أريد حجز موعد يوم الخميس الساعة العاشرة.", "ذهب الولد إلى المدرسة في الصباح.",
            "هذا الكتاب جميل جدا، شكرا لك."]}
for lang, texts in T.items():
    for text in texts:
        p = phonemize(text, lang)
        out = " ".join(s + ("'" if level else "") for s, level in zip(p.symbols, p.stress))
        print(lang, detect_language(text), "|", text, "\n     ", out, ("  UNKNOWN " + str(p.unknown)) if p.unknown else "")
for path in sys.argv[1:]:
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    lang = rows[0]["lang"]
    unknown, failed, wrong, began = collections.Counter(), 0, 0, time.time()
    for row in rows[:3000]:
        try:
            p = phonemize(row["text"], lang)
        except Exception as error:  # noqa: BLE001
            failed += 1
            if failed <= 2:
                print("   failed:", row["text"][:80], repr(error)[:160])
            continue
        unknown.update(p.unknown)
        wrong += detect_language(row["text"]) != lang
    print(f"{lang}: {min(len(rows), 3000)} texts, failed {failed}, language detected wrongly {wrong}, "
          f"{(time.time() - began) * 1000 / min(len(rows), 3000):.1f} ms per text, phones outside the inventory: {unknown.most_common(40)}")
print("symbols", len(SYMBOLS))
