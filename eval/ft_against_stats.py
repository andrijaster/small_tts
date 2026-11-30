"""Means and speaker-bootstrap intervals from the rows of ft_against_clone.py. python ft_stats.py rows.json [out.json]"""
import json, sys, collections, random
D = json.load(open(sys.argv[1])); rows = D["rows"]; speakers = D["speakers"]
random.seed(7); N = 5000
AM = ["0.17min", "0.5min", "1min", "0min"]; LAB = {"0.17min": "10 s", "0.5min": "30 s", "1min": "1 min", "0min": "all"}
cell = collections.defaultdict(list)      # (system, amount, speaker, lang) -> own values
near = collections.defaultdict(list); oth = collections.defaultdict(list)
for r in rows:
    cell[r["system"], r["amount"], r["speaker"], r["lang"]].append(r["own"])
    near[r["system"], r["amount"], "en" if r["lang"] == "en" else "x"].append(r["nearest"])
    oth[r["system"], r["amount"], "en" if r["lang"] == "en" else "x"].append(r["other"])
common = sorted({r["speaker"] for r in rows if r["system"] == "ours"})
def per_speaker(system, amount, langs, who):
    """speaker -> mean over languages of the mean over clips"""
    out = {}
    for s in who:
        v = [sum(cell[system, amount, s, l]) / len(cell[system, amount, s, l]) for l in langs if cell.get((system, amount, s, l))]
        if v: out[s] = sum(v) / len(v)
    return out
def ci(values):
    values = list(values); n = len(values); m = sum(values) / n
    b = sorted(sum(random.choices(values, k=n)) / n for _ in range(N))
    return round(m, 3), round(b[int(0.025 * N)], 3), round(b[int(0.975 * N)], 3)
ALL = ["sr", "fr", "zh", "de", "es", "ru", "ar"]
out = {"model": D["model"], "speakers": len(speakers), "common": len(common)}
r = per_speaker("real", "", ["en"], speakers); out["real"] = ci(r.values()); out["real_common"] = ci([r[s] for s in common])
out["real_other"] = round(sum(oth["real", "", "en"]) / len(oth["real", "", "en"]), 3)
print(D["model"], "speakers", len(speakers), "common", len(common), "real", out["real"], "real(common)", out["real_common"], "other", out["real_other"])
for name in ("transfer", "plain"):
    for a in AM:
        for tag, who in (("12", speakers), ("9", common)):
            e = per_speaker(name, a, ["en"], who); x = per_speaker(name, a, ALL, who)
            out[f"{name}|{a}|{tag}"] = {"en": ci(e.values()), "x": ci(x.values()), "langs": {l: round(sum(per_speaker(name, a, [l], who).values()) / len(who), 3) for l in ["en"] + ALL},
                                        "near_en": round(sum(near[name, a, "en"]) / len(near[name, a, "en"]), 3), "near_x": round(sum(near[name, a, "x"]) / len(near[name, a, "x"]), 3),
                                        "other_en": round(sum(oth[name, a, "en"]) / len(oth[name, a, "en"]), 3), "other_x": round(sum(oth[name, a, "x"]) / len(oth[name, a, "x"]), 3)}
            print(f"{name:9s} {LAB[a]:5s} n={tag:2s} en {out[f'{name}|{a}|{tag}']['en']}  others {out[f'{name}|{a}|{tag}']['x']}  near {out[f'{name}|{a}|{tag}']['near_en']:.2f}/{out[f'{name}|{a}|{tag}']['near_x']:.2f}")
print("-- transfer minus plain, paired over 12 speakers")
for a in AM:
    te, pe = per_speaker("transfer", a, ["en"], speakers), per_speaker("plain", a, ["en"], speakers)
    tx, px = per_speaker("transfer", a, ALL, speakers), per_speaker("plain", a, ALL, speakers)
    out[f"gain|{a}"] = {"en": ci([te[s] - pe[s] for s in speakers]), "x": ci([tx[s] - px[s] for s in speakers])}
    print(LAB[a], out[f"gain|{a}"])
print("-- cloning systems on the common speakers")
for name in [n for n in dict.fromkeys(r["system"] for r in rows) if n not in ("real", "transfer", "plain")]:
    langs = [l for l in ALL if any(cell.get((name, "", s, l)) for s in common)]
    e = per_speaker(name, "", ["en"], common); x = per_speaker(name, "", langs, common)
    out[f"clone|{name}"] = {"en": ci(e.values()), "x": ci(x.values()), "langs": {l: round(sum(per_speaker(name, "", [l], common).values()) / len(common), 3) for l in ["en"] + langs},
                            "near_en": round(sum(near[name, "", "en"]) / len(near[name, "", "en"]), 3), "near_x": round(sum(near[name, "", "x"]) / len(near[name, "", "x"]), 3),
                            "other_en": round(sum(oth[name, "", "en"]) / len(oth[name, "", "en"]), 3), "other_x": round(sum(oth[name, "", "x"]) / len(oth[name, "", "x"]), 3)}
    print(f"{name:9s} en {out[f'clone|{name}']['en']} others({len(langs)}) {out[f'clone|{name}']['x']} near {out[f'clone|{name}']['near_en']:.2f}/{out[f'clone|{name}']['near_x']:.2f}")
    for ft in ("transfer", "plain"):
        for a in AM:
            fe = per_speaker(ft, a, ["en"], common); fx = per_speaker(ft, a, langs, common)
            out[f"{ft}-{name}|{a}"] = {"en": ci([fe[s] - e[s] for s in common]), "x": ci([fx[s] - x[s] for s in common])}
            print(f"   {ft:8s} {LAB[a]:5s} minus {name}: en {out[f'{ft}-{name}|{a}']['en']}  others {out[f'{ft}-{name}|{a}']['x']}")
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], "w"), indent=1)
