"""validity.py - Milestone 4: testing the validity of identified senses in context.

Five checks (the 5th, baselines on SemEval, lives in evaluate.py / README):
  1. Contrastive examples      : same word, different meaning -> different sense selected
  2. Structure change          : same meaning, different syntax -> same sense selected
  3. Removing domain cues      : cue removed -> evidence for the domain sense drops
  4. Negative / trap sentences : ordinary sentences should not be called puns
  + sense-selection accuracy against hand-written expected meanings, compared to MFS and Lesk.

Expected meanings are given as gloss keywords; the script verifies that every keyword set
matches at least one WordNet 3.1 sense of the word (otherwise it is a data error).

  python experiments/validity.py
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent  # pun_bot/ (pun_core.py and chatbot.py live here)
for _p in (_ROOT, _ROOT / "training", _ROOT / "experiments"):
    _sys.path.insert(0, str(_p))


import json
from pathlib import Path

import numpy as np

import evaluate as E
from pun_core import PunAnalyzer, PunConfig, TwoStagePunAnalyzer, wn

# ---------------------------------------------------------------- hand-written test sets
# 1. contrastive: (word, sentence A, keywords A, sentence B, keywords B)
CONTRASTIVE = [
    ("bank", "I deposited my money at the bank.", ["financial", "deposit", "money"],
     "We sat on the river bank and watched the water.", ["slope", "sloping", "land"]),
    ("bat", "The bat flew out of the cave at night.", ["nocturnal", "mammal", "flying"],
     "He swung the bat and hit the ball.", ["club", "wooden", "baseball"]),
    ("match", "He struck a match to light the candle.", ["lighter", "wooden", "flame", "ignit"],
     "The two teams played a close match.", ["contest", "game", "competition"]),
    ("pitcher", "The pitcher poured lemonade for everyone.", ["container", "jug", "pour"],
     "The pitcher threw a fastball to the batter.", ["baseball", "throws", "player"]),
    ("mouse", "The mouse ran under the kitchen table.", ["rodent", "small"],
     "I moved the mouse and clicked the icon.", ["computer", "device", "cursor"]),
    ("crane", "The crane lifted the steel beam onto the building.", ["lifts", "machine", "heavy", "derrick"],
     "The crane stood quietly in the shallow water.", ["bird", "wading", "long"]),
    ("seal", "The seal balanced a ball on its nose.", ["mammal", "aquatic", "fin"],
     "She broke the wax seal on the envelope.", ["stamp", "wax", "closure", "fastener"]),
]

# 2. paraphrase: (word, sentence A, sentence B, keywords of the expected meaning)
PARAPHRASE = [
    ("bill", "The bill shocked the electrician.", "The electrician was shocked by the bill.",
     ["statement", "money", "owed", "itemized"]),
    ("bank", "The bank approved the loan quickly.", "The loan was approved quickly by the bank.",
     ["financial", "deposit", "money"]),
    ("pitcher", "The pitcher threw the ball to first base.", "The ball was thrown to first base by the pitcher.",
     ["baseball", "throws", "player"]),
    ("bat", "A bat flew out of the dark cave.", "Out of the dark cave flew a bat.",
     ["nocturnal", "mammal", "flying"]),
    ("mouse", "The mouse ate the cheese in the kitchen.", "In the kitchen, the cheese was eaten by the mouse.",
     ["rodent", "small"]),
    ("spring", "The spring in the old mattress broke.", "The old mattress had a spring that broke.",
     ["elastic", "device", "metal", "coil"]),
]

# 3. remove domain cue: (word, sentence with cue, sentence without cue, keywords of the domain sense)
CUE_REMOVAL = [
    ("shocked", "The electrician was shocked when he received the bill.",
     "The customer was shocked when he received the bill.", ["electric"]),
    ("bass", "The fisherman reeled in a big bass.", "The man picked up a big bass.", ["fish"]),
    ("crane", "The construction worker watched the crane.", "The man watched the crane.",
     ["lifts", "machine", "heavy", "derrick"]),
    ("keys", "The pianist adjusted the keys.", "The man adjusted the keys.", ["piano", "keyboard", "lever"]),
    ("court", "The tennis player walked onto the court.", "The man walked onto the court.",
     ["game", "sport", "playing"]),
    ("bat", "The baseball player grabbed the bat.", "The man grabbed the bat.",
     ["club", "wooden", "baseball"]),
]

# 4. negative (ordinary sentences) and positive controls (known puns)
NEGATIVE = [
    "The electrician fixed the outlet.",
    "I deposited the check at the bank.",
    "The fisherman caught a large bass.",
    "She planted tulips in the garden.",
    "The teacher graded the exams last night.",
    "The pitcher threw a fastball to the batter.",
    "He walked his dog around the block.",
    "We had pasta for dinner and watched a movie.",
]
POSITIVE = [
    "I used to be a banker, but I lost interest.",
    "The electrician was shocked when he received the bill.",
    "I used to work in a shoe recycling shop. It was sole destroying.",
    "Time flies like an arrow; fruit flies like a banana.",
    "I'm reading a book about anti-gravity. It's impossible to put down.",
    "The past, present and future walked into a bar. It was tense.",
    "I wondered why the baseball was getting bigger. Then it hit me.",
    "The scarecrow won an award because he was outstanding in his field.",
]


# ---------------------------------------------------------------- helpers
def sense_text(syn) -> str:
    return (syn.definition() + " " + " ".join(l.name() for l in syn.lemmas())).lower()


def matching(syns, keywords) -> list[int]:
    return [i for i, s in enumerate(syns) if any(k in sense_text(s) for k in keywords)]


def find_index(tokens: list[str], word: str) -> int:
    return next(i for i, t in enumerate(tokens) if t.lower() == word.lower())


def top_senses(an: PunAnalyzer, sentence: str, word: str):
    """-> dict with ours / mfs / lesk top-1 synset index (into the same synset list)."""
    tokens = PunAnalyzer.tokenize(sentence)
    idx = find_index(tokens, word)
    syns, ev = an.sense_evidence(tokens, idx)
    lesk = E.lesk_top2(syns, tokens, idx)
    return {
        "syns": syns, "ev": ev, "idx": idx,
        "ours": int(np.argmax(ev)),
        "mfs": 0,
        "lesk": syns.index(lesk[0]) if lesk else 0,
    }


def validate_keywords(name: str, word: str, groups: list[list[str]], an: PunAnalyzer, problems: list[str]) -> None:
    syns = wn.synsets(word.lower())
    for kws in groups:
        if not matching(syns, kws):
            problems.append(f"[{name}] no WordNet sense of '{word}' matches keywords {kws}")


# ---------------------------------------------------------------- tests
def run() -> dict:
    sense_an = PunAnalyzer(PunConfig(scoring="hybrid", mask=True, gamma=0.03))
    problems: list[str] = []
    out: dict = {}

    # ---- 1. contrastive
    rows, hits = [], {"ours": 0, "mfs": 0, "lesk": 0}
    differ = {"ours": 0, "mfs": 0, "lesk": 0}
    for word, sa, ka, sb, kb in CONTRASTIVE:
        validate_keywords("contrastive", word, [ka, kb], sense_an, problems)
        a, b = top_senses(sense_an, sa, word), top_senses(sense_an, sb, word)
        ma, mb = set(matching(a["syns"], ka)), set(matching(b["syns"], kb))
        row = {"word": word}
        for m in ("ours", "mfs", "lesk"):
            ok_a, ok_b = a[m] in ma, b[m] in mb
            hits[m] += ok_a + ok_b
            differ[m] += a[m] != b[m]
            row[m] = f"{'✓' if ok_a else '✗'}{'✓' if ok_b else '✗'}"
        row["ours_A"] = a["syns"][a["ours"]].name()
        row["ours_B"] = b["syns"][b["ours"]].name()
        rows.append(row)
    n = len(CONTRASTIVE)
    out["contrastive"] = {"n_pairs": n, "rows": rows,
                          "sense_correct": {m: f"{hits[m]}/{2 * n}" for m in hits},
                          "different_sense_pairs": {m: f"{differ[m]}/{n}" for m in differ}}

    # ---- 2. paraphrase
    rows, same, correct = [], {"ours": 0, "mfs": 0, "lesk": 0}, {"ours": 0, "mfs": 0, "lesk": 0}
    for word, sa, sb, kws in PARAPHRASE:
        validate_keywords("paraphrase", word, [kws], sense_an, problems)
        a, b = top_senses(sense_an, sa, word), top_senses(sense_an, sb, word)
        exp = set(matching(a["syns"], kws))
        row = {"word": word}
        for m in same:
            same[m] += a[m] == b[m]
            correct[m] += (a[m] in exp) + (b[m] in exp)
            row[m] = "same" if a[m] == b[m] else "DIFFERENT"
        row["ours_A"], row["ours_B"] = a["syns"][a["ours"]].name(), b["syns"][b["ours"]].name()
        rows.append(row)
    n = len(PARAPHRASE)
    out["paraphrase"] = {"n_pairs": n, "rows": rows,
                         "same_sense": {m: f"{same[m]}/{n}" for m in same},
                         "sense_correct": {m: f"{correct[m]}/{2 * n}" for m in correct}}

    # ---- 3. remove domain cue
    rows, drops, flips = [], [], 0
    for word, sw, so, kws in CUE_REMOVAL:
        validate_keywords("cue_removal", word, [kws], sense_an, problems)
        a, b = top_senses(sense_an, sw, word), top_senses(sense_an, so, word)
        dom = matching(a["syns"], kws)
        ev_a, ev_b = max(a["ev"][i] for i in dom), max(b["ev"][i] for i in dom)
        top_with, top_without = a["ours"] in dom, b["ours"] in dom
        flips += top_with and not top_without
        drops.append(ev_a - ev_b)
        rows.append({"word": word, "evidence_with": round(float(ev_a), 3), "evidence_without": round(float(ev_b), 3),
                     "drop": round(float(ev_a - ev_b), 3), "domain_sense_top_with": top_with,
                     "domain_sense_top_without": top_without})
    n = len(CUE_REMOVAL)
    out["cue_removal"] = {"n": n, "rows": rows, "evidence_dropped": f"{sum(d > 0 for d in drops)}/{n}",
                          "mean_drop": round(float(np.mean(drops)), 3),
                          "domain_sense_lost_top_rank": f"{flips}/{n}"}

    # ---- 4. negative vs positive controls (detection at both operating points)
    two = TwoStagePunAnalyzer()
    spec = two.learned.spec
    def probs(sentences):
        res = []
        for s in sentences:
            r = two.analyze(s)
            res.append((s, r.pun_score, r.pun_word))
        return res
    neg, pos = probs(NEGATIVE), probs(POSITIVE)
    out["negative"] = {
        "thresholds": {"balanced": spec["det_threshold"], "chatbot": spec["chat_threshold"]},
        "non_pun_rejected_balanced": f"{sum(p < spec['det_threshold'] for _, p, _ in neg)}/{len(neg)}",
        "non_pun_rejected_chatbot": f"{sum(p < spec['chat_threshold'] for _, p, _ in neg)}/{len(neg)}",
        "pun_accepted_balanced": f"{sum(p >= spec['det_threshold'] for _, p, _ in pos)}/{len(pos)}",
        "pun_accepted_chatbot": f"{sum(p >= spec['chat_threshold'] for _, p, _ in pos)}/{len(pos)}",
        "mean_p_non_pun": round(float(np.mean([p for _, p, _ in neg])), 3),
        "mean_p_pun": round(float(np.mean([p for _, p, _ in pos])), 3),
        "non_pun_rows": [(s, round(float(p), 2), w) for s, p, w in neg],
        "pun_rows": [(s, round(float(p), 2), w) for s, p, w in pos],
    }
    out["data_problems"] = problems
    return out


def show(out: dict) -> None:
    c = out["contrastive"]
    print(f"\n=== 1. Contrastive examples ({c['n_pairs']} words x 2 sentences)")
    print("   word      ours  MFS   Lesk   | ours picks (A / B)")
    for r in c["rows"]:
        print(f"   {r['word']:9s} {r['ours']:5s} {r['mfs']:5s} {r['lesk']:5s}  | {r['ours_A']} / {r['ours_B']}")
    print(f"   expected sense chosen   : {c['sense_correct']}")
    print(f"   different sense A vs B  : {c['different_sense_pairs']}")

    p = out["paraphrase"]
    print(f"\n=== 2. Structure change, same meaning ({p['n_pairs']} pairs)")
    for r in p["rows"]:
        print(f"   {r['word']:9s} ours:{r['ours']:9s} MFS:{r['mfs']:9s} Lesk:{r['lesk']:9s} | {r['ours_A']} / {r['ours_B']}")
    print(f"   same sense in both      : {p['same_sense']}")
    print(f"   expected sense chosen   : {p['sense_correct']}")

    r3 = out["cue_removal"]
    print(f"\n=== 3. Removing domain cues ({r3['n']} sets)")
    for r in r3["rows"]:
        print(f"   {r['word']:8s} evidence {r['evidence_with']:.3f} -> {r['evidence_without']:.3f}  "
              f"(drop {r['drop']:+.3f})  top-sense is domain sense: {r['domain_sense_top_with']} -> {r['domain_sense_top_without']}")
    print(f"   evidence dropped        : {r3['evidence_dropped']}   mean drop {r3['mean_drop']:+.3f}")
    print(f"   domain sense lost rank 1: {r3['domain_sense_lost_top_rank']}")

    n = out["negative"]
    print(f"\n=== 4. Negative / trap sentences  (thresholds: {n['thresholds']})")
    for s, pr, w in n["non_pun_rows"]:
        print(f"   non-pun  p={pr:.2f} word={w!s:12s} {s}")
    for s, pr, w in n["pun_rows"]:
        print(f"   pun      p={pr:.2f} word={w!s:12s} {s}")
    print(f"   non-puns rejected  balanced {n['non_pun_rejected_balanced']}   chatbot {n['non_pun_rejected_chatbot']}")
    print(f"   puns accepted      balanced {n['pun_accepted_balanced']}   chatbot {n['pun_accepted_chatbot']}")
    print(f"   mean p: non-pun {n['mean_p_non_pun']}  pun {n['mean_p_pun']}")
    if out["data_problems"]:
        print("\n!!! DATA PROBLEMS in the hand-written sets:")
        for x in out["data_problems"]:
            print("   ", x)


if __name__ == "__main__":
    result = run()
    show(result)
    (_ROOT / "results" / "validity_results.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
