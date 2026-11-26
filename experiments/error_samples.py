"""error_samples.py - export wrong predictions for hand analysis (teammates fill in `error_type`).

Uses the final model (trained on DEV only) and looks only at TEST texts, so the examples are not
training texts. Two files are written to error_analysis/:

  location_errors.csv : pun word chosen wrongly (50 random wrong cases)
  sense_errors.csv    : pun word given, the two meanings chosen wrongly (50 random wrong cases)

Suggested error_type labels: different-POS | idiom/phrase | rare sense (obscure gloss) | wrong cue word |
fine-grained senses (near-synonyms) | other.

  python experiments/error_samples.py
"""

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent  # pun_bot/ (pun_core.py and chatbot.py live here)
for _p in (_ROOT, _ROOT / "training", _ROOT / "experiments"):
    _sys.path.insert(0, str(_p))

import csv
import random
from pathlib import Path

import numpy as np

import evaluate as E
import ranker as R
from pun_core import LearnedPunModel, PunAnalyzer, PunConfig, TwoStagePunAnalyzer, wn

OUT = _ROOT / "results" / "error_analysis"
N = 50


def gold_gloss(meaning: str) -> str:
    names = [s for s in (E.key_to_synset(k) for k in meaning.split(";")) if s]
    seen, out = set(), []
    for n in names:
        if n not in seen:
            seen.add(n)
            out.append(f"[{n}] {wn.synset(n).definition()}")
    return " | ".join(out[:2])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    data = E.load_data()
    feats = R.load_feats()
    model = LearnedPunModel.load(TwoStagePunAnalyzer.MODEL)
    test = sorted(data["test"])
    rng = random.Random(42)

    # ---- location errors
    wrong = []
    for t in test:
        if not (data["is_pun"].get(t) and t in data["pun_word"]):
            continue
        idxs, M = feats[t]
        if not idxs:
            continue
        pred = idxs[int(np.argmax(model.word_probs(M)))]
        gold = data["word_ids"][t].index(data["pun_word"][t])
        if pred != gold:
            wrong.append((t, " ".join(data["texts"][t]), data["texts"][t][gold], data["texts"][t][pred]))
    rng.shuffle(wrong)
    with open(OUT / "location_errors.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["text_id", "sentence", "gold_pun_word", "predicted_word", "error_type", "notes"])
        for row in wrong[:N]:
            w.writerow([*row, "", ""])
    print(f"location: {len(wrong)} wrong among test puns; wrote {min(N, len(wrong))}")

    # ---- sense errors (gold pun word given)
    an = PunAnalyzer(PunConfig(scoring="hybrid", mask=True, gamma=0.03))
    cands = [t for t in test if t in data["interp_texts"]]
    rng.shuffle(cands)
    rows = []
    for t in cands:
        tokens, wids, senses = data["interp_texts"][t]
        if "2" not in senses:
            continue
        idx = senses.index("2")
        wid = wids[idx]
        if wid not in data["interp_gold"]:
            continue
        g1, g2 = E.resolve_gold(data["interp_gold"][wid])
        if not g1 or not g2:
            continue
        r = an.analyze(tokens, target_index=idx)
        if len(r.senses) != 2:
            continue
        p = [s.synset for s in r.senses]
        if (p[0] in g1 and p[1] in g2) or (p[0] in g2 and p[1] in g1):
            continue
        rows.append([t, " ".join(tokens), tokens[idx],
                     f"[{p[0]}] {r.senses[0].gloss} | [{p[1]}] {r.senses[1].gloss}",
                     gold_gloss(data["interp_gold"][wid][0]), gold_gloss(data["interp_gold"][wid][1]), "", ""])
        if len(rows) >= N:
            break
    with open(OUT / "sense_errors.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["text_id", "sentence", "pun_word", "predicted_senses", "gold_meaning_1", "gold_meaning_2",
                    "error_type", "notes"])
        w.writerows(rows)
    print(f"sense: wrote {len(rows)} wrong cases")


if __name__ == "__main__":
    main()
