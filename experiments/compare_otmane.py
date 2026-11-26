"""compare_otmane.py - run Otmane's analyzer (group9-pun/pun_analysis.py, unchanged) on OUR data.

His method has no training, so it can be scored on all 2250 SemEval homographic texts with the
same texts / gold answers / metrics as our nested cross-validation:

  S1 detection : his `is_potential_pun`  (his default thresholds 0.26 / 0.10)
  S2 location  : his top-ranked word == gold pun word (string match, lower-case)
  S3 senses    : pun word GIVEN; his two top distinct senses vs gold sense keys (WordNet 3.0 keys)

Results are cached to otmane_results.jsonl so the run can be resumed.

  python experiments/compare_otmane.py --limit 20      # speed test
  python experiments/compare_otmane.py                 # all texts, then the report
  python experiments/compare_otmane.py --report        # report only
"""

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent  # pun_bot/ (pun_core.py and chatbot.py live here)
for _p in (_ROOT, _ROOT / "training", _ROOT / "experiments"):
    _sys.path.insert(0, str(_p))

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = _ROOT
HIS = HERE.parent / "teammate_prototype_otmane"
sys.path.insert(0, str(HIS))
import pun_analysis as P                      # Otmane's module, unchanged   # noqa: E402

from nltk.corpus import wordnet as wn30       # WordNet 3.0 (the version his code uses)  # noqa: E402

import evaluate as E                          # our loader / metrics         # noqa: E402

CACHE = HERE / "results" / "otmane_results.jsonl"


def analyse_all(data, limit=None) -> None:
    done = {}
    if CACHE.exists():
        for line in CACHE.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["id"]] = r
    ids = sorted(data["texts"])
    if limit:
        ids = ids[:limit]
    t0 = time.time()
    with CACHE.open("a", encoding="utf-8") as out:
        for n, tid in enumerate(ids):
            if tid in done:
                continue
            tokens = data["texts"][tid]
            text = " ".join(tokens)
            a = P.analyze_sentence(text)
            best = a.all_word_results[0] if a.all_word_results else None
            rec = {
                "id": tid,
                "is_pun_pred": bool(a.is_potential_pun),
                "best_word": best.word if best else None,
                "confidence": a.confidence,
                "second_validation": (a.top_sense_validation if hasattr(a, "top_sense_validation") else None),
                "second_score": float(best.top_distinct_senses[1].validation_score)
                if best and len(best.top_distinct_senses) >= 2 else 0.0,
                "top_senses": [s.synset_name for s in (best.top_distinct_senses[:2] if best else [])],
            }
            # S3: gold pun word given
            if data["is_pun"].get(tid) and tid in data["pun_word"]:
                gold_idx = data["word_ids"][tid].index(data["pun_word"][tid])
                w = tokens[gold_idx]
                lemma = P.normalize_word(w)
                senses = P.score_senses(text, w, lemma, 10)
                rec["gold_word"] = w
                rec["given_word_senses"] = [s.synset_name for s in P.top_distinct_senses(senses)[:2]]
            out.write(json.dumps(rec) + "\n")
            out.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)


def gold_synsets_30(meaning: str) -> set[str]:
    names = set()
    for k in meaning.split(";"):
        try:
            names.add(wn30.lemma_from_key(k).synset().name())
        except Exception:
            pass
    return names


def report(data) -> None:
    recs = {}
    for line in CACHE.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        recs[r["id"]] = r
    ids = sorted(recs)
    y = np.array([int(data["is_pun"][t]) for t in ids])
    pred = np.array([int(recs[t]["is_pun_pred"]) for t in ids])
    score = np.array([recs[t]["second_score"] for t in ids])
    n = len(ids)
    print(f"Otmane's analyzer on {n} SemEval homographic texts (no training, his default thresholds)")

    def det(ix):
        tp = int(((pred[ix] == 1) & (y[ix] == 1)).sum()); fp = int(((pred[ix] == 1) & (y[ix] == 0)).sum())
        fn = int(((pred[ix] == 0) & (y[ix] == 1)).sum()); tn = int(((pred[ix] == 0) & (y[ix] == 0)).sum())
        P_, R_, F_ = E.prf(tp, fp, fn)
        return P_, R_, F_, (tp + tn) / len(ix), tp, fp, fn, tn

    allx = np.arange(n)
    P_, R_, F_, A_, tp, fp, fn, tn = det(allx)
    rng = np.random.default_rng(0)
    f1s = [det(rng.integers(0, n, n))[2] for _ in range(500)]
    from sklearn.metrics import roc_auc_score
    print(f"  S1 detection: P={P_:.3f} R={R_:.3f} F1={F_:.3f} (95% CI {np.percentile(f1s, 2.5):.3f}-{np.percentile(f1s, 97.5):.3f}) "
          f"Acc={A_:.3f}  [tp={tp} fp={fp} fn={fn} tn={tn}]")
    print(f"     non-puns rejected: {tn}/{tn + fp}; puns recognised: {tp}/{tp + fn}")
    print(f"     ROC-AUC of his second-sense validation score (proxy): {roc_auc_score(y, score):.3f}")

    pun_ids = [t for t in ids if data["is_pun"].get(t) and t in data["pun_word"]]
    ok = []
    for t in pun_ids:
        gold = data["texts"][t][data["word_ids"][t].index(data["pun_word"][t])].lower()
        bw = (recs[t]["best_word"] or "").lower()
        ok.append(bw == gold)
    ok = np.array(ok)
    lo, hi = np.percentile([ok[rng.integers(0, len(ok), len(ok))].mean() for _ in range(1000)], [2.5, 97.5])
    print(f"  S2 location accuracy = {ok.mean():.3f} (95% CI {lo:.3f}-{hi:.3f}), n={len(ok)}")

    judged = []
    for t in pun_ids:
        if "given_word_senses" not in recs[t]:
            continue
        tokens, wids, senses = data["interp_texts"].get(t, (None, None, None)) if t in data["interp_texts"] else (None, None, "")
        if not senses or "2" not in senses:
            continue
        wid = wids[senses.index("2")]
        if wid not in data["interp_gold"]:
            continue
        g = data["interp_gold"][wid]
        g1, g2 = gold_synsets_30(g[0]), gold_synsets_30(g[1])
        if g1 and g2:
            judged.append((t, g1, g2))
    arr = []
    for t, g1, g2 in judged:
        p = recs[t]["given_word_senses"]
        if len(p) < 2:
            arr.append((0, 0))
            continue
        arr.append((1, int((p[0] in g1 and p[1] in g2) or (p[0] in g2 and p[1] in g1))))
    arr = np.array(arr)

    def f1(ix):
        a, c = arr[ix, 0].sum(), arr[ix, 1].sum()
        pp, rr = (c / a if a else 0.0), c / len(ix)
        return 2 * pp * rr / (pp + rr) if pp + rr else 0.0

    lo, hi = np.percentile([f1(rng.integers(0, len(arr), len(arr))) for _ in range(500)], [2.5, 97.5])
    print(f"  S3 sense identification (gold word given): F1 = {f1(np.arange(len(arr))):.3f} "
          f"(95% CI {lo:.3f}-{hi:.3f}), n={len(arr)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    data = E.load_data()
    if not a.report:
        analyse_all(data, a.limit)
    report(data)


if __name__ == "__main__":
    main()
