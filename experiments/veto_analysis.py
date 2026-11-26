"""veto_analysis.py - EXPLORATORY: what if a sentence must pass BOTH our detector and Otmane's validation?

Rule fixed before looking at results (no tuning, no training):
    pun  <=>  our_probability >= threshold   AND   Otmane's is_potential_pun
Our probabilities are out-of-fold (nested grouped CV, same folds as ranker.py --nested);
Otmane's predictions come from otmane_results.jsonl (compare_otmane.py).
This is a hybrid of two systems, reported as an extra analysis only; it does not replace the main numbers.
"""

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent  # pun_bot/ (pun_core.py and chatbot.py live here)
for _p in (_ROOT, _ROOT / "training", _ROOT / "experiments"):
    _sys.path.insert(0, str(_p))

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

import evaluate as E
import ranker as R
from pun_core import detection_summary

HERE = _ROOT


def oof_probabilities(C: float = 0.3):
    data = E.load_data()
    feats = R.load_feats()
    ids = sorted(data["texts"])
    groups = np.array([R._pun_lemma(data, t) if data["is_pun"].get(t) and t in data["pun_word"] else "~" + t
                       for t in ids])
    prob, tb, tc = {}, {}, {}
    for tr, te in GroupKFold(n_splits=5).split(ids, groups=groups):
        tr_ids, te_ids = [ids[i] for i in tr], [ids[i] for i in te]
        rows, labels, word_part, p_oof = R.detector_oof(data, feats, tr_ids, C)
        det_part = R.fit_lr(rows, labels, 1.0)
        thr_bal, _ = R.balanced_threshold(R._probs(det_part, rows), labels)
        thr_chat = R.chat_threshold(p_oof, labels)
        for t in te_ids:
            idxs, M = feats[t]
            wp = R._probs(word_part, M)
            prob[t] = float(R._probs(det_part, np.array([detection_summary(wp, M)]))[0]) if idxs else 0.0
            tb[t], tc[t] = thr_bal, thr_chat
    return data, ids, prob, tb, tc


def main() -> None:
    data, ids, prob, tb, tc = oof_probabilities()
    his = {}
    for line in (HERE / "results" / "otmane_results.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        his[r["id"]] = bool(r["is_pun_pred"])
    y = np.array([int(data["is_pun"][t]) for t in ids])
    ours_b = np.array([prob[t] >= tb[t] for t in ids])
    ours_c = np.array([prob[t] >= tc[t] for t in ids])
    hers = np.array([his[t] for t in ids])

    def row(name, pred):
        tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
        fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
        P, Rr, F = E.prf(tp, fp, fn)
        print(f"  {name:38s} P={P:.3f} R={Rr:.3f} F1={F:.3f} Acc={(tp + tn) / len(y):.3f}  "
              f"non-puns rejected {tn}/{tn + fp} ({tn / (tn + fp):.0%})  puns kept {tp}/{tp + fn} ({tp / (tp + fn):.0%})")

    print(f"SemEval homographic, n={len(ids)} (puns {int(y.sum())}, non-puns {int((1 - y).sum())})")
    row("ours, balanced threshold", ours_b)
    row("ours, chatbot threshold", ours_c)
    row("Otmane alone", hers)
    row("ours(balanced) AND Otmane", ours_b & hers)
    row("ours(chatbot)  AND Otmane", ours_c & hers)
    row("always pun", np.ones(len(y), bool))


if __name__ == "__main__":
    main()
