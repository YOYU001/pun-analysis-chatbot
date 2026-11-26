"""band_analysis.py - how reliable is a three-way answer (pun / unsure / not a pun)?

Bands use the two thresholds that were fixed on training folds in advance (no new tuning):
    p <  chatbot threshold (keeps >= 90% of puns above it)  -> "not a pun"
    chatbot <= p < balanced threshold                        -> "unsure"
    p >= balanced threshold                                  -> "pun"
Probabilities are out-of-fold (nested grouped CV, same folds as ranker.py --nested).
"""

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent  # pun_bot/ (pun_core.py and chatbot.py live here)
for _p in (_ROOT, _ROOT / "training", _ROOT / "experiments"):
    _sys.path.insert(0, str(_p))

import numpy as np

from veto_analysis import oof_probabilities


def main() -> None:
    data, ids, prob, tb, tc = oof_probabilities()
    y = np.array([int(data["is_pun"][t]) for t in ids])
    p = np.array([prob[t] for t in ids])
    lo = np.array([tc[t] for t in ids])
    hi = np.array([tb[t] for t in ids])
    # (per-fold thresholds; balanced threshold may fall below the chatbot one in a fold -> treat as 'pun')
    band = np.where(p >= np.maximum(hi, lo), "pun", np.where(p < lo, "not a pun", "unsure"))
    n = len(ids)
    print(f"three-way answer on {n} SemEval texts (puns {int(y.sum())} = {y.mean():.0%})")
    for b in ("not a pun", "unsure", "pun"):
        m = band == b
        print(f"  says '{b:9s}': {m.sum():4d} texts ({m.mean():.0%});  really puns: {y[m].mean():.0%}  "
              f"-> {'correct' if b != 'not a pun' else 'wrong'} for {(y[m] == (b == 'pun')).mean():.0%}"
              if b != "unsure" else
              f"  says '{b:9s}': {m.sum():4d} texts ({m.mean():.0%});  really puns: {y[m].mean():.0%}")
    decided = band != "unsure"
    acc = ((band == "pun") == (y == 1))[decided].mean()
    print(f"  accuracy on the texts it commits to: {acc:.3f} (coverage {decided.mean():.0%}); "
          f"always-pun accuracy on the same texts: {y[decided].mean():.3f}")
    print(f"  pun share overall {y.mean():.0%}; pun share among 'not a pun' answers {y[band == 'not a pun'].mean():.0%}")


if __name__ == "__main__":
    main()
