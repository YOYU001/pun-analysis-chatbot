"""calibrate.py - choose the pun-detection threshold tau on the DEV split only.

F1 is degenerate here (72% of the texts are puns, so "always pun" already scores ~0.83),
so tau maximises *balanced accuracy* = (recall on puns + recall on non-puns) / 2.
"""

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent  # pun_bot/ (pun_core.py and chatbot.py live here)
for _p in (_ROOT, _ROOT / "training", _ROOT / "experiments"):
    _sys.path.insert(0, str(_p))

import json

import numpy as np

from evaluate import load_data
from pun_core import TwoStagePunAnalyzer


def main() -> None:
    data = load_data()
    an = TwoStagePunAnalyzer(tau=0.0)
    ids = sorted(data["dev"])
    scores = np.array([an.locate.analyze(data["texts"][i]).pun_score for i in ids])
    gold = np.array([data["is_pun"][i] for i in ids])
    finite = np.where(np.isfinite(scores), scores, -1e9)
    best_t, best_b = 0.0, -1.0
    for t in np.unique(np.quantile(finite, np.linspace(0.01, 0.99, 197))):
        pred = finite >= t
        tpr = (pred & gold).sum() / max(1, gold.sum())
        tnr = (~pred & ~gold).sum() / max(1, (~gold).sum())
        if (tpr + tnr) / 2 > best_b:
            best_t, best_b = float(t), (tpr + tnr) / 2
    pred = finite >= best_t
    print(f"dev texts={len(ids)}  tau={best_t:.4f}  balanced_acc={best_b:.3f}  "
          f"recall(pun)={(pred & gold).sum() / gold.sum():.3f}  recall(non-pun)={(~pred & ~gold).sum() / (~gold).sum():.3f}")
    an.CALIBRATION.write_text(json.dumps({"tau": best_t, "balanced_acc_dev": best_b}), encoding="utf-8")


if __name__ == "__main__":
    main()
