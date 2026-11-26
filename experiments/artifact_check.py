"""artifact_check.py - is SemEval's pun / non-pun split separable by surface style alone?

1. Meaning-free features (length, characters, punctuation) -> logistic regression, grouped 5-fold CV.
2. A direct supervised classifier on the Sentence-BERT embedding (grouped CV).
3. That classifier trained on ALL of SemEval, applied to the 16 hand-written sentences of validity.py.

If (1) already separates the classes, high detection scores on this dataset do not show that a model
understands puns, and a classifier trained on it may not transfer to new sentences.

  python experiments/artifact_check.py
"""

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent  # pun_bot/ (pun_core.py and chatbot.py live here)
for _p in (_ROOT, _ROOT / "training", _ROOT / "experiments"):
    _sys.path.insert(0, str(_p))

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import evaluate as E
import ranker as R
import validity as V
from pun_core import PunAnalyzer


def main() -> None:
    data = E.load_data()
    ids = sorted(data["texts"])
    y = np.array([int(data["is_pun"][t]) for t in ids])
    groups = np.array([R._pun_lemma(data, t) if data["is_pun"].get(t) and t in data["pun_word"] else "~" + t
                       for t in ids])

    def cv_auc(X, name):
        p = np.zeros(len(ids))
        for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(X[tr], y[tr])
            p[te] = m.predict_proba(X[te])[:, 1]
        auc = float(roc_auc_score(y, p))
        print(f"{name:52s} AUC = {auc:.3f}", flush=True)
        return auc

    out = {}
    ntok = np.array([len(data["texts"][t]) for t in ids], float)
    nchar = np.array([len(" ".join(data["texts"][t])) for t in ids], float)
    punct = np.array([sum(1 for w in data["texts"][t] if not w.isalpha()) for t in ids], float)
    out["length_only"] = cv_auc(ntok[:, None], "sentence length only (tokens)")
    out["length_chars_punct"] = cv_auc(np.c_[ntok, nchar, punct], "length + characters + punctuation count")

    an = PunAnalyzer()
    emb = an._encode([" ".join(data["texts"][t]) for t in ids])
    out["sbert_embedding_lr"] = cv_auc(emb, "SBERT embedding -> logistic regression")

    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(emb, y)
    sents = V.NEGATIVE + V.POSITIVE
    lab = np.array([0] * len(V.NEGATIVE) + [1] * len(V.POSITIVE))
    p = clf.predict_proba(an._encode(sents))[:, 1]
    out["handwritten_16"] = {"auc": float(roc_auc_score(lab, p)),
                             "accuracy_at_0.5": float(((p >= 0.5) == lab).mean()),
                             "non_puns_called_pun": int(((p >= 0.5) & (lab == 0)).sum())}
    print(f"classifier on 16 hand-written sentences: AUC = {out['handwritten_16']['auc']:.3f}, "
          f"accuracy = {out['handwritten_16']['accuracy_at_0.5']:.2f}, "
          f"non-puns called pun = {out['handwritten_16']['non_puns_called_pun']}/8")
    out["our_wordnet_detector_nested_cv_auc"] = 0.665      # see nested_cv_results.json
    (_ROOT / "results" / "artifact_check_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
