"""ranker.py - small supervised calibration on top of the WordNet + Sentence-BERT scores.

Word ranker  : logistic regression over per-word features -> which word is the pun word.
Pun detector : logistic regression over summaries of the word probabilities -> pun / not pun.

Features use only scores and WordNet statistics (no token position, no sentence length).
Training uses the DEV split only; TEST is touched once, by `--final`.

  python training/ranker.py --build   # extract features for all texts (slow, cached to features.json)
  python training/ranker.py --cv      # grouped 5-fold CV on DEV (model selection)
  python training/ranker.py --train   # fit on all DEV, write ranker_model.json
  python training/ranker.py --final   # evaluate ranker_model.json on TEST (run once)
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent  # pun_bot/ (pun_core.py and chatbot.py live here)
for _p in (_ROOT, _ROOT / "training", _ROOT / "experiments"):
    _sys.path.insert(0, str(_p))


import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import evaluate as E
from pun_core import (N_FEATURES, PunConfig, RANKER_CONFIGS, LearnedPunModel, PunAnalyzer,
                      TwoStagePunAnalyzer, candidate_features, detection_summary)

CACHE = _ROOT / "results" / "features.json"


# ------------------------------------------------------------------ features
def build() -> None:
    data = E.load_data()
    analyzers = {n: PunAnalyzer(c) for n, c in RANKER_CONFIGS.items()}
    out, ids = {}, sorted(data["texts"])
    for n, tid in enumerate(ids):
        idxs, X = candidate_features(analyzers, data["texts"][tid])
        out[tid] = (idxs, X.tolist())
        if n % 250 == 0:
            print(f"  features {n}/{len(ids)}", flush=True)
    CACHE.write_text(json.dumps(out), encoding="utf-8")
    print("saved", CACHE)


def load_feats():
    raw = json.loads(CACHE.read_text(encoding="utf-8"))
    return {t: (idxs, np.array(M, dtype=float).reshape(len(idxs), N_FEATURES)) for t, (idxs, M) in raw.items()}


def _pun_lemma(data, tid: str) -> str:
    toks, wids = data["texts"][tid], data["word_ids"][tid]
    w = toks[wids.index(data["pun_word"][tid])].lower()
    return E.wn.morphy(w) or w


def word_table(data, feats, ids):
    X, y, g = [], [], []
    for tid in ids:
        if tid not in feats or not data["is_pun"].get(tid) or tid not in data["pun_word"]:
            continue
        idxs, M = feats[tid]
        for i, row in zip(idxs, M):
            X.append(row)
            y.append(int(data["word_ids"][tid][i] == data["pun_word"][tid]))
            g.append(tid)
    return np.array(X), np.array(y), np.array(g)


def fit_lr(X, y, C: float):
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(X), y)
    return {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}


def _probs(part, M):
    return LearnedPunModel._lr(part, M) if len(M) else np.zeros(0)


# ------------------------------------------------------------------ evaluation helpers
def loc_correct(data, feats, part, tids) -> tuple[int, int]:
    ok = 0
    for t in tids:
        idxs, M = feats[t]
        if idxs:
            ok += data["word_ids"][t][idxs[int(np.argmax(_probs(part, M)))]] == data["pun_word"][t]
    return ok, len(tids)


def oof_detection_rows(data, feats, dev_ids, C: float):
    """Out-of-fold detector features for DEV (the word model never saw the text it scores)."""
    X, y, g = word_table(data, feats, dev_ids)
    grp = np.array([_pun_lemma(data, t) for t in g])
    fold_of = {}
    for k, (_, va) in enumerate(GroupKFold(n_splits=5).split(X, y, grp)):
        for t in set(g[va]):
            fold_of[t] = k
    models = []
    for k in range(5):
        tr = np.array([fold_of[t] != k for t in g])
        models.append(fit_lr(X[tr], y[tr], C))
    full = fit_lr(X, y, C)
    rows, labels = [], []
    for t in dev_ids:
        idxs, M = feats[t]
        part = models[fold_of[t]] if t in fold_of else full      # non-pun texts were never trained on
        rows.append(detection_summary(_probs(part, M), M))
        labels.append(int(data["is_pun"][t]))
    return np.array(rows), np.array(labels), full


def balanced_threshold(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    best_t, best_b = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        pred = p >= t
        b = ((pred & (y == 1)).sum() / max(1, (y == 1).sum()) + (~pred & (y == 0)).sum() / max(1, (y == 0).sum())) / 2
        if b > best_b:
            best_t, best_b = float(t), float(b)
    return best_t, best_b


def detector_oof(data, feats, dev, C: float):
    """Out-of-fold detector probabilities for DEV (grouped by pun word)."""
    rows, labels, word_part = oof_detection_rows(data, feats, dev, C)
    groups = np.array([_pun_lemma(data, t) if data["is_pun"][t] and t in data["pun_word"] else "~" + t for t in dev])
    p = np.zeros(len(dev))
    for tr, va in GroupKFold(n_splits=5).split(rows, labels, groups):
        part = fit_lr(rows[tr], labels[tr], 1.0)
        p[va] = _probs(part, rows[va])
    return rows, labels, word_part, p


PUN_RECALL_TARGET = 0.90   # fixed in advance (chatbot operating point)


def chat_threshold(p: np.ndarray, y: np.ndarray) -> float:
    """Largest threshold that still recognises >= 90% of the puns on DEV (out-of-fold)."""
    best = 0.0
    for t in np.linspace(0.0, 0.95, 96):
        if ((p >= t) & (y == 1)).sum() / max(1, (y == 1).sum()) >= PUN_RECALL_TARGET:
            best = float(t)
    return best


def cv(C: float = 0.3) -> None:
    data = E.load_data()
    feats = load_feats()
    dev = sorted(data["dev"])
    X, y, g = word_table(data, feats, dev)
    grp = np.array([_pun_lemma(data, t) for t in g])
    ok = tot = 0
    for tr, va in GroupKFold(n_splits=5).split(X, y, grp):
        part = fit_lr(X[tr], y[tr], C)
        a, b = loc_correct(data, feats, part, sorted(set(g[va])))
        ok, tot = ok + a, tot + b
    base = sum(1 for t in sorted(set(g)) if feats[t][0]
               and data["word_ids"][t][feats[t][0][int(np.argmax(feats[t][1][:, 0]))]] == data["pun_word"][t])
    print(f"C={C}  DEV location (grouped 5-fold CV): {ok / tot:.3f}   rule-based: {base / len(set(g)):.3f}   n={tot}")

    rows, labels, _ = oof_detection_rows(data, feats, dev, C)
    det_oof = np.zeros(len(dev))
    groups = np.array([_pun_lemma(data, t) if data["is_pun"][t] and t in data["pun_word"] else "~" + t for t in dev])
    for tr, va in GroupKFold(n_splits=5).split(rows, labels, groups):
        part = fit_lr(rows[tr], labels[tr], 1.0)
        det_oof[va] = _probs(part, rows[va])
    thr, bal = balanced_threshold(det_oof, labels)
    pred = det_oof >= thr
    tp, fp = int((pred & (labels == 1)).sum()), int((pred & (labels == 0)).sum())
    fn, tn = int((~pred & (labels == 1)).sum()), int((~pred & (labels == 0)).sum())
    p, r, f = E.prf(tp, fp, fn)
    print(f"DEV detection (OOF): thr={thr:.2f} balanced_acc={bal:.3f}  P={p:.3f} R={r:.3f} F1={f:.3f} "
          f"Acc={(tp + tn) / len(dev):.3f}  [tp={tp} fp={fp} fn={fn} tn={tn}]")


def train(C: float = 0.3) -> None:
    data = E.load_data()
    feats = load_feats()
    dev = sorted(data["dev"])
    rows, labels, word_part, p_oof = detector_oof(data, feats, dev, C)
    det_part = fit_lr(rows, labels, 1.0)
    thr, bal = balanced_threshold(_probs(det_part, rows), labels)
    chat = chat_threshold(p_oof, labels)
    spec = {"word": word_part, "detector": det_part, "det_threshold": thr,
            "chat_threshold": chat, "dev_balanced_acc_insample": bal}
    TwoStagePunAnalyzer.MODEL.write_text(json.dumps(spec), encoding="utf-8")
    print(f"saved {TwoStagePunAnalyzer.MODEL.name}   balanced thr={thr:.2f}   chat thr={chat:.2f} "
          f"(pun recall >= {PUN_RECALL_TARGET:.0%} on DEV, out-of-fold)")


def final() -> None:
    data = E.load_data()
    feats = load_feats()
    model = LearnedPunModel.load(TwoStagePunAnalyzer.MODEL)
    test = sorted(data["test"])
    pun_ids = [t for t in test if data["is_pun"].get(t) and t in data["pun_word"]]
    ok, n = loc_correct(data, feats, model.spec["word"], pun_ids)
    probs = {}
    for t in test:
        idxs, M = feats[t]
        probs[t] = model.pun_prob(model.word_probs(M), M) if idxs else 0.0
    print(f"TEST (n={len(test)}; trained on DEV only; thresholds fixed on DEV)")
    for name, thr in (("balanced", model.spec["det_threshold"]), ("chatbot", model.spec["chat_threshold"])):
        d = E.detection_metrics(data["is_pun"], {t: probs[t] >= thr for t in test}, test)
        print(f"  S1 detection [{name:8s} thr={thr:.2f}] P={d['P']:.3f} R={d['R']:.3f} F1={d['F1']:.3f} "
              f"Acc={d['Acc']:.3f}  [tp={d['tp']} fp={d['fp']} fn={d['fn']} tn={d['tn']}]")
    allp = E.detection_metrics(data["is_pun"], {t: True for t in test}, test)
    print(f"  S1 baseline always-pun            P={allp['P']:.3f} R={allp['R']:.3f} F1={allp['F1']:.3f} Acc={allp['Acc']:.3f}")
    # ranking quality of the detector score, independent of any threshold
    from sklearn.metrics import roc_auc_score
    y = [int(data["is_pun"][t]) for t in test]
    print(f"  S1 ROC-AUC of detector score      {roc_auc_score(y, [probs[t] for t in test]):.3f}   (0.5 = chance)")
    print(f"  S2 location  : accuracy(P=R=F1) = {ok / n:.3f}  (n={n})")


# ------------------------------------------------------------------ nested cross-validation
def _bootstrap(values_fn, n_items: int, reps: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    stats = [values_fn(rng.integers(0, n_items, n_items)) for _ in range(reps)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def nested(C: float = 0.3) -> None:
    """Every text is scored by a model that never saw its pun word.
    Outer 5 folds (grouped by pun word) give the estimate; inside each outer training part the word
    model, the detector and BOTH detection thresholds are fitted again, so nothing is tuned on the
    texts being scored and no split is reused."""
    from sklearn.metrics import roc_auc_score
    data = E.load_data()
    feats = load_feats()
    ids = sorted(data["texts"])
    groups = np.array([_pun_lemma(data, t) if data["is_pun"].get(t) and t in data["pun_word"] else "~" + t
                       for t in ids])
    p_det, loc_idx, thr_bal_of, thr_chat_of = {}, {}, {}, {}
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(ids, groups=groups)):
        tr_ids, te_ids = [ids[i] for i in tr], [ids[i] for i in te]
        rows, labels, word_part, p_oof = detector_oof(data, feats, tr_ids, C)
        det_part = fit_lr(rows, labels, 1.0)
        thr_bal, _ = balanced_threshold(_probs(det_part, rows), labels)
        thr_chat = chat_threshold(p_oof, labels)
        for t in te_ids:
            idxs, M = feats[t]
            if not idxs:
                p_det[t], loc_idx[t] = 0.0, None
            else:
                wp = _probs(word_part, M)
                p_det[t] = float(_probs(det_part, np.array([detection_summary(wp, M)]))[0])
                loc_idx[t] = idxs[int(np.argmax(wp))]
            thr_bal_of[t], thr_chat_of[t] = thr_bal, thr_chat
        print(f"  fold {k + 1}/5  train={len(tr_ids)} test={len(te_ids)}  "
              f"thr_balanced={thr_bal:.2f}  thr_chat={thr_chat:.2f}", flush=True)

    y = np.array([int(data["is_pun"][t]) for t in ids])
    prob = np.array([p_det[t] for t in ids])
    tb = np.array([thr_bal_of[t] for t in ids])
    tc = np.array([thr_chat_of[t] for t in ids])
    out = {"n_texts": len(ids)}

    def det_stats(pred, idx):
        yy, pp = y[idx], pred[idx]
        tp, fp = int((pp & (yy == 1)).sum()), int((pp & (yy == 0)).sum())
        fn, tn = int((~pp & (yy == 1)).sum()), int((~pp & (yy == 0)).sum())
        P, R, F = E.prf(tp, fp, fn)
        return {"P": P, "R": R, "F1": F, "Acc": (tp + tn) / max(1, len(idx)),
                "tp": tp, "fp": fp, "fn": fn, "tn": tn}

    allx = np.arange(len(ids))
    print(f"\nNESTED grouped 5-fold CV over all {len(ids)} texts (homographic)")
    for name, pred in (("balanced", prob >= tb), ("chatbot", prob >= tc), ("always-pun", np.ones(len(ids), bool))):
        st = det_stats(pred, allx)
        lo, hi = _bootstrap(lambda ix, pred=pred: det_stats(pred, ix)["F1"], len(ids), reps=500)
        out[f"detection_{name}"] = {**st, "F1_CI95": [lo, hi]}
        print(f"  S1 detection [{name:10s}] P={st['P']:.3f} R={st['R']:.3f} F1={st['F1']:.3f} "
              f"(95% CI {lo:.3f}-{hi:.3f}) Acc={st['Acc']:.3f}  "
              f"[tp={st['tp']} fp={st['fp']} fn={st['fn']} tn={st['tn']}]", flush=True)
    auc = float(roc_auc_score(y, prob))
    lo, hi = _bootstrap(lambda ix: roc_auc_score(y[ix], prob[ix]) if 0 < y[ix].sum() < len(ix) else 0.5,
                        len(ids), reps=300)
    out["detection_auc"] = {"auc": auc, "CI95": [lo, hi]}
    print(f"  S1 ROC-AUC = {auc:.3f} (95% CI {lo:.3f}-{hi:.3f})", flush=True)

    pun_ids = [t for t in ids if data["is_pun"].get(t) and t in data["pun_word"]]
    ok = np.array([loc_idx[t] is not None and data["word_ids"][t][loc_idx[t]] == data["pun_word"][t]
                   for t in pun_ids])
    lo, hi = _bootstrap(lambda ix: ok[ix].mean(), len(ok))
    an0 = PunAnalyzer(RANKER_CONFIGS["all"])
    rng = np.random.default_rng(0)
    rnd = []
    for t in pun_ids:
        w = [w_[0] for w_ in an0.content_words(data["texts"][t])]
        rnd.append(bool(w) and data["word_ids"][t][int(rng.choice(w))] == data["pun_word"][t])
    out["location"] = {"acc": float(ok.mean()), "CI95": [lo, hi], "n": len(ok), "random_word": float(np.mean(rnd))}
    print(f"  S2 location accuracy = {ok.mean():.3f} (95% CI {lo:.3f}-{hi:.3f}), n={len(ok)};  "
          f"random word {np.mean(rnd):.3f}", flush=True)

    # ---- S3: sense identification given the gold pun word (no learned part; gamma fixed beforehand)
    an = PunAnalyzer(PunConfig(scoring="hybrid", mask=True, gamma=0.03))
    preds = {"ours": {}, "MFS": {}, "Lesk": {}}
    todo = sorted(data["interp_texts"])
    for n, tid in enumerate(todo):
        tokens, wids, senses = data["interp_texts"][tid]
        if "2" not in senses:
            continue
        idx = senses.index("2")
        r = an.analyze(tokens, target_index=idx)
        preds["ours"][tid] = [s.synset for s in r.senses] if len(r.senses) == 2 else None
        _, syns = E.target_synsets(an, tokens, idx)
        preds["MFS"][tid] = [s.name() for s in syns[:2]] if len(syns) >= 2 else None
        l2 = E.lesk_top2(syns, tokens, idx)
        preds["Lesk"][tid] = [s.name() for s in l2] if len(l2) == 2 else None
        if n % 400 == 0:
            print(f"  sense id {n}/{len(todo)}", flush=True)
    judged = []
    for tid in preds["ours"]:
        _, wids, senses = data["interp_texts"][tid]
        wid = wids[senses.index("2")]
        if wid not in data["interp_gold"]:
            continue
        g1, g2 = E.resolve_gold(data["interp_gold"][wid])
        if g1 and g2:
            judged.append((tid, g1, g2))

    def item(pred, tid, g1, g2):
        pr = pred.get(tid)
        if pr is None:
            return 0, 0
        return 1, int((pr[0] in g1 and pr[1] in g2) or (pr[0] in g2 and pr[1] in g1))

    res3 = {}
    for name, pred in preds.items():
        arr = np.array([item(pred, *j) for j in judged])

        def f1(ix, arr=arr):
            a, c, n_ = arr[ix, 0].sum(), arr[ix, 1].sum(), len(ix)
            pp, rr = (c / a if a else 0.0), c / n_
            return 2 * pp * rr / (pp + rr) if pp + rr else 0.0

        lo, hi = _bootstrap(f1, len(judged), reps=500)
        res3[name] = {"F1": f1(np.arange(len(judged))), "CI95": [lo, hi], "n": len(judged)}
        print(f"  S3 sense id [{name:5s}] F1 = {res3[name]['F1']:.3f} (95% CI {lo:.3f}-{hi:.3f}), n={len(judged)}")
    a_o = np.array([item(preds["ours"], *j)[1] for j in judged])
    a_l = np.array([item(preds["Lesk"], *j)[1] for j in judged])
    lo, hi = _bootstrap(lambda ix: a_o[ix].mean() - a_l[ix].mean(), len(judged))
    res3["ours_minus_Lesk_recall"] = {"diff": float(a_o.mean() - a_l.mean()), "CI95": [lo, hi]}
    print(f"  S3 ours - Lesk (paired, recall) = {a_o.mean() - a_l.mean():+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")
    out["sense_id"] = res3
    (_ROOT / "results" / "nested_cv_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved nested_cv_results.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for flag in ("build", "cv", "train", "final", "nested"):
        ap.add_argument(f"--{flag}", action="store_true")
    ap.add_argument("--C", type=float, default=0.3)
    a = ap.parse_args()
    if a.build:
        build()
    if a.cv:
        cv(a.C)
    if a.train:
        train(a.C)
    if a.final:
        final()
    if a.nested:
        nested(a.C)
