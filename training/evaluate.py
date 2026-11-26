"""evaluate.py - Task 2: evaluation on SemEval-2017 Task 7 (homographic puns).

Subtask 1 (detection)      : precision / recall / F1 / accuracy  (+ confusion matrix)
Subtask 2 (location)      : coverage / precision / recall / F1   (official definitions)
Subtask 3 (interpretation): coverage / precision / recall / F1   (official matching rule)

The test set is split into DEV (tune thresholds) and TEST (reported numbers), by text id.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent  # pun_bot/ (pun_core.py and chatbot.py live here)
for _p in (_ROOT, _ROOT / "training", _ROOT / "experiments"):
    _sys.path.insert(0, str(_p))


import argparse
import random
import re
from pathlib import Path

import numpy as np
from defusedxml import ElementTree as ET  # data is untrusted XML
from nltk.corpus import stopwords
from nltk.corpus import wordnet31 as wn   # gold sense keys are WordNet 3.1

from pun_core import PunAnalyzer, PunConfig

DATA = _ROOT / "data" / "semeval_raw" / "semeval2017_task7" / "data" / "test"
SEED = 42
DEV_FRACTION = 0.4


# ---------------------------------------------------------------- data loading
def _read_xml(path: Path):
    """-> {text_id: (tokens, {token_index: senses_attr})}"""
    out = {}
    for text in ET.parse(path).getroot():
        words = list(text)
        out[text.get("id")] = ([w.text or "" for w in words], [w.get("id") for w in words], [w.get("senses") for w in words])
    return out


def _read_gold(path: Path) -> dict[str, list[str]]:
    gold = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = re.split(r"[\t ]+", line.strip())
        if len(parts) >= 2:
            gold[parts[0]] = parts[1:]
    return gold


def load_data(kind: str = "homographic"):
    """Returns dict with detection / location / interpretation items and dev/test id lists."""
    s1 = _read_xml(DATA / f"subtask1-{kind}-test.xml")
    g1 = {k: v[0] == "1" for k, v in _read_gold(DATA / f"subtask1-{kind}-test.gold").items()}
    g2 = {k: v[0] for k, v in _read_gold(DATA / f"subtask2-{kind}-test.gold").items()}
    s3 = _read_xml(DATA / f"subtask3-{kind}-test.xml")
    g3 = _read_gold(DATA / f"subtask3-{kind}-test.gold")

    # Group by pun word (lemma) so the same pun word never appears in both dev and test.
    punword_of = {}
    for tid, wid in g2.items():
        toks, wids, _ = s1[tid]
        w = toks[wids.index(wid)].lower()
        punword_of[tid] = wn.morphy(w) or w
    groups: dict[str, list[str]] = {}
    for tid in sorted(s1):
        groups.setdefault(punword_of.get(tid, "~" + tid), []).append(tid)
    keys = sorted(groups)
    random.Random(SEED).shuffle(keys)
    dev_ids, test_ids, n_dev = [], [], int(len(s1) * DEV_FRACTION)
    for k in keys:
        (dev_ids if len(dev_ids) < n_dev else test_ids).extend(groups[k])
    return {
        "texts": {k: v[0] for k, v in s1.items()},
        "word_ids": {k: v[1] for k, v in s1.items()},
        "is_pun": g1,
        "pun_word": g2,                       # text id -> word id
        "interp_texts": s3,                   # text id -> (tokens, word ids, senses attr)
        "interp_gold": g3,                    # word id -> [meaning1 keys, meaning2 keys]
        "dev": set(dev_ids),
        "test": set(test_ids),
    }


# ---------------------------------------------------------------- metrics
def prf(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def detection_metrics(gold: dict[str, bool], pred: dict[str, bool], ids) -> dict:
    tp = sum(gold[i] and pred[i] for i in ids)
    fp = sum((not gold[i]) and pred[i] for i in ids)
    fn = sum(gold[i] and not pred[i] for i in ids)
    tn = sum((not gold[i]) and not pred[i] for i in ids)
    p, r, f = prf(tp, fp, fn)
    return {"P": p, "R": r, "F1": f, "Acc": (tp + tn) / max(1, tp + tn + fp + fn), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def wsd_metrics(correct: int, answered: int, total: int) -> dict:
    cov = answered / total if total else 0.0
    p = correct / answered if answered else 0.0
    r = correct / total if total else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"Cov": cov, "P": p, "R": r, "F1": f, "n": total}


def best_threshold(scores: dict[str, float], gold: dict[str, bool], ids) -> float:
    finite = sorted({scores[i] for i in ids if np.isfinite(scores[i])})
    if not finite:
        return 0.0
    cands = np.quantile(finite, np.linspace(0.02, 0.98, 97))
    best, best_f = cands[0], -1.0
    for t in cands:
        f = detection_metrics(gold, {i: scores[i] >= t for i in ids}, ids)["F1"]
        if f > best_f:
            best, best_f = float(t), f
    return best


# ---------------------------------------------------------------- sense-key handling
_key_cache: dict[str, str | None] = {}


def key_to_synset(key: str) -> str | None:
    """SemEval gold keys are WordNet 3.1; map to the 3.0 synset that NLTK ships (None if unresolved)."""
    if key not in _key_cache:
        try:
            _key_cache[key] = wn.lemma_from_key(key).synset().name()
        except Exception:
            _key_cache[key] = None
    return _key_cache[key]


def resolve_gold(meanings: list[str]):
    sets = []
    for m in meanings[:2]:
        sets.append({s for s in (key_to_synset(k) for k in m.split(";")) if s})
    return sets


# ---------------------------------------------------------------- baselines
_STOP = set(stopwords.words("english"))


def target_synsets(analyzer: PunAnalyzer, tokens: list[str], idx: int):
    low = tokens[idx].lower()
    return low, wn.synsets(low)


def lesk_top2(synsets, tokens: list[str], idx: int):
    ctx = {t.lower() for j, t in enumerate(tokens) if j != idx and t.isalpha() and t.lower() not in _STOP}

    def overlap(s):
        words = re.findall(r"[a-z]+", (s.definition() + " " + " ".join(s.examples())).lower())
        return len({w for w in words if w not in _STOP} & ctx)

    return sorted(synsets, key=lambda s: -overlap(s))[:2]  # stable sort keeps WordNet frequency order on ties


# ---------------------------------------------------------------- experiments
def run_config(data, cfg: PunConfig, label: str, restrict: set[str], limit: int | None = None) -> dict:
    an = PunAnalyzer(cfg)
    ids = sorted(i for i in data["texts"] if i in restrict)
    if limit:
        ids = ids[:limit]
    keep = set(ids)

    # --- subtasks 1 & 2: analyse every sentence without a known pun word
    score, loc = {}, {}
    for n, tid in enumerate(ids):
        r = an.analyze(data["texts"][tid])
        score[tid] = r.pun_score
        loc[tid] = r.pun_index
        if n % 500 == 0:
            print(f"  [{label}] detection/location {n}/{len(ids)}", flush=True)

    # --- subtask 3: pun word known -> pick the two senses
    interp, baselines = {}, {"MFS": {}, "Lesk": {}}
    interp_ids = [t for t in data["interp_texts"] if t in keep]
    for n, tid in enumerate(interp_ids):
        tokens, wids, senses = data["interp_texts"][tid]
        if "2" not in senses:
            continue
        idx = senses.index("2")
        r = an.analyze(tokens, target_index=idx)
        interp[tid] = [s.synset for s in r.senses] if len(r.senses) == 2 else None
        lemma, syns = target_synsets(an, tokens, idx)
        baselines["MFS"][tid] = [s.name() for s in syns[:2]] if len(syns) >= 2 else None
        l2 = lesk_top2(syns, tokens, idx)
        baselines["Lesk"][tid] = [s.name() for s in l2] if len(l2) == 2 else None
        if n % 500 == 0:
            print(f"  [{label}] interpretation {n}/{len(interp_ids)}", flush=True)
    return {"score": score, "loc": loc, "interp": interp, "baselines": baselines, "an": an}


def score_location(data, loc: dict, ids) -> dict:
    pun_ids = [i for i in ids if data["is_pun"].get(i) and i in data["pun_word"]]
    ans = [i for i in pun_ids if loc.get(i) is not None]
    ok = sum(data["word_ids"][i][loc[i]] == data["pun_word"][i] for i in ans)
    return wsd_metrics(ok, len(ans), len(pun_ids))


def score_interp(data, pred: dict, ids) -> dict:
    total = answered = correct = 0
    for tid in ids:
        if tid not in data["interp_texts"]:
            continue
        _, wids, senses = data["interp_texts"][tid]
        if "2" not in senses:
            continue
        wid = wids[senses.index("2")]
        if wid not in data["interp_gold"]:
            continue
        g1, g2 = resolve_gold(data["interp_gold"][wid])
        if not g1 or not g2:
            continue  # gold keys unresolved in WordNet -> cannot be judged
        total += 1
        p = pred.get(tid)
        if p is None:
            continue
        answered += 1
        if (p[0] in g1 and p[1] in g2) or (p[0] in g2 and p[1] in g1):
            correct += 1
    return wsd_metrics(correct, answered, total)


def fmt(m: dict, keys=("P", "R", "F1")) -> str:
    return "  ".join(f"{k}={m[k]:.3f}" for k in keys)


def report(data, res: dict, label: str, split: str) -> dict:
    """Detection threshold is always tuned on DEV. split='dev' -> report dev (tau tuned in-sample);
    split='test' -> report test with the dev-tuned tau."""
    dev = sorted(data["dev"] & set(res["score"]))
    tau = best_threshold(res["score"], data["is_pun"], dev)
    ids = sorted(data[split] & set(res["score"]))
    pred = {i: res["score"][i] >= tau for i in res["score"]}
    d = detection_metrics(data["is_pun"], pred, ids)
    loc = score_location(data, res["loc"], ids)
    i_ids = [t for t in ids if t in res["interp"]]
    sid = score_interp(data, res["interp"], i_ids)
    print(f"\n=== {label}   [{split.upper()}]")
    print(f"  S1 detection  tau={tau:.3f}  {fmt(d, ('P', 'R', 'F1', 'Acc'))}   [tp={d['tp']} fp={d['fp']} fn={d['fn']} tn={d['tn']}]")
    print(f"  S2 location   {fmt(loc, ('Cov', 'P', 'R', 'F1'))}")
    print(f"  S3 sense id   {fmt(sid, ('Cov', 'P', 'R', 'F1'))}   (n={sid['n']})", flush=True)
    return {"det": d, "loc": loc, "sid": sid}


def baseline_report(data, res: dict, split: str) -> None:
    ids = sorted(data[split] & set(res["score"]))
    rng = random.Random(SEED)
    rand = {i: rng.random() < 0.5 for i in ids}
    allp = {i: True for i in ids}
    print(f"\n=== Baselines [{split.upper()}]")
    print("  S1 random 50/50       ", fmt(detection_metrics(data["is_pun"], rand, ids), ("P", "R", "F1", "Acc")))
    print("  S1 always 'pun'       ", fmt(detection_metrics(data["is_pun"], allp, ids), ("P", "R", "F1", "Acc")))
    an = res["an"]
    rng = random.Random(SEED)
    rl, ll = {}, {}
    for i in ids:
        words = [w[0] for w in an.content_words(data["texts"][i])]
        rl[i] = rng.choice(words) if words else None
        ll[i] = words[-1] if words else None
    print("  S2 random content word", fmt(score_location(data, rl, ids), ("Cov", "P", "R", "F1")))
    print("  S2 last content word *", fmt(score_location(data, ll, ids), ("Cov", "P", "R", "F1")), " (* dataset position bias; reference only, not used by our method)")
    i_ids = [t for t in ids if t in res["interp"]]
    for name, pred in res["baselines"].items():
        print(f"  S3 {name:5s} (gold pun word)", fmt(score_interp(data, pred, i_ids), ("Cov", "P", "R", "F1")))


CONFIGS = {
    "D3  hybrid+mask (ref)":            PunConfig(scoring="hybrid", mask=True),
    "D3g hybrid+mask+freq.03 (ref)":    PunConfig(scoring="hybrid", mask=True, gamma=0.03),
    "E1  K=4":                          PunConfig(scoring="hybrid", mask=True, max_per_pos=4),
    "E2  K=6":                          PunConfig(scoring="hybrid", mask=True, max_per_pos=6),
    "E3  K=6 lam.05":                   PunConfig(scoring="hybrid", mask=True, max_per_pos=6, lam=0.05),
    "E4  K=0 lam.05":                   PunConfig(scoring="hybrid", mask=True, lam=0.05),
    "E5  K=0 lam.10":                   PunConfig(scoring="hybrid", mask=True, lam=0.10),
    "E6  K=6 freq.03":                  PunConfig(scoring="hybrid", mask=True, max_per_pos=6, gamma=0.03),
    "E7  K=4 freq.03":                  PunConfig(scoring="hybrid", mask=True, max_per_pos=4, gamma=0.03),
    "E8  K=6 lam.05 freq.03":           PunConfig(scoring="hybrid", mask=True, max_per_pos=6, lam=0.05, gamma=0.03),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev",
                    help="dev = model selection (default). test = final report, run ONCE for the chosen config")
    ap.add_argument("--limit", type=int, default=None, help="only first N texts (quick test)")
    ap.add_argument("--only", nargs="*", default=None, help="config name prefixes to run, e.g. D1 D3")
    args = ap.parse_args()

    data = load_data()
    print(f"texts={len(data['texts'])}  dev={len(data['dev'])}  test={len(data['test'])}  "
          f"puns={sum(data['is_pun'].values())}")
    restrict = data["dev"] | (data["test"] if args.split == "test" else set())
    first = None
    for label, cfg in CONFIGS.items():
        if args.only and label.split()[0] not in args.only:
            continue
        res = run_config(data, cfg, label.split()[0], restrict, args.limit)
        report(data, res, label, args.split)
        first = first or res
    if first:
        baseline_report(data, first, args.split)


if __name__ == "__main__":
    main()
