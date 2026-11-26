"""export_validation_sets.py - write the hand-written validity sets of validity.py as CSV files.

Output: data/validation_sets/  (open the CSVs in Excel)
Each row also lists the candidate WordNet senses and four empty annotator columns, so the four group
members can independently mark the intended meaning (Milestone 4 human-annotation promise).

  python experiments/export_validation_sets.py
"""

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent  # pun_bot/ (pun_core.py and chatbot.py live here)
for _p in (_ROOT, _ROOT / "training", _ROOT / "experiments"):
    _sys.path.insert(0, str(_p))

import csv
from pathlib import Path

import validity as V
from pun_core import PunAnalyzer, PunConfig, wn

OUT = _ROOT / "data" / "validation_sets"
ANN = ["annotator_1", "annotator_2", "annotator_3", "annotator_4"]


def candidates(word: str, limit: int = 12) -> str:
    return " || ".join(f"{i}) {s.name()}: {s.definition()}" for i, s in enumerate(wn.synsets(word.lower())[:limit], 1))


def expected_text(word: str, kws: list[str]) -> str:
    syns = wn.synsets(word.lower())
    idx = V.matching(syns, kws)
    return " || ".join(f"{syns[i].name()}: {syns[i].definition()}" for i in idx[:3]) or "(none)"


def system_answer(an, sentence: str, word: str) -> str:
    t = V.top_senses(an, sentence, word)
    s = t["syns"][t["ours"]]
    return f"{s.name()}: {s.definition()}"


def write(name: str, header: list[str], rows: list[list[str]]) -> None:
    OUT.mkdir(exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  {name}: {len(rows)} rows")


def main() -> None:
    an = PunAnalyzer(PunConfig(scoring="hybrid", mask=True, gamma=0.03))
    base = ["id", "word", "sentence", "expected_meaning_(by_author_keywords)", "system_top_sense", "candidate_senses"]

    rows = []
    for k, (word, sa, ka, sb, kb) in enumerate(V.CONTRASTIVE, 1):
        for tag, s, kws in (("A", sa, ka), ("B", sb, kb)):
            rows.append([f"C{k}{tag}", word, s, expected_text(word, kws), system_answer(an, s, word),
                         candidates(word)] + [""] * 4)
    write("1_contrastive_sentences.csv", base + ANN, rows)

    rows = []
    for k, (word, sa, sb, kws) in enumerate(V.PARAPHRASE, 1):
        for tag, s in (("A", sa), ("B", sb)):
            rows.append([f"P{k}{tag}", word, s, expected_text(word, kws), system_answer(an, s, word),
                         candidates(word)] + [""] * 4)
    write("2_same_meaning_different_structure.csv", base + ANN, rows)

    rows = []
    for k, (word, sw, so, kws) in enumerate(V.CUE_REMOVAL, 1):
        for tag, s in (("with_cue", sw), ("cue_removed", so)):
            t = V.top_senses(an, s, word)
            dom = V.matching(t["syns"], kws)
            ev = max(t["ev"][i] for i in dom)
            rows.append([f"R{k}_{tag}", word, s, expected_text(word, kws), system_answer(an, s, word),
                         f"{ev:.3f}", candidates(word)] + [""] * 4)
    write("3_remove_domain_cue.csv",
          ["id", "word", "sentence", "domain_sense_(by_author_keywords)", "system_top_sense",
           "system_evidence_for_domain_sense", "candidate_senses"] + ANN, rows)

    rows = [[f"N{i}", "not a pun", s, ""] for i, s in enumerate(V.NEGATIVE, 1)]
    rows += [[f"X{i}", "pun", s, ""] for i, s in enumerate(V.POSITIVE, 1)]
    write("4_trap_and_pun_sentences.csv", ["id", "label_by_author", "sentence", "human_label_(pun/not pun)"], rows)

    (OUT / "README.txt").write_text(
        "Hand-written validity sets for Milestone 4 (written by the AI assistant, NOT yet independently annotated).\n"
        "1_contrastive_sentences.csv  : same word, different meaning -> the system should pick different senses\n"
        "2_same_meaning_different_structure.csv : same meaning, different syntax -> same sense\n"
        "3_remove_domain_cue.csv      : remove the cue word -> evidence for the domain sense should drop\n"
        "4_trap_and_pun_sentences.csv : ordinary sentences (should NOT be called puns) and known puns\n"
        "Fill annotator_1..4 with the number of the candidate sense you think is intended, independently.\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
