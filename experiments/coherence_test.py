"""coherence_test.py - do the two readings of a pun both make a sensible sentence?

Teacher's question 3: "Does the combination of meanings result in a coherent joke, or does it lead to nonsense?"

Method (a small, explicit proxy - NOT a humour model):
  1. For each item we write the target word's two readings as short phrases (author-written).
  2. Substitute each phrase back into the sentence  ->  S1, S2.
  3. A small language model (distilgpt2) gives each sentence its mean token log-probability (fluency).
  4. Reading k is "coherent" if S_k is not much less fluent than the original sentence S.
     A pun should have BOTH readings coherent; an ordinary sentence only the correct one;
     a nonsense sentence neither.

Groups: 8 puns, 8 ordinary sentences with an ambiguous word (reading 1 = intended, reading 2 = other sense),
8 nonsense sentences. With n = 8 per group this is a demonstration, not a statistical test.

  python experiments/coherence_test.py
"""

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent  # pun_bot/ (pun_core.py and chatbot.py live here)
for _p in (_ROOT, _ROOT / "training", _ROOT / "experiments"):
    _sys.path.insert(0, str(_p))

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "distilgpt2"

# (sentence, target word as written, reading 1 phrase, reading 2 phrase)
PUNS = [
    ("I used to be a banker, but I lost interest.", "interest", "the money paid on a loan", "my curiosity"),
    ("The electrician was shocked when he received the bill.", "shocked", "given an electric jolt", "greatly surprised"),
    ("The past, present and future walked into a bar. It was tense.", "tense", "stressful", "a grammatical verb form"),
    ("The scarecrow won an award because he was outstanding in his field.", "outstanding", "standing outside", "excellent"),
    ("I'm reading a book about anti-gravity. It's impossible to put down.", "put down", "set on the ground", "stop reading"),
    ("She had a photographic memory but never developed it.", "developed", "printed from film", "improved"),
    ("I used to be addicted to soap, but I'm clean now.", "clean", "free of dirt", "free of addiction"),
    ("Parallel lines have so much in common. It's a shame they'll never meet.", "meet", "touch each other", "be introduced"),
]
ORDINARY = [
    ("I deposited the check at the bank.", "bank", "financial institution", "sloping land beside a river"),
    ("We sat on the river bank.", "bank", "sloping land beside a river", "financial institution"),
    ("The bat flew out of the cave.", "bat", "nocturnal flying mammal", "wooden club"),
    ("The player swung the bat at the ball.", "bat", "wooden club", "nocturnal flying mammal"),
    ("The dog's bark woke the neighbors.", "bark", "sound a dog makes", "outer covering of a tree"),
    ("The tree bark was rough after the storm.", "bark", "outer covering of a tree", "sound a dog makes"),
    ("The electrician fixed the outlet.", "outlet", "electrical socket", "opening for escape"),
    ("The fisherman caught a large bass.", "bass", "spiny-finned fish", "low singing voice"),
]
NONSENSE = [
    ("The bank ate a green idea.", "bank", "financial institution", "sloping land beside a river"),
    ("Furious tuesdays sleep inside the bat.", "bat", "nocturnal flying mammal", "wooden club"),
    ("My bark quietly integrated the purple theorem.", "bark", "sound a dog makes", "outer covering of a tree"),
    ("The interest paddled a hungry silence.", "interest", "the money paid on a loan", "my curiosity"),
    ("A bass negotiated with yesterday's umbrella.", "bass", "spiny-finned fish", "low singing voice"),
    ("The match whispered the cathedral into soup.", "match", "wooden stick that lights", "a game between teams"),
    ("Seven bills dreamed of calm mathematics.", "bill", "statement of money owed", "bird's beak"),
    ("The pitcher unfolded a sleepy algorithm.", "pitcher", "container for liquid", "baseball player"),
]


def substitute(sentence: str, word: str, phrase: str) -> str:
    i = sentence.lower().find(word.lower())
    assert i >= 0, (sentence, word)
    return sentence[:i] + phrase + sentence[i + len(word):]


@torch.no_grad()
def mean_logprob(model, tok, text: str) -> float:
    ids = tok(tok.bos_token + text, return_tensors="pt")
    out = model(**ids, labels=ids["input_ids"])
    return -float(out.loss)               # mean token log-probability (higher = more fluent)


def auc(pos, neg) -> float:
    pos, neg = np.array(pos), np.array(neg)
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL).eval()
    result = {}
    for name, items in (("pun", PUNS), ("ordinary", ORDINARY), ("nonsense", NONSENSE)):
        rows = []
        for s, w, r1, r2 in items:
            base = mean_logprob(model, tok, s)
            l1 = mean_logprob(model, tok, substitute(s, w, r1))
            l2 = mean_logprob(model, tok, substitute(s, w, r2))
            rows.append({"sentence": s, "word": w, "orig": base, "reading1": l1, "reading2": l2,
                         "drop1": base - l1, "drop2": base - l2,
                         "worst_drop": max(base - l1, base - l2), "worst_abs": min(l1, l2)})
        result[name] = rows

    print("mean token log-probability under distilgpt2 (higher = more fluent)")
    for name, rows in result.items():
        print(f"\n[{name}]")
        for r in rows:
            print(f"  orig {r['orig']:.2f} | reading 1 {r['reading1']:.2f} | reading 2 {r['reading2']:.2f} "
                  f"| worst drop {r['worst_drop']:+.2f} | {r['sentence']}")
        print(f"  mean: worst drop {np.mean([r['worst_drop'] for r in rows]):+.2f}, "
              f"worst reading fluency {np.mean([r['worst_abs'] for r in rows]):.2f}")

    # a pun-like sentence = both readings are about as fluent as the original (small worst drop)
    pun_s = [-r["worst_drop"] for r in result["pun"]]
    ord_s = [-r["worst_drop"] for r in result["ordinary"]]
    non_s = [-r["worst_drop"] for r in result["nonsense"]]
    print("\nCan 'both readings stay fluent' separate the groups? (ROC-AUC with n = 8 vs 8; 0.5 = chance)")
    print(f"  puns vs ordinary sentences : {auc(pun_s, ord_s):.2f}")
    print(f"  puns vs nonsense sentences : {auc(pun_s, non_s):.2f}")
    # absolute fluency of the original sentence separates nonsense from real sentences
    print(f"  fluency of the ORIGINAL sentence, real (puns+ordinary) vs nonsense: "
          f"{auc([r['orig'] for r in result['pun'] + result['ordinary']], [r['orig'] for r in result['nonsense']]):.2f}")
    (_ROOT / "results" / "coherence_results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
