"""intent_test.py - how well does the chatbot understand what the user wants?

51 messages, each with the intent a person would expect:
  meanings / cues / why   : follow-up questions about the current sentence
  classify                : "is this a pun?" (asks for the verdict again)
  sentence                : a new sentence or joke to analyse
  question                : off-topic -> must be declined

NOTE: the messages were written by the same author as the classifier, so treat the accuracy as an
optimistic estimate; teammates should add messages of their own to `MESSAGES`.

  python experiments/intent_test.py
"""

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent  # pun_bot/ (pun_core.py and chatbot.py live here)
for _p in (_ROOT, _ROOT / "training", _ROOT / "experiments"):
    _sys.path.insert(0, str(_p))

from collections import Counter

from chatbot import PunChatbot

MESSAGES = [
    # meanings
    ("What are the two meanings?", "meanings"), ("What does the pun word mean?", "meanings"),
    ("Can you tell me the two senses?", "meanings"), ("What are the definitions?", "meanings"),
    ("Which meanings does it have?", "meanings"), ("Give me both interpretations", "meanings"),
    ("What do the two readings mean?", "meanings"), ("Explain the two senses of the word.", "meanings"),
    # cues
    ("What contextual evidence supports them?", "cues"), ("Which clues point to each meaning?", "cues"),
    ("What are the cues?", "cues"), ("Which words hint at each reading?", "cues"),
    ("What in the sentence supports the second meaning?", "cues"), ("Show me the context clues.", "cues"),
    ("What evidence is there?", "cues"), ("Which words signal the other meaning?", "cues"),
    # why
    ("Why does it work?", "why"), ("Why is it funny?", "why"), ("Explain the joke.", "why"),
    ("What makes it humorous?", "why"), ("Why is this a good pun?", "why"),
    ("Can you explain why it works?", "why"), ("How does the humor work?", "why"),
    ("What is the reason it is funny?", "why"),
    # classify (re-ask the verdict)
    ("Is this a pun?", "classify"), ("Are you sure it is a pun?", "classify"), ("Is it really a pun?", "classify"),
    # new sentences, including tricky ones that contain follow-up keywords
    ("I used to be a banker, but I lost interest.", "sentence"),
    ("The electrician was shocked when he received the bill.", "sentence"),
    ("I used to work in a shoe recycling shop. It was sole destroying.", "sentence"),
    ("I'm reading a book about anti-gravity. It's impossible to put down.", "sentence"),
    ("The past, present and future walked into a bar. It was tense.", "sentence"),
    ("Time flies like an arrow; fruit flies like a banana.", "sentence"),
    ("I wondered why the baseball was getting bigger. Then it hit me.", "sentence"),
    ("My brother works at a hospital.", "sentence"),
    ("Why don't scientists trust atoms? Because they make up everything.", "sentence"),
    ("What do you call a fish with no eyes? Fsh.", "sentence"),
    ("The clue was hidden in the meaning of the poem.", "sentence"),
    ("She explained why the bank was closed.", "sentence"),
    # off-topic
    ("What is tomorrow's weather?", "question"), ("Who is the president of the United States?", "question"),
    ("How do I get to the airport?", "question"), ("Please book a flight to Chicago.", "question"),
    ("Tell me a story about dragons.", "question"), ("What time is it?", "question"),
    ("Can you help me with my homework?", "question"), ("What is the capital of France?", "question"),
    ("Translate this to Spanish.", "question"), ("How are you today?", "question"),
    ("Recommend a good movie.", "question"), ("Hello!", "question"),
]


def main() -> None:
    ok = 0
    wrong = []
    per = Counter(), Counter()
    for text, gold in MESSAGES:
        pred = PunChatbot.classify(text)
        per[1][gold] += 1
        if pred == gold:
            ok += 1
            per[0][gold] += 1
        else:
            wrong.append((text, gold, pred))
    print(f"intent accuracy = {ok}/{len(MESSAGES)} = {ok / len(MESSAGES):.3f}")
    for g in ("meanings", "cues", "why", "classify", "sentence", "question"):
        print(f"  {g:9s} {per[0][g]}/{per[1][g]}")
    print("wrong:")
    for text, gold, pred in wrong:
        print(f"  expected {gold:9s} got {pred:9s} | {text}")


if __name__ == "__main__":
    main()
