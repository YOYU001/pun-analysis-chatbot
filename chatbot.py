"""chatbot.py - Task 3: restricted pun-analysis chatbot (terminal).

Dialogue follows the Milestone 5 plan:
  user gives a sentence -> bot classifies it
  follow-ups: two meanings / contextual evidence / why it works
  anything else -> "That question is outside my pun-analysis scope."

Every answer is filled from the analysis result and WordNet glosses; nothing is generated.
Usage:  python chatbot.py            (interactive)
        python chatbot.py --strict   (two-way answer at the balanced threshold, no "unsure" band)
        python chatbot.py --demo     (scripted Milestone 5 conversation)
"""
from __future__ import annotations

import re
import sys

from pun_core import PunAnalysis, TwoStagePunAnalyzer

OUT_OF_SCOPE = "That question is outside my pun-analysis scope."

_INTENTS = [  # order matters: first match wins
    ("classify", re.compile(
        r"^\s*(is|are)\s+(this|it|that)\s+(really\s+|actually\s+)?(a|an)\s+(\w+\s+)?pun\b"
        r"|\bsure\s+(it|this|that)\s+(is|was)\s+(a|an)\s+pun\b", re.I)),
    ("cues", re.compile(r"\b(evidence|cues?|clues?|context(ual)?|support(s|ed)?|hints?|signals?)\b", re.I)),
    ("meanings", re.compile(r"\b(meanings?|senses?|definitions?|interpretations?|mean|means)\b", re.I)),
    ("why", re.compile(r"\b(why|funny|humou?r\w*|joke work|work(s)?|explain|explanation|reason)\b", re.I)),
]
_QUESTION_START = re.compile(
    r"^(what|who|whom|whose|when|where|why|how|which|is|are|was|were|do|does|did|can|could|"
    r"will|would|should|may|please|tell|explain|show|give|translate|recommend|book|hello|hi|hey|"
    r"thanks|thank|help|calculate)\b", re.I)
_QUIT = {"quit", "exit", "bye", "q"}


def _list(words: list[str]) -> str:
    return ", ".join(words) if words else "none found"


class PunChatbot:
    def __init__(self, analyzer: TwoStagePunAnalyzer | None = None):
        self.analyzer = analyzer or TwoStagePunAnalyzer()
        self.current: PunAnalysis | None = None
        self.verdict: str | None = None          # "pun" | "unsure" | "not"
        self.two_way = False                     # True = no "unsure" band (balanced threshold only)

    def _decide(self, p: float) -> str:
        """Three-way answer from two thresholds that were fixed on training folds in advance:
        below the chatbot threshold (keeps >= 90% of puns above it) -> not a pun; above the
        balanced threshold -> pun; in between -> unsure."""
        learned = self.analyzer.learned
        if learned is None:
            return "pun" if self.current.is_pun else "not"
        lower, upper = learned.spec["chat_threshold"], learned.spec["det_threshold"]
        if p >= upper:
            return "pun"
        if self.two_way or p < lower:
            return "not"
        return "unsure"

    # ---- intent handling ----------------------------------------------------
    @staticmethod
    def _is_follow_up_shape(text: str) -> bool:
        """A follow-up / off-topic question is ONE short interrogative sentence. Anything with a
        sentence break followed by more text (a Q&A joke, a two-sentence pun) or that does not
        look like a question is treated as a new sentence to analyse."""
        t = text.strip()
        if re.search(r"[.!?]\s+\S", t) or len(t.split()) > 14:
            return False
        return t.endswith("?") or bool(_QUESTION_START.match(t))

    @classmethod
    def classify(cls, text: str) -> str:
        if not cls._is_follow_up_shape(text):
            return "sentence"
        for name, pattern in _INTENTS:
            if pattern.search(text):
                return name
        return "question"

    def reply(self, text: str) -> str:
        text = text.strip()
        if not text:
            return "Please type a sentence or joke, and I will check whether it is a pun."
        intent = self.classify(text)

        if intent == "sentence":
            return self._classify_sentence(text)
        if intent == "question":
            return OUT_OF_SCOPE
        # follow-up about the current sentence
        if self.current is None:
            return "Please give me a sentence or joke first, then ask me about it."
        if intent == "classify":
            return self._verdict()
        if self.verdict == "not":
            return "I did not classify the last sentence as a pun, so there are no two meanings to explain."
        answer = {"meanings": self._meanings, "cues": self._cues, "why": self._why}[intent]()
        if self.verdict == "unsure":
            answer = "(Low confidence - this is only my best guess.)\n" + answer
        return answer

    # ---- answers --------------------------------------------------------------
    def _classify_sentence(self, text: str) -> str:
        self.current = self.analyzer.analyze(text)
        self.verdict = self._decide(self.current.pun_score)
        return self._verdict()

    def _verdict(self) -> str:
        if self.verdict == "pun":
            return "I classify it as a structurally valid pun."
        if self.verdict == "unsure":
            return ("I'm not sure. This might be a pun, but the evidence for two clearly distinct meanings "
                    "is weak. Ask me for the meanings if you want to see my best guess.")
        return "I don't think this is a pun: I could not find a word with two clearly supported meanings."

    def _meanings(self) -> str:
        a = self.current
        lines = [f"Pun word: {a.pun_word}"]
        lines += [f"Sense {k}: {s.gloss}" for k, s in enumerate(a.senses, 1)]
        return "\n".join(lines)

    def _cues(self) -> str:
        a = self.current
        return f"First-sense cues: {_list(a.cues[0])}. Second-sense cues: {_list(a.cues[1])}."

    def _why(self) -> str:
        a = self.current
        s1, s2 = a.senses
        word = a.pun_word.capitalize()
        if s1.domain != s2.domain:
            return (f"{word} supports both interpretations, and the contrast between their domains "
                    f"({s1.domain} and {s2.domain}) creates the humor.")
        return (f"{word} supports both interpretations; although both senses belong to the same broad "
                f"domain ({s1.domain}), the sentence makes two different readings possible, which creates the humor.")


def run(lines=None, strict: bool = False) -> None:
    bot = PunChatbot()
    bot.two_way = strict          # --strict: no "unsure" band, balanced threshold only
    print("Pun Analysis Bot - type a sentence or joke (type 'quit' to leave).")
    source = iter(lines) if lines is not None else None
    while True:
        try:
            text = next(source) if source is not None else input("User: ")
        except (StopIteration, EOFError):
            break
        if source is not None:
            print(f"User: {text}")
        if text.strip().lower() in _QUIT:
            print("Bot: Goodbye!")
            break
        print("Bot:", bot.reply(text), flush=True)


if __name__ == "__main__":
    strict = "--strict" in sys.argv
    if "--demo" in sys.argv:
        run([
            "I used to be a banker, but I lost interest.",
            "What are the two meanings?",
            "What contextual evidence supports them?",
            "Why does it work?",
            "What is tomorrow's weather?",
            "The electrician fixed the outlet.",
            "quit",
        ], strict)
    else:
        run(strict=strict)
