"""pun_core.py - Task 1: pun foundations (v2).

Pipeline (Milestone 3 / 5):
  1. Take every content word of the sentence and look up ALL its WordNet 3.1 senses
     (any part of speech - the two meanings of a pun can differ in POS).
  2. Score how well each sense fits the sentence with Sentence-BERT:
       sentence evidence : cos(sentence with the word masked, sense text)
       context  evidence : best single other word vs sense text (cue word)
  3. Search ALL sense pairs of a word: two *distinct* senses that are both supported.
  4. The best word is the pun word, its two senses the two meanings.
  5. Cues: sentence words that prefer one sense over the other.
  6. Domain: WordNet lexicographer file (lexname) of each sense.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from nltk.corpus import stopwords
from nltk.corpus import wordnet31 as wn   # SemEval-2017 gold sense keys are WordNet 3.1

MODEL_NAME = "all-MiniLM-L6-v2"

# caches shared by all analyzers (embeddings only depend on text, not on the config)
_SHARED = {"model": None, "sense": {}, "word": {}}

# Human-readable names for WordNet lexicographer files (used in explanations).
DOMAIN_NAMES = {
    "noun.act": "actions", "noun.animal": "animals", "noun.artifact": "man-made objects",
    "noun.attribute": "attributes", "noun.body": "the body", "noun.cognition": "thought and knowledge",
    "noun.communication": "communication", "noun.event": "events", "noun.feeling": "personal feelings",
    "noun.food": "food", "noun.group": "groups", "noun.location": "places",
    "noun.motive": "motives", "noun.object": "natural objects", "noun.person": "people",
    "noun.phenomenon": "natural phenomena", "noun.plant": "plants", "noun.possession": "finance and possession",
    "noun.process": "processes", "noun.quantity": "quantities", "noun.relation": "relations",
    "noun.shape": "shapes", "noun.state": "states and conditions", "noun.substance": "substances",
    "noun.time": "time", "noun.Tops": "general concepts",
    "verb.body": "bodily actions", "verb.change": "change", "verb.cognition": "thinking",
    "verb.communication": "communication", "verb.competition": "competition", "verb.consumption": "consumption",
    "verb.contact": "physical contact", "verb.creation": "creation", "verb.emotion": "emotions",
    "verb.motion": "movement", "verb.perception": "perception", "verb.possession": "possession and exchange",
    "verb.social": "social interaction", "verb.stative": "states", "verb.weather": "weather",
    "adj.all": "descriptive qualities", "adj.pert": "relational qualities", "adj.ppl": "participial qualities",
    "adv.all": "manner and degree",
}


@dataclass
class PunConfig:
    mode: str = "enhanced"       # sense text: "gloss" = definition only; "enhanced" = synonyms + gloss + examples
    scoring: str = "hybrid"      # "sentence" | "context" | "hybrid" (mean of both)
    mask: bool = True            # replace the candidate word by [MASK] before encoding the sentence
    require_diff_domain: bool = False  # the two senses must come from different WordNet lexnames
    max_sense_sim: float = 0.60  # two senses with sense-text cosine above this count as the same meaning
    beta: float = 0.30           # bonus for how different the two senses are
    gamma: float = 0.0           # weight of the WordNet sense-frequency prior: ev += gamma * log(1 + count)
    tau_pun: float = 0.20        # minimum pun score to call a sentence a pun (tuned on dev)
    n_cues: int = 2              # context cues reported per sense
    max_per_pos: int = 0         # keep only the K most frequent senses per POS (0 = all)
    lam: float = 0.0             # pun-score penalty: lam * log(number of senses) (multiple-comparison bias)


@dataclass
class SenseInfo:
    synset: str                  # e.g. "interest.n.01"
    lemma: str                   # the word as it appears (lower case)
    gloss: str
    lexname: str                 # e.g. "noun.feeling"
    domain: str                  # human readable domain
    score: float                 # evidence that this sense fits the sentence


@dataclass
class Candidate:
    index: int                   # token index in the sentence
    word: str
    senses: list[SenseInfo]      # the chosen pair, best-supported first
    pun_score: float
    gap: float                   # |e1 - e2|
    n_senses: int = 0
    sense_sim: float = 0.0       # similarity of the two sense texts


@dataclass
class PunAnalysis:
    sentence: str
    tokens: list[str]
    is_pun: bool
    pun_score: float
    pun_word: str | None = None
    pun_index: int | None = None
    senses: list[SenseInfo] = field(default_factory=list)       # the two meanings
    cues: list[list[str]] = field(default_factory=list)         # cues[i] supports senses[i]
    candidates: list[Candidate] = field(default_factory=list)   # all words, best first


class PunAnalyzer:
    def __init__(self, config: PunConfig | None = None, model=None):
        self.config = config or PunConfig()
        self._model = model
        self._stop = set(stopwords.words("english"))
        self._sense_cache = _SHARED["sense"]
        self._word_cache = _SHARED["word"]

    # ---- embedding helpers -------------------------------------------------
    @property
    def model(self):
        if self._model is None:
            if _SHARED["model"] is None:
                from sentence_transformers import SentenceTransformer
                _SHARED["model"] = SentenceTransformer(MODEL_NAME)
            self._model = _SHARED["model"]
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=64)

    def sense_text(self, syn) -> str:
        gloss = syn.definition()
        if self.config.mode == "gloss":
            return gloss
        names = ", ".join(l.name().replace("_", " ") for l in syn.lemmas()[:4])
        examples = " ".join(syn.examples()[:2])
        return f"{names}: {gloss}. {examples}".strip()

    def _sense_vectors(self, syns) -> np.ndarray:
        keys = [(self.config.mode, s.name()) for s in syns]
        missing = [(k, s) for k, s in zip(keys, syns) if k not in self._sense_cache]
        if missing:
            vecs = self._encode([self.sense_text(s) for _, s in missing])
            for (k, _), v in zip(missing, vecs):
                self._sense_cache[k] = v
        return np.stack([self._sense_cache[k] for k in keys])

    def _word_vectors(self, words: list[str]) -> np.ndarray:
        missing = [w for w in dict.fromkeys(words) if w not in self._word_cache]
        if missing:
            for w, v in zip(missing, self._encode(missing)):
                self._word_cache[w] = v
        return np.stack([self._word_cache[w] for w in words])

    # ---- linguistic preprocessing ------------------------------------------
    @staticmethod
    def tokenize(sentence: str) -> list[str]:
        return re.findall(r"[A-Za-z]+(?:['’-][A-Za-z]+)*|\d+|[^\sA-Za-z\d]", sentence)

    def content_words(self, tokens: list[str]):
        """Yield (index, token, lower-case form) for tokens worth analysing."""
        for i, tok in enumerate(tokens):
            low = tok.lower()
            if tok.isalpha() and len(tok) >= 3 and low not in self._stop:
                yield i, tok, low

    def _limit(self, syns):
        k = self.config.max_per_pos
        if not k:
            return syns
        seen: dict[str, int] = {}
        out = []
        for sy in syns:                       # WordNet returns senses in frequency order within a POS
            seen[sy.pos()] = seen.get(sy.pos(), 0) + 1
            if seen[sy.pos()] <= k:
                out.append(sy)
        return out

    @staticmethod
    def _count(syn, low: str) -> int:
        """SemCor frequency of this sense for the word (WordNet lemma count)."""
        forms = {low} | {wn.morphy(low, p) for p in (wn.NOUN, wn.VERB, wn.ADJ, wn.ADV)} - {None}
        return sum(l.count() for l in syn.lemmas() if l.name().lower() in forms)

    # ---- main analysis -------------------------------------------------------
    def _best_pair(self, syns, vecs, ev, cue_of, relaxed: bool):
        """Search every sense pair; return (a, b, pair_score, sense_sim) or None."""
        cfg = self.config
        n = len(syns)
        sim = vecs @ vecs.T
        score = np.minimum.outer(ev, ev) + cfg.beta * (1.0 - sim)
        valid = (sim < cfg.max_sense_sim) & ~np.eye(n, dtype=bool)
        if cfg.require_diff_domain:
            lex = np.array([s.lexname() for s in syns])
            valid &= lex[:, None] != lex[None, :]
        if cue_of is not None:
            cue = np.array(cue_of)
            valid &= cue[:, None] != cue[None, :]
        if valid.any():
            masked = np.where(valid, score, -np.inf)
            a, b = np.unravel_index(int(np.argmax(masked)), masked.shape)
        elif relaxed and n >= 2:      # pun word known: always return the two best-supported senses
            a, b = np.argsort(-ev)[:2]
        else:
            return None
        a, b = (a, b) if ev[a] >= ev[b] else (b, a)
        return int(a), int(b), float(score[a, b]), float(sim[a, b])

    def analyze(self, sentence: str | list[str], target_index: int | None = None) -> PunAnalysis:
        """Analyse a sentence. If target_index is given, only that token is considered
        (sense identification when the pun word is already known)."""
        cfg = self.config
        tokens = sentence if isinstance(sentence, list) else self.tokenize(sentence)
        text = " ".join(tokens) if isinstance(sentence, list) else sentence
        words = list(self.content_words(tokens))
        if target_index is not None and all(w[0] != target_index for w in words):
            words.append((target_index, tokens[target_index], tokens[target_index].lower()))

        # which words have >= 2 senses (any POS) and are therefore pun candidates
        wsyns = {i: self._limit(wn.synsets(low)) for i, _, low in words}
        todo = [i for i, _, _ in words
                if len(wsyns[i]) >= 2 and (target_index is None or i == target_index)]
        if not todo:
            return PunAnalysis(text, tokens, False, float("-inf"), candidates=[])

        # sentence vectors (one masked copy per candidate word, or one shared sentence)
        if cfg.scoring != "context":
            if cfg.mask:
                variants = [" ".join("[MASK]" if j == i else t for j, t in enumerate(tokens)) for i in todo]
            else:
                variants = [text]
            svecs = self._encode(variants)
        word_vec = {i: v for (i, _, _), v in zip(words, self._word_vectors([w[2] for w in words]))}

        candidates: list[Candidate] = []
        for n_i, i in enumerate(todo):
            syns = wsyns[i]
            vecs = self._sense_vectors(syns)
            ev_parts = []
            cue_of = None
            if cfg.scoring in ("sentence", "hybrid"):
                sv = svecs[n_i] if cfg.mask else svecs[0]
                ev_parts.append(vecs @ sv)
            if cfg.scoring in ("context", "hybrid"):
                others = [j for j, _, _ in words if j != i]
                if others:
                    sim = vecs @ np.stack([word_vec[j] for j in others]).T
                    ev_parts.append(sim.max(axis=1))
                    if cfg.scoring == "context":
                        cue_of = [others[int(k)] for k in sim.argmax(axis=1)]
                elif cfg.scoring == "context":
                    continue
            if not ev_parts:
                continue
            ev = np.mean(ev_parts, axis=0)
            if cfg.gamma:
                ev = ev + cfg.gamma * np.array([np.log1p(self._count(sy, tokens[i].lower())) for sy in syns])
            pair = self._best_pair(syns, vecs, ev, cue_of, relaxed=target_index is not None)
            if pair is None:
                continue
            a, b, pscore, ssim = pair
            pscore -= cfg.lam * float(np.log(len(syns)))
            low = tokens[i].lower()
            infos = [
                SenseInfo(synset=syns[j].name(), lemma=low, gloss=syns[j].definition(),
                          lexname=syns[j].lexname(),
                          domain=DOMAIN_NAMES.get(syns[j].lexname(), syns[j].lexname()),
                          score=float(ev[j]))
                for j in (a, b)
            ]
            candidates.append(Candidate(index=i, word=tokens[i], senses=infos, pun_score=pscore,
                                        gap=abs(infos[0].score - infos[1].score),
                                        n_senses=len(syns), sense_sim=ssim))

        candidates.sort(key=lambda c: -c.pun_score)
        if not candidates:
            return PunAnalysis(text, tokens, False, float("-inf"))
        best = candidates[0]
        analysis = PunAnalysis(
            sentence=text, tokens=tokens, is_pun=best.pun_score >= cfg.tau_pun,
            pun_score=best.pun_score, pun_word=best.word, pun_index=best.index,
            senses=best.senses, candidates=candidates,
        )
        analysis.cues = self._find_cues(words, best, word_vec)
        return analysis

    def sense_evidence(self, tokens: list[str], index: int):
        """Evidence that each WordNet sense of tokens[index] fits the sentence (no pair search).
        Used for the validity tests. Returns (synsets, evidence array)."""
        cfg = self.config
        low = tokens[index].lower()
        syns = self._limit(wn.synsets(low))
        vecs = self._sense_vectors(syns)
        parts = []
        if cfg.scoring in ("sentence", "hybrid"):
            masked = [("[MASK]" if j == index else t) for j, t in enumerate(tokens)] if cfg.mask else tokens
            parts.append(vecs @ self._encode([" ".join(masked)])[0])
        if cfg.scoring in ("context", "hybrid"):
            others = [w for w in self.content_words(tokens) if w[0] != index]
            if others:
                wv = self._word_vectors([w[2] for w in others])
                parts.append((vecs @ wv.T).max(axis=1))
        ev = np.mean(parts, axis=0)
        if cfg.gamma:
            ev = ev + cfg.gamma * np.array([np.log1p(self._count(sy, low)) for sy in syns])
        return syns, ev

    def _find_cues(self, words, cand: Candidate, word_vec) -> list[list[str]]:
        """Words that prefer one sense over the other become that sense's cues."""
        others = [(i, tok) for i, tok, _ in words if i != cand.index]
        if not others:
            return [[], []]
        sense_vecs = self._sense_vectors([wn.synset(s.synset) for s in cand.senses])
        sims = np.stack([word_vec[i] for i, _ in others]) @ sense_vecs.T     # (n_words, 2)
        cues: list[list[str]] = []
        for k in (0, 1):
            pref = sims[:, k] - sims[:, 1 - k]
            order = np.argsort(-pref)
            chosen = [others[j][1] for j in order[: self.config.n_cues] if pref[j] > 0]
            if not chosen:                                  # nothing prefers this sense: closest word
                chosen = [others[int(np.argmax(sims[:, k]))][1]]
            cues.append(chosen)
        return cues


# ---------------------------------------------------------------------------
# Learned calibration (small logistic regressions trained on the DEV split only)
# ---------------------------------------------------------------------------
RANKER_CONFIGS = {
    "loc": PunConfig(scoring="hybrid", mask=True, gamma=0.0, max_per_pos=4),
    "all": PunConfig(scoring="hybrid", mask=True, gamma=0.0),
    "frq": PunConfig(scoring="hybrid", mask=True, gamma=0.03),
    "ctx": PunConfig(scoring="context", mask=False),
}
N_FEATURES = 4 * 7 + 2
_FILL = -1.0


def candidate_features(analyzers: dict[str, "PunAnalyzer"], tokens: list[str]):
    """One feature row per candidate word. Only scores / WordNet statistics are used
    (no token position, no sentence length). Returns (indices, matrix)."""
    per = {}
    for name, an in analyzers.items():
        per[name] = {c.index: c for c in an.analyze(tokens).candidates}
    idxs = sorted(set().union(*[set(d) for d in per.values()]))
    best = {n: max((c.pun_score for c in d.values()), default=0.0) for n, d in per.items()}
    order = {n: [c.index for c in sorted(d.values(), key=lambda x: -x.pun_score)] for n, d in per.items()}
    rows = []
    for i in idxs:
        f = []
        for name, d in per.items():
            c = d.get(i)
            if c is None:
                f += [_FILL] * 5 + [0.0, 0.0]
                continue
            e = sorted([c.senses[0].score, c.senses[1].score])
            f += [c.pun_score, c.pun_score - best[name], e[0], c.sense_sim, float(np.log(c.n_senses)),
                  float(order[name].index(i)), 1.0]
        c = per["frq"].get(i)
        low = tokens[i].lower()
        f += [float(np.log1p(PunAnalyzer._count(wn.synset(s.synset), low))) for s in c.senses] if c else [0.0, 0.0]
        rows.append(f)
    return idxs, np.array(rows, dtype=float).reshape(len(idxs), N_FEATURES)


def detection_summary(probs: np.ndarray, raw: np.ndarray) -> list[float]:
    p = sorted(probs.tolist(), reverse=True) or [0.0]
    top2 = p[1] if len(p) > 1 else 0.0
    return [p[0], p[0] - top2, float(np.mean(p[:3])), float(raw[:, 0].max()) if len(raw) else 0.0]


class LearnedPunModel:
    """Word ranker + pun detector, stored as plain JSON (means, scales, coefficients)."""

    def __init__(self, spec: dict):
        self.spec = spec

    @classmethod
    def load(cls, path) -> "LearnedPunModel":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    @staticmethod
    def _lr(part: dict, X: np.ndarray) -> np.ndarray:
        z = (X - np.array(part["mean"])) / np.array(part["scale"])
        return 1.0 / (1.0 + np.exp(-(z @ np.array(part["coef"]) + part["intercept"])))

    def word_probs(self, raw: np.ndarray) -> np.ndarray:
        return self._lr(self.spec["word"], raw) if len(raw) else np.zeros(0)

    def pun_prob(self, probs: np.ndarray, raw: np.ndarray) -> float:
        x = np.array([detection_summary(probs, raw)])
        return float(self._lr(self.spec["detector"], x)[0])


class TwoStagePunAnalyzer:
    """Stage 1 finds the pun word and decides pun / not pun; stage 2 picks its two meanings.

    If ranker_model.json exists (trained by ranker.py on DEV) the learned word ranker and
    detector are used; otherwise the rule-based fallback (settings chosen on DEV) is used.
    """

    CALIBRATION = Path(__file__).parent / "calibration.json"
    MODEL = Path(__file__).parent / "ranker_model.json"

    def __init__(self, tau: float | None = None, use_learned: bool = True):
        self.locate = PunAnalyzer(PunConfig(scoring="hybrid", mask=True, gamma=0.0, max_per_pos=4))
        self.sense = PunAnalyzer(PunConfig(scoring="hybrid", mask=True, gamma=0.03))
        self.learned = LearnedPunModel.load(self.MODEL) if use_learned and self.MODEL.exists() else None
        self._rank_analyzers = {n: PunAnalyzer(c) for n, c in RANKER_CONFIGS.items()} if self.learned else None
        if tau is None:
            tau = 0.35
            if self.CALIBRATION.exists():
                tau = json.loads(self.CALIBRATION.read_text(encoding="utf-8")).get("tau", tau)
        self.tau = tau
        self.det_threshold = None
        if self.learned:   # chatbot operating point (falls back to the balanced one)
            self.det_threshold = self.learned.spec.get("chat_threshold", self.learned.spec.get("det_threshold", 0.5))

    def analyze(self, sentence: str) -> PunAnalysis:
        tokens = PunAnalyzer.tokenize(sentence)
        if self.learned is None:
            r = self.locate.analyze(sentence)
            if r.pun_index is None:
                return r
            r2 = self.sense.analyze(r.tokens, target_index=r.pun_index)
            if len(r2.senses) == 2:
                r.senses, r.cues = r2.senses, r2.cues
            r.is_pun = r.pun_score >= self.tau
            return r

        idxs, raw = candidate_features(self._rank_analyzers, tokens)
        if not idxs:
            return PunAnalysis(sentence, tokens, False, 0.0)
        probs = self.learned.word_probs(raw)
        k = int(np.argmax(probs))
        pun_p = self.learned.pun_prob(probs, raw)
        idx = idxs[k]
        r = self.sense.analyze(tokens, target_index=idx)
        out = PunAnalysis(sentence=sentence, tokens=tokens, is_pun=pun_p >= self.det_threshold,
                          pun_score=pun_p, pun_word=tokens[idx], pun_index=idx,
                          senses=r.senses, cues=r.cues, candidates=r.candidates)
        return out


def _demo() -> None:
    examples = [
        "I used to be a banker, but I lost interest.",
        "The electrician was shocked when he received the bill.",
        "The electrician fixed the outlet.",
        "What is tomorrow's weather?",
    ]
    analyzer = PunAnalyzer()
    for s in examples:
        r = analyzer.analyze(s)
        print(f"\n{s}\n  is_pun={r.is_pun}  pun_score={r.pun_score:.3f}  pun_word={r.pun_word}")
        for k, sense in enumerate(r.senses, 1):
            print(f"  sense {k}: {sense.synset} [{sense.domain}] ev={sense.score:.3f}  {sense.gloss}")
        if r.cues:
            print(f"  cues: {r.cues}")


if __name__ == "__main__":
    _demo()
