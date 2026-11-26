"""setup_data.py - one-time download of the language resources the project needs.

  python setup_data.py            # NLTK corpora + Sentence-BERT model
  python setup_data.py --gpt2     # also distilgpt2 (only for coherence_test.py)

Resources:
  wordnet31   WordNet 3.1 (the SemEval-2017 gold answers use WordNet 3.1 sense keys)
  wordnet     WordNet 3.0 (only needed by compare_otmane.py, which runs the teammate's prototype)
  stopwords   English stop-word list
  all-MiniLM-L6-v2   Sentence-BERT model (~90 MB)
"""
import sys

import nltk


def main() -> None:
    for corpus in ("wordnet31", "wordnet", "omw-1.4", "stopwords"):
        print(f"NLTK {corpus}:", "ok" if nltk.download(corpus, quiet=True) else "FAILED")

    from sentence_transformers import SentenceTransformer
    SentenceTransformer("all-MiniLM-L6-v2")
    print("Sentence-BERT all-MiniLM-L6-v2: ok")

    if "--gpt2" in sys.argv:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        AutoTokenizer.from_pretrained("distilgpt2")
        AutoModelForCausalLM.from_pretrained("distilgpt2")
        print("distilgpt2: ok")

    from nltk.corpus import wordnet31 as wn
    print("check: WordNet", wn.get_version(), "- senses of 'interest':", len(wn.synsets("interest")))


if __name__ == "__main__":
    main()
