# Pun Analysis Chatbot (CNIT 58100, Group 9)

A restricted chatbot that checks whether a sentence is a pun, finds the pun word, gives the two
meanings (WordNet definitions), the context cues behind each meaning, and explains why it works.
Everything it says comes from WordNet 3.1 and our scoring method - no generative model.

![Terminal demo](docs/media/demo.gif)

*Terminal demo (sped up 2.5x). Full-speed clip: [docs/media/demo.mp4](docs/media/demo.mp4).*

**Context.** Group 9 final project for CNIT 58100 Natural Language Processing (Purdue University, Fall 2026),
team: You-Yu Liou, Otmane, Sachin and Justin. This repository contains the `pun_bot` implementation I built:
the WordNet 3.1 + Sentence-BERT analysis engine, the trained word ranker and pun detector, the evaluation and
validity tests, and the terminal chatbot. Teammates' prototypes and presentation materials are not included.
Full written report: [docs/Pun_Chatbot_Report.pdf](docs/Pun_Chatbot_Report.pdf).

```
User: I used to be a banker, but I lost interest.
Bot:  I classify it as a structurally valid pun.
User: What are the two meanings?
Bot:  Pun word: ...
      Sense 1: ...
      Sense 2: ...
User: What contextual evidence supports them?
Bot:  First-sense cues: ... Second-sense cues: ...
User: Why does it work?
Bot:  <Word> supports both interpretations, and the contrast between their domains (...) creates the humor.
User: What is tomorrow's weather?
Bot:  That question is outside my pun-analysis scope.
```

## Run it

All commands use the conda env `group_project` (Python 3.11; torch-CPU, nltk, sentence-transformers,
scikit-learn, defusedxml).

**First-time setup on a new machine** (about 10 minutes, ~1.5 GB, mostly PyTorch):

```powershell
conda create -n group_project python=3.11 -y
conda activate group_project
pip install -r requirements.txt
python setup_data.py                  # WordNet 3.1, stopwords, Sentence-BERT model (add --gpt2 for coherence_test.py)
```

Then:

```powershell
conda activate group_project
python chatbot.py                     # interactive chat ("quit" to leave)
python chatbot.py --strict            # two-way answer at the balanced threshold (no 'unsure' band)
python chatbot.py --demo              # scripted Milestone 5 conversation
```

Follow-up questions are recognised by keywords: *meaning/sense/definition*, *evidence/cue/clue/context/support*,
*why/explain/funny*. Any other question is answered with the out-of-scope message.

## Folder layout

```
./
|-- chatbot.py, pun_core.py          run the chatbot (dialogue + analysis engine)
|-- ranker_model.json, calibration.json    trained model and the frozen thresholds
|-- requirements.txt, setup_data.py, README.md
|-- training/        data loading, training, calibration
|-- experiments/     validity tests, comparisons, analyses, exports
|-- data/            SemEval-2017 Task 7 data (with its LICENCE), hand-written validation sets (CSV)
|-- docs/            written report (PDF) and demo media
`-- results/         result files, cached features, logs, error samples
```

| File | Role |
|---|---|
| `pun_core.py` | **Task 1** - WordNet 3.1 senses, Sentence-BERT evidence, pun-word search, cues, domains, two-stage analyzer |
| `chatbot.py` | **Task 3** - terminal dialogue (three-way answer, intent rules) |
| `ranker_model.json`, `calibration.json` | Trained coefficients and the two frozen detection thresholds |
| `training/evaluate.py` | **Task 2** - SemEval loader, DEV/TEST split, P/R/F1 (official definitions), MFS / Lesk baselines |
| `training/ranker.py` | Small logistic regressions (word ranker + pun detector); `--build`, `--cv`, `--train`, `--final`, `--nested` |
| `training/calibrate.py` | Old rule-based threshold (only used when `ranker_model.json` is absent) |
| `experiments/validity.py` | **Task 2** - Milestone 4 validity tests (contrastive, paraphrase, cue removal, traps) |
| `experiments/coherence_test.py` | Do both readings of a pun give a fluent sentence? (distilgpt2) |
| `experiments/intent_test.py` | 51-message test of the chatbot's intent recognition |
| `experiments/band_analysis.py` | Reliability of the three-way answer (pun / unsure / not a pun) |
| `experiments/artifact_check.py` | SemEval's pun / non-pun split is partly separable by surface style (see below) |
| `experiments/compare_otmane.py` | Scores the teammate prototype on the same SemEval texts (needs his `group9-pun` code, not included here; saved output in `results/`) |
| `experiments/veto_analysis.py` | Exploratory: our detector AND the teammate's validation (uses saved `results/otmane_results.jsonl`) |
| `experiments/error_samples.py` | Exports 50 wrong location and 50 wrong sense cases to `results/error_analysis/*.csv` |
| `experiments/export_validation_sets.py` | Writes `data/validation_sets/*.csv` with annotator columns |
| `data/semeval_raw/` | SemEval-2017 Task 7 archive (trial + test + scorer) |
| `data/validation_sets/` | Hand-written validity sentences (CSV, four empty annotator columns) |
| `results/*.json`, `results/features.json`, `results/otmane_results.jsonl` | Machine-readable results and cached features |
| `results/error_analysis/` | CSVs with empty `error_type` / `notes` columns for teammates to fill in |
| `results/logs/` | Raw outputs of the experiments quoted below |

## Method

1. **Candidates**: every content word with >= 2 WordNet 3.1 senses, *any* part of speech
   (27% of gold puns have two senses of different POS, so restricting POS makes them unreachable).
2. **Evidence per sense**: mean of (a) cosine between the sentence *with the candidate masked* and the sense
   text (synonyms + gloss + examples) and (b) the best single other word vs the sense text (cue word).
   Optional SemCor-frequency prior `gamma * log(1+count)` (used for sense identification only).
3. **Pair search**: best pair of *distinct* senses (`min(ev_a, ev_b) + 0.3 * (1 - cos(sense_a, sense_b))`).
4. **Pun word / detection**: 4 variants of the above produce 30 features per word; a logistic regression ranks
   the words and a second one scores the sentence. No token-position or sentence-length features are used.
5. **Two stages**: stage 1 chooses the word (and pun / not pun); stage 2 re-scores that word's senses with the
   frequency prior to choose the two meanings; cues = words that prefer one sense over the other; domain =
   WordNet lexicographer file.

## Evaluation protocol

* Data: SemEval-2017 Task 7, **homographic** subtasks: 2250 texts (1607 puns / 643 non-puns).
* Split by pun-word lemma (the same pun word never appears in both parts): **DEV 900 / TEST 1350**.
  Model selection and training use DEV only (grouped 5-fold CV for the learned parts); thresholds are
  fixed on DEV before TEST is scored.
* Metrics: detection P/R/F1/Acc; location and sense identification with the official coverage / precision /
  recall / F1; gold sense keys (WordNet 3.1) are matched on synsets.
* Baselines: always-pun and random (detection); random word (location); most-frequent-sense and Lesk
  (sense identification, given the gold pun word). "Last content word" is shown for reference only - it
  exploits the position bias of the dataset and is **not** used by our method.

## Results (TEST, n = 1350 texts)

| Task | Ours | Baselines |
|---|---|---|
| **Detection**, balanced threshold 0.48 | P 0.787 / R 0.713 / F1 0.748 / Acc 0.656 (recognises 194/381 non-puns) | always-pun: F1 0.836 / Acc 0.718 (0/381 non-puns) |
| **Detection**, chatbot threshold 0.36 | P 0.751 / R 0.904 / F1 0.821 / Acc 0.716 (91/381 non-puns) | random: F1 0.580 / Acc 0.493 |
| Detection score ROC-AUC | 0.663 | 0.5 = chance |
| **Location** (n = 969 puns) | P = R = F1 = **0.462** | random word 0.209; last word 0.618 (position bias, reference only) |
| **Sense identification** (n = 796, gold word given) | F1 **0.187** | Lesk 0.180; MFS 0.163 |

Thresholds: 0.48 maximises balanced accuracy on DEV; 0.36 is the largest threshold with >= 90% pun recall on DEV
(out-of-fold). Both were fixed on DEV before looking at TEST. With a 72% pun prevalence, "always pun" is a very
strong F1/Acc baseline, so **we do not claim better F1/Acc than it**; our detector only adds some ability to
reject non-puns.

### Recommended numbers: nested grouped cross-validation (all 2250 texts)

The single-split numbers above reuse one TEST split more than once, so the numbers below are the ones to
quote. `python training/ranker.py --nested`; raw output in `results/logs/nested_cv.txt`, `results/nested_cv_results.json`.
5 outer folds grouped by pun word; inside every outer training part the word model, the detector and both
thresholds are fitted again, so each text is scored by a model that never saw its pun word and no threshold
is tuned on the texts being scored. 95% CIs are bootstrap intervals over texts.

| Task | Ours | Reference |
|---|---|---|
| Detection, chatbot threshold (about 0.37) | P 0.758 / R 0.902 / **F1 0.824** (CI 0.808-0.839) / Acc 0.724; rejects 180/643 non-puns | always-pun: F1 0.833 (CI 0.820-0.847) / Acc 0.714 |
| Detection, balanced threshold (about 0.50-0.56) | P 0.812 / R 0.571 / F1 0.670 / Acc 0.599; rejects 431/643 non-puns | |
| Detection ROC-AUC | **0.665** (CI 0.637-0.693) | 0.5 = chance |
| Location (n = 1607 puns) | **0.465** (CI 0.440-0.489) | random content word 0.192 |
| Sense identification (n = 1298, gold word given) | **F1 0.197** (CI 0.177-0.222) | Lesk 0.176; MFS 0.166 |
| Sense identification, ours minus Lesk (paired) | +0.021 recall (CI -0.002 to +0.042) | interval includes 0 |

Reading: the detector does **not** beat "always pun" on F1/Acc (the intervals overlap) - it only trades
some pun recall for the ability to reject non-puns. Location is clearly above chance. The advantage over
Lesk in sense identification is small and **not statistically significant**.

### Comparison with the teammate prototype (Otmane, `group9-pun`)

`python experiments/compare_otmane.py` runs his `pun_analysis.py` unchanged on the same 2250 SemEval homographic texts
(his method has no training, so all texts can be scored; his own reported dev/final numbers were reproduced
exactly in our environment first). Raw output: `results/otmane_results.jsonl`, `results/logs/otmane_run.txt`.

| | Ours (nested CV) | Otmane (default thresholds) |
|---|---|---|
| Detection, balanced operating point | P 0.812 / R 0.571 / F1 **0.670** / Acc **0.599**; rejects 431/643 non-puns | P 0.756 / R 0.524 / F1 0.619 (CI 0.599-0.640) / Acc 0.539; rejects 371/643 |
| Detection, high-recall operating point | R 0.902, F1 0.824, rejects 180/643 | (single operating point only) |
| Detection ROC-AUC | 0.665 | 0.544 (proxy: his second-sense validation score) |
| Location | **0.465** (CI 0.440-0.489) | 0.397 (CI 0.372-0.420) |
| Sense identification, gold word given | **0.197** (CI 0.177-0.222; WordNet 3.1) | 0.151 (CI 0.132-0.173; WordNet 3.0, n=1289) |
| Always-pun reference | F1 0.833 / Acc 0.714 | |

On hand-written sentences (our 16: 8 ordinary + 8 puns) his rule-based validation is better: 13/16 correct vs.
8/16 (ours, balanced) and 9/16 (ours, chatbot threshold); on his own 22 sentences his reported accuracy is
0.83 (dev) / 0.75 (final) vs. our 0.33 / 0.44. The ordinary-ambiguous-word sentences in those sets are exactly
what his checks were designed to reject, and his thresholds were tuned while looking at three of the
sentences, so these numbers favour his method. Caveats for the SemEval comparison: ours uses supervised
calibration inside cross-validation; his is unsupervised; WordNet versions differ (3.1 vs 3.0).

### Chatbot intent test (`python experiments/intent_test.py`)

51 messages (8 meanings, 8 cues, 8 why, 3 "is this a pun?", 12 new sentences incl. jokes that contain
keywords such as "work" / "why", 12 off-topic). First run: **44/51 = 86.3%**; failures were (a) "humorous" not
matched, (b) "Is this a pun?" not implemented, (c) imperative off-topic messages ("Translate this...",
"Hello!") treated as new sentences. After fixing (a)-(c): **51/51** - but this second number is in-sample
(same author wrote the messages and fixed the classifier); add independent messages to `MESSAGES` for an
honest held-out estimate. Known limitation: off-topic imperatives are recognised from a short verb list only.

### Exploratory: requiring both our detector and Otmane's validation (`python experiments/veto_analysis.py`)

Rule fixed in advance, no tuning (pun <=> our probability >= threshold AND his `is_potential_pun`), out-of-fold:

| | non-puns rejected | puns kept | F1 | Acc |
|---|---|---|---|---|
| ours, chatbot threshold | 28% | 90% | 0.824 | 0.724 |
| ours AND Otmane (chatbot threshold) | 65% | 49% | 0.600 | 0.535 |
| ours, balanced threshold | 67% | 57% | 0.670 | 0.599 |
| ours AND Otmane (balanced) | 83% | 32% | 0.465 | 0.468 |

Rejecting more ordinary sentences costs the same number of real puns: there is no free improvement, which is
consistent with the weak detection signal (AUC 0.665).

### Three-way answer (`python experiments/band_analysis.py`, out-of-fold on 2250 texts)

The chatbot says *not a pun* below the chatbot threshold (0.36), *pun* above the balanced threshold (0.48)
and *I'm not sure* in between (both thresholds were fixed on training folds in advance).

| Answer | Share of texts | Really puns |
|---|---|---|
| not a pun | 15% | 47% (base rate 71%) |
| unsure | 35% | 68% |
| pun | 50% | 81% |

The bands have the right direction, but "not a pun" is still wrong for 53% of its answers; on the texts it
commits to (65%) accuracy is 0.748 vs. 0.733 for always-pun, so the band makes the bot less over-confident
without making it much more accurate.

### Coherence of the two readings (`python experiments/coherence_test.py`, distilgpt2, n = 8 per group)

Each reading of the pun word is substituted back into the sentence and scored by mean token log-probability.

| | mean fluency of original | mean worst drop when a reading is substituted |
|---|---|---|
| 8 puns | -3.89 | +0.32 |
| 8 ordinary sentences (one reading is the wrong sense) | -5.08 | +0.84 |
| 8 nonsense sentences | -8.07 | -0.24 (meaningless: they start so low) |

* "Both readings stay fluent" (small worst drop) separates puns from ordinary sentences: ROC-AUC 0.88 (n = 8 vs 8).
* The fluency of the original sentence separates real sentences from nonsense: ROC-AUC 1.00.
* So a coherent pun = a fluent sentence whose two substituted readings stay fluent. This is a small, author-written
  demonstration of the teacher's "coherent joke or nonsense" question, not a humour model; the readings,
  sentences and nonsense controls were written by one person and a small language model is a crude proxy.

### Why we do not simply train a pun detector (dataset style artefact)

`python experiments/artifact_check.py` (grouped 5-fold CV, all 2250 texts):

| Detector | ROC-AUC |
|---|---|
| Sentence length only (no meaning at all) | 0.687 |
| Length + characters + punctuation count | 0.806 |
| Logistic regression on the Sentence-BERT embedding | 0.894 |
| **Ours** (WordNet + Sentence-BERT scores) | 0.665 |
| Embedding classifier trained on all of SemEval, applied to our 16 hand-written sentences | AUC 0.641, accuracy 0.50, **8/8 ordinary sentences called puns** |

SemEval's pun and non-pun texts differ in surface style, so high detection scores on this dataset do not
show that a model understands puns, and a classifier trained on it does not transfer to new sentences.
Our detector scores below the length-only baseline, so we cannot claim it is "smarter"; we can only say
that it does not rely on this artefact and that it is weak.

### Validity tests (Milestone 4; hand-written sets in `experiments/validity.py`, `results/validity_results.json`)

| Test | Result (ours vs MFS / Lesk) |
|---|---|
| 1. Contrastive sentences (7 words x 2) | expected sense chosen 10/14 vs 6/14 (MFS), 8/14 (Lesk); different sense for the two sentences 6/7 (MFS 0/7, Lesk 5/7) |
| 2. Same meaning, different structure (6 pairs) | same sense in both 5/6 (MFS and Lesk 6/6, trivially, they ignore syntax); expected sense 7/12 vs 6/12 and 6/12 |
| 3. Removing the domain cue (6 sets) | evidence for the domain sense dropped in 6/6 (mean -0.20); it lost rank 1 in 2/6 (it was rank 1 in only 3 of the 6 with the cue) |
| 4. Trap sentences (8 ordinary + 8 puns) | only 1/8 ordinary sentences rejected at the chatbot threshold (2/8 balanced); mean p 0.52 (non-puns) vs 0.57 (puns) |

## Known limitations

* Detection is weak (AUC 0.66). Ordinary sentences containing polysemous words ("outlet", "bank", "pitcher")
  often score as high as real puns. Do not present the detector as reliable.
* Pun-word location is right less than half of the time; when it is wrong the meanings, cues and explanation
  that follow are wrong too. The flagship example "...lost interest" currently selects *lost*, not *interest*.
* Sense identification beats Lesk by only 0.007 F1 (small and not significance-tested).
* Gold senses outside the first WordNet senses of a word are hard to reach; ~19% of puns have a gold meaning
  that cannot be reached from the word's surface form at all.
* The TEST split was scored more than once: the detection run was repeated to add the chatbot threshold (the
  threshold itself was fixed on DEV by a rule written down in advance). Earlier exploratory runs (`results/logs/`,
  `results_v1`) used a different, ungrouped split and are not comparable.
* Hand-written validity sets are small (6-8 items each) and were written by the developer, not independently.

## Reproduce

```powershell
python training/evaluate.py --split dev            # DEV model-selection grid
python training/ranker.py --build                  # features for all texts (~15 min)
python training/ranker.py --cv --C 0.3             # grouped CV on DEV
python training/ranker.py --train                  # fit on DEV, writes ranker_model.json
python training/ranker.py --final                  # TEST detection + location (both thresholds)
python training/evaluate.py --split test --only D3g   # TEST sense identification + baselines
python experiments/validity.py                        # Milestone 4 validity tests
python training/ranker.py --nested                 # nested grouped CV over all texts (the numbers to quote)
python experiments/artifact_check.py                  # dataset style-artefact check
python experiments/error_samples.py                   # writes results/error_analysis/*.csv
```

Data citation: Miller, Hempelmann & Gurevych (2017), *SemEval-2017 Task 7: Detection and Interpretation of
English Puns*.

## License

Code: [MIT](LICENSE). The SemEval-2017 Task 7 data in `data/semeval_raw/` keeps its own terms (see its `LICENCE.md`).
