# Findings

This is the research that chose `rws`'s method. It was run in November 2026 on one person's Reader library: 997 documents rated `score-low` (16%), `score-medium` (60%) or `score-high` (24%) after reading. The question was how well a document's rating can be predicted from its text, beyond what its source and length already say. All the numbers here come from that one library. Expect yours to differ, and use `rws train`'s cross-validation report to see how.

The full tables are in [`results/eval_tables.md`](results/eval_tables.md) (steps 3–4) and [`results/combine_tables.md`](results/combine_tables.md) (step 6).

## Method

**Feature sets:**

- **A, metadata:** site, author, format and a length band, as binary tokens.
- **B, content:** a bge-m3 embedding of the text.
- **C, style embeddings:** StyleDistance and Wegmann.
- **D:** 27 hand-built style statistics.
- **L:** log word count.
- **LLM:** Claude Sonnet's rubric judgement.

**Models.** Two balanced logistic regressions, for P(≥ medium) and P(high), with the score as their sum. C and the PCA size were tuned in an inner cross-validation. Gradient boosting, stacking and averaging were also tried.

**Evaluation.** Every row was evaluated three ways, with every transformation fitted inside the training fold:

1. **CV:** repeated stratified 5-fold cross-validation.
2. **Time:** a holdout of the newest quarter.
3. **LSO:** leave-source-out, with folds grouped by site, so the model never sees a test document's source in training.

The headline metrics are AUC for high-vs-rest and low-vs-rest. **Selection** is the mean of the time and LSO AUCs. The rule was to pick the simplest model within 0.01 of the best. At this sample size, differences under about 0.03 are noise.

## Results

| Model | CV high / low | Time high / low | LSO high / low | Selection |
|---|---|---|---|---|
| A, metadata baseline | 0.674 / 0.707 | 0.644 / 0.686 | 0.629 / 0.638 | 0.649 |
| L, length alone | 0.652 / 0.664 | 0.643 / 0.692 | 0.655 / 0.666 | 0.664 |
| B, content | 0.653 / 0.744 | 0.666 / 0.745 | 0.645 / 0.737 | 0.698 |
| **B+L**, the `--no-llm` model | 0.665 / 0.740 | 0.685 / 0.762 | 0.661 / 0.735 | 0.711 |
| B+C+D, content and style | 0.671 / 0.750 | 0.679 / 0.780 | 0.670 / 0.730 | 0.715 |
| A+B+C+D, everything except the LLM | 0.675 / 0.752 | 0.679 / 0.780 | 0.674 / 0.734 | 0.717 |
| LLM alone | 0.670 / 0.735 | 0.687 / 0.739 | 0.673 / 0.740 | 0.710 |
| **B+L+LLM**, the default model | 0.685 / 0.765 | 0.728 / 0.798 | 0.682 / 0.759 | **0.742** |

**What this means:**

- **Low ratings are predictable, high ones moderately so.** The default model's AUC is 0.76–0.80 for low and 0.68–0.73 for high. It's a good "skip this" filter and a fair "read this first" ranker.
- **Metadata doesn't generalise.** Source and author look useful in cross-validation, because sources repeat across folds, but they fall to 0.63 on unseen sources and add nothing on top of the text. `rws` doesn't use them as features. Claude does see the site and author in its prompt.
- **Style isn't a separate signal.** The style embeddings correlate 0.70 with content and add about 0.00 AUC over it. Almost all of what the style statistics add is length, so length alone (L) replaces them.
- **Claude reading the article is the one addition that helps.** On its own, the judgement matches content plus length, and the two are complementary: about +0.02 to +0.04 AUC on every check, both ends, including unseen sources. It costs about $0.0028 per document.
- **Medium means "no strong opinion".** A forced three-way split was 58% accurate, against 60% for always guessing medium. The model rarely confused low with high (28 of 997). That's why `rws` reports a score and two cut-offs rather than a class.
- **The score tracks real engagement.** Highlights were never a feature. Even so, the top quarter of out-of-fold scores had highlights 41% of the time, against 2% for the bottom quarter.

## What was tried and left out

| Idea | Result |
|---|---|
| Stacking or averaging per-block models | Tied the joint model on unseen sources: more complex for no gain |
| Gradient boosting | Worse than logistic regression on every check: too little data |
| Claude prompted with 12 rated examples, or a taste profile written from rated documents | Tied, or traded high-end AUC for low-end AUC. Both put training labels in the prompt |
| Averaging three Claude runs | No gain, at three times the cost |
| Embedding similarity to past reading ("novelty") | +0.003. Highly rated documents were *more* similar to past reading: similarity measures topic, not newness |
| Claude judging novelty against the five nearest earlier reads | +0.004 net, under the bar, at 50% more cost |

## Caveats

- **One library, one reader.** These results come from about 1,000 ratings by one person, mostly in English.
- **Unknown ceiling.** No blind re-rating was done, so it's unknown how consistent the ratings themselves are, and so how close the model is to the best possible.
- **Approximate time split.** The rating tags' timestamps had been rewritten, so the time holdout orders documents by archive date as a stand-in for rating date.
- **Format.** Product pages, home pages and stubs account for many of the worst misses. The rating there judged the product, not the text.
