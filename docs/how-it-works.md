# How it works

The scorer predicts whether you'll rate a Reader document low, medium or high, before you read it. The evidence behind each choice is in [Findings](../experiments/FINDINGS.md).

```
Reader document (html_content + metadata)
        │
        ▼
 1. Text extraction ── plain text with paragraph breaks
        │
        ├──────────────────────┬──────────────────────────────┐
        ▼                      ▼                              ▼
 2. [B] Content           3. [L] Length                 4. [E] Claude judge (optional)
    bge-m3, local            log1p(word count)             metadata + first ~3k tokens
    400-token chunks ×≤24                                  → insight, originality,
    mean-pooled → 1,024                                      relevance, writing (1–5),
    StandardScaler                                           p_high, p_low, reason
    PCA(32, whitened)                                      median-imputed, standardised
        └──────── 32 ──────────┴──────── 1 ──────────────── 6 ───┘
                               ▼
        5. LogReg P(≥ medium) + LogReg P(high), C = 0.01, balanced
                               ▼
        6. score ∈ [0, 2] → bands at your low and high base rates
```

## 1. Text extraction (`documents.py`)

Reader's `html_content` is converted to plain text, with block elements (paragraphs, list items, headings, table cells) separated by blank lines. Scripts and styles are dropped. Reader's own `content` field is empty for most documents, so it isn't used.

## 2. Content, block B (`embed.py`)

| Setting | Value |
|---|---|
| Model | `BAAI/bge-m3`, fp16 on MPS and CUDA |
| Chunking | Paragraphs packed greedily into chunks of at most 400 tokens; an overlong paragraph splits into sentences, then token windows |
| Coverage | First 24 chunks, title prepended to the first |
| Thin texts | Under 30 words: the title plus whatever text there is |
| Pooling | L2-normalise each chunk vector, average, L2-normalise again |
| Reduction | `StandardScaler` then `PCA(32, whiten=True)`, fitted on your rated documents |

bge-m3 is multilingual. PCA matters because a few hundred labels can't support 1,024 weights.

## 3. Length, block L

`log1p` of Reader's word count, falling back to the extracted text's, then standardised. Length is the strongest single cue (about 0.65 AUC on its own), so it's an explicit feature rather than something the embedding has to infer.

## 4. Claude's judgement, block E (`judge.py`)

| Setting | Value |
|---|---|
| Model | `claude-sonnet-5-5` through the Message Batches API (half price), no extended thinking |
| System prompt | A fixed rubric plus your label base rates rounded to 5%, cached |
| Input | Title, site, author, format, length, and the text cut to about 3,000 tokens |
| Output | JSON: `insight`, `originality`, `relevance`, `writing` (1–5), `overall`, `p_high`, `p_low` (0–100), `reason` |

The six numbers are features. The `reason` is shown next to the score. The prompt holds no labelled examples, so judgements never leak training labels, and they don't need redoing when you retrain. Each judgement is stored by prompt and document, so a document is judged once.

When Claude has no judgement for a document (a failed request, or `--no-llm`), it's scored by the B+L model instead. Imputed judgements would pull every score toward medium.

## 5–6. Model, score and bands (`model.py`)

Two `LogisticRegression(C=0.01, class_weight="balanced")` models share the features. One predicts P(rating ≥ medium), the other P(rating = high). They respect the order low < medium < high without assuming the gaps are equal. **The score is their sum, from 0 to 2.**

The bands are cut-offs on the training scores. If 16% of your ratings are low and 24% high, the bottom 16% of scores become `pred-low` and the top 24% `pred-high`. The bands are a ranking with two cut-offs, not a classifier: a forced three-way split was less accurate than calling everything medium, but the model rarely confuses low with high.

`rws train` fits both the full model (B+L+E) and the B+L fallback, reports 5-fold cross-validated AUC for each, and saves them in `model.joblib` with the cut-offs and your tag names.

## Limits

- **High ratings are only moderately predictable.** The scorer is better at "skip this" than at "read this first".
- **Formats.** Product pages, home pages and transcripts are scored as if they were articles.
- **Very long documents** (books, long PDFs) may be longer than anything you've rated, so their scores are extrapolations, and length weighs heavily.
- **Your ratings are noisy too.** No model can be more consistent than the ratings it learns from, and that ceiling is unknown.
- **Drift.** Tastes change. Retrain as you rate more.
