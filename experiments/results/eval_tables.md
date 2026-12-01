# Step 3 and 4 evaluation

Items: 997 labelled with all feature blocks (0 dropped for missing features); labels {0: 160, 1: 598, 2: 239} (0 low, 1 medium, 2 high); 60 short (n_words < 150).
Embedding dims: {'B': 1024, 'Csd': 768, 'Cweg': 768, 'D': 27}.

Note on eval 2: label_at is not the scoring date (most score tags were rewritten on 2026-11-29), so it is last_moved_at (the move to the archive), falling back to last_opened_at then saved_at. Eval 2 is the newest quarter by archive date, a stand-in for tag date.

Score = P(>= medium) + P(high) from two balanced logistic regressions. Metadata vocabulary, scaling, PCA (per embedding block, whitened) and imputation are fitted inside each training fold. Embedding rows tune C in {0.01, 0.1, 1} and PCA dims in {32, 64} by inner 3-fold CV on the training fold (grouped by source inside the leave-source-out eval), scoring mean(AUC-high, AUC-low). Row A is the PLAN.md baseline with C = 1 and no tuning.
'High in top Q' = share of the top-scored quarter that is high (base rate ~24%); 'Low in bottom Q' = share of the bottom quarter that is low (base rate ~16%). Short-item tables use the same models, with short items removed from each test set.

**Style model used as C in combinations: styledistance** (mean of eval-2 and eval-3 AUCs: styledistance 0.686, wegmann 0.660).
**Best linear row: A+B+C+D. Best overall: A+B+C+D** (selection = mean of eval-2 AUC-high, AUC-low and eval-3 AUC-high, AUC-low).

## Ablation


### Eval 1: repeated stratified 5-fold x 4 (mean ± sd across 20 folds) — All items

| Row | AUC high | AUC low | Spearman | High in top Q | Low in bottom Q |
|---|---|---|---|---|---|
| A | 0.674 ± 0.040 | 0.707 ± 0.048 | 0.328 ± 0.065 | 36% ± 6 | 28% ± 4 |
| B | 0.653 ± 0.037 | 0.744 ± 0.037 | 0.332 ± 0.044 | 40% ± 5 | 33% ± 4 |
| C (styledistance) | 0.641 ± 0.044 | 0.732 ± 0.052 | 0.311 ± 0.063 | 37% ± 5 | 33% ± 5 |
| C' (wegmann) | 0.623 ± 0.041 | 0.690 ± 0.042 | 0.262 ± 0.048 | 34% ± 5 | 30% ± 4 |
| D | 0.653 ± 0.047 | 0.674 ± 0.064 | 0.283 ± 0.075 | 38% ± 5 | 29% ± 5 |
| B+C | 0.651 ± 0.042 | 0.753 ± 0.034 | 0.336 ± 0.051 | 38% ± 5 | 35% ± 4 |
| B+C+D | 0.671 ± 0.044 | 0.750 ± 0.040 | 0.355 ± 0.054 | 41% ± 5 | 36% ± 3 |
| A+B+C+D | 0.675 ± 0.046 | 0.752 ± 0.039 | 0.361 ± 0.058 | 42% ± 5 | 36% ± 4 |
| A+B | 0.672 ± 0.039 | 0.753 ± 0.034 | 0.358 ± 0.046 | 40% ± 5 | 34% ± 4 |
| A+D | 0.656 ± 0.044 | 0.675 ± 0.062 | 0.287 ± 0.069 | 39% ± 6 | 28% ± 5 |
| L (log word count) | 0.652 ± 0.045 | 0.664 ± 0.058 | 0.275 ± 0.069 | 41% ± 5 | 26% ± 4 |
| B+C+D+L | 0.672 ± 0.045 | 0.750 ± 0.040 | 0.356 ± 0.055 | 41% ± 5 | 36% ± 3 |
| D (no length cols) | 0.617 ± 0.049 | 0.651 ± 0.059 | 0.229 ± 0.070 | 33% ± 6 | 26% ± 3 |
| B+C+D (no length cols) | 0.654 ± 0.040 | 0.750 ± 0.039 | 0.338 ± 0.050 | 36% ± 4 | 36% ± 4 |
| GBM [A+B+C+D] | 0.663 ± 0.044 | 0.718 ± 0.043 | 0.324 ± 0.057 | 39% ± 5 | 34% ± 5 |
| A+B+C+D (trained w/o short) | 0.681 ± 0.040 | 0.746 ± 0.055 | 0.360 ± 0.067 | 43% ± 5 | 34% ± 6 |

### Eval 2: newest quarter by archive date (stand-in for tag date; point [bootstrap 95% CI]) — All items

| Row | AUC high | AUC low | Spearman | High in top Q | Low in bottom Q |
|---|---|---|---|---|---|
| A | 0.644 [0.55, 0.73] | 0.686 [0.52, 0.82] | 0.239 [0.10, 0.36] | 23% [16, 39] | 19% [8, 29] |
| B | 0.666 [0.59, 0.74] | 0.745 [0.63, 0.84] | 0.290 [0.18, 0.38] | 29% [18, 40] | 15% [6, 24] |
| C (styledistance) | 0.634 [0.55, 0.73] | 0.754 [0.62, 0.87] | 0.259 [0.14, 0.38] | 26% [16, 39] | 18% [8, 29] |
| C' (wegmann) | 0.568 [0.47, 0.66] | 0.760 [0.65, 0.86] | 0.191 [0.07, 0.31] | 19% [11, 31] | 18% [8, 27] |
| D | 0.614 [0.52, 0.70] | 0.745 [0.61, 0.86] | 0.234 [0.11, 0.35] | 26% [15, 37] | 21% [10, 31] |
| B+C | 0.653 [0.57, 0.73] | 0.764 [0.64, 0.87] | 0.284 [0.16, 0.39] | 32% [19, 44] | 18% [8, 27] |
| B+C+D | 0.679 [0.60, 0.76] | 0.780 [0.65, 0.88] | 0.319 [0.20, 0.43] | 32% [19, 45] | 19% [10, 29] |
| A+B+C+D | 0.679 [0.60, 0.76] | 0.780 [0.66, 0.88] | 0.319 [0.20, 0.43] | 32% [19, 47] | 19% [10, 29] |
| A+B | 0.678 [0.59, 0.76] | 0.729 [0.60, 0.83] | 0.295 [0.17, 0.40] | 27% [18, 39] | 15% [6, 23] |
| A+D | 0.630 [0.54, 0.72] | 0.744 [0.60, 0.87] | 0.251 [0.12, 0.37] | 26% [15, 39] | 19% [10, 31] |
| L (log word count) | 0.643 [0.54, 0.74] | 0.692 [0.56, 0.79] | 0.240 [0.10, 0.37] | 32% [19, 45] | 15% [5, 23] |
| B+C+D+L | 0.681 [0.60, 0.77] | 0.781 [0.66, 0.88] | 0.322 [0.20, 0.43] | 32% [19, 45] | 19% [10, 29] |
| D (no length cols) | 0.557 [0.46, 0.65] | 0.711 [0.57, 0.84] | 0.157 [0.03, 0.28] | 21% [11, 32] | 18% [8, 29] |
| B+C+D (no length cols) | 0.657 [0.57, 0.74] | 0.765 [0.63, 0.88] | 0.289 [0.17, 0.40] | 29% [18, 44] | 21% [10, 31] |
| GBM [A+B+C+D] | 0.674 [0.59, 0.77] | 0.757 [0.65, 0.85] | 0.304 [0.19, 0.41] | 31% [19, 44] | 19% [8, 29] |
| A+B+C+D (trained w/o short) | 0.661 [0.56, 0.75] | 0.734 [0.60, 0.86] | 0.275 [0.14, 0.39] | 33% [21, 47] | 14% [5, 24] |

### Eval 3: leave-source-out, StratifiedGroupKFold 5 folds x 3 seeds (mean ± sd across 15 folds) — All items

| Row | AUC high | AUC low | Spearman | High in top Q | Low in bottom Q |
|---|---|---|---|---|---|
| A | 0.629 ± 0.053 | 0.638 ± 0.060 | 0.234 ± 0.075 | 30% ± 9 | 22% ± 8 |
| B | 0.645 ± 0.063 | 0.737 ± 0.044 | 0.319 ± 0.083 | 39% ± 7 | 33% ± 5 |
| C (styledistance) | 0.638 ± 0.050 | 0.718 ± 0.055 | 0.298 ± 0.077 | 37% ± 5 | 31% ± 7 |
| C' (wegmann) | 0.623 ± 0.044 | 0.690 ± 0.053 | 0.263 ± 0.065 | 35% ± 6 | 30% ± 5 |
| D | 0.657 ± 0.058 | 0.659 ± 0.066 | 0.276 ± 0.093 | 39% ± 8 | 29% ± 7 |
| B+C | 0.645 ± 0.057 | 0.737 ± 0.043 | 0.319 ± 0.075 | 40% ± 6 | 32% ± 6 |
| B+C+D | 0.670 ± 0.061 | 0.730 ± 0.042 | 0.340 ± 0.076 | 43% ± 7 | 32% ± 6 |
| A+B+C+D | 0.674 ± 0.059 | 0.734 ± 0.042 | 0.347 ± 0.073 | 43% ± 6 | 32% ± 6 |
| A+B | 0.659 ± 0.058 | 0.741 ± 0.039 | 0.336 ± 0.076 | 40% ± 7 | 34% ± 4 |
| A+D | 0.665 ± 0.057 | 0.662 ± 0.060 | 0.287 ± 0.087 | 40% ± 7 | 28% ± 7 |
| L (log word count) | 0.655 ± 0.048 | 0.666 ± 0.049 | 0.279 ± 0.070 | 43% ± 4 | 28% ± 5 |
| B+C+D+L | 0.672 ± 0.061 | 0.728 ± 0.042 | 0.341 ± 0.075 | 43% ± 7 | 32% ± 6 |
| D (no length cols) | 0.621 ± 0.059 | 0.639 ± 0.063 | 0.225 ± 0.091 | 34% ± 9 | 25% ± 6 |
| B+C+D (no length cols) | 0.654 ± 0.061 | 0.731 ± 0.041 | 0.324 ± 0.076 | 40% ± 6 | 32% ± 6 |
| GBM [A+B+C+D] | 0.647 ± 0.039 | 0.689 ± 0.052 | 0.287 ± 0.057 | 41% ± 4 | 30% ± 6 |
| A+B+C+D (trained w/o short) | 0.671 ± 0.043 | 0.726 ± 0.092 | 0.336 ± 0.091 | 41% ± 6 | 32% ± 10 |

### Eval 1: repeated stratified 5-fold x 4 (mean ± sd across 20 folds) — Excluding short items (n_words < 150) from test sets

| Row | AUC high | AUC low | Spearman | High in top Q | Low in bottom Q |
|---|---|---|---|---|---|
| A | 0.681 ± 0.042 | 0.709 ± 0.056 | 0.336 ± 0.071 | 37% ± 6 | 29% ± 5 |
| B | 0.658 ± 0.036 | 0.743 ± 0.044 | 0.335 ± 0.049 | 40% ± 5 | 32% ± 5 |
| C (styledistance) | 0.654 ± 0.045 | 0.732 ± 0.053 | 0.321 ± 0.068 | 37% ± 5 | 32% ± 5 |
| C' (wegmann) | 0.626 ± 0.048 | 0.686 ± 0.042 | 0.261 ± 0.057 | 34% ± 6 | 29% ± 5 |
| D | 0.664 ± 0.049 | 0.679 ± 0.073 | 0.297 ± 0.086 | 39% ± 5 | 29% ± 5 |
| B+C | 0.661 ± 0.040 | 0.754 ± 0.037 | 0.345 ± 0.053 | 39% ± 5 | 34% ± 4 |
| B+C+D | 0.678 ± 0.045 | 0.749 ± 0.043 | 0.360 ± 0.058 | 42% ± 5 | 35% ± 3 |
| A+B+C+D | 0.683 ± 0.047 | 0.751 ± 0.042 | 0.366 ± 0.062 | 42% ± 5 | 34% ± 3 |
| A+B | 0.679 ± 0.036 | 0.755 ± 0.038 | 0.365 ± 0.047 | 41% ± 5 | 33% ± 5 |
| A+D | 0.667 ± 0.045 | 0.677 ± 0.069 | 0.299 ± 0.080 | 39% ± 6 | 28% ± 5 |
| L (log word count) | 0.667 ± 0.046 | 0.667 ± 0.074 | 0.292 ± 0.081 | 41% ± 6 | 27% ± 5 |
| B+C+D+L | 0.680 ± 0.045 | 0.748 ± 0.044 | 0.361 ± 0.059 | 42% ± 5 | 34% ± 3 |
| D (no length cols) | 0.625 ± 0.051 | 0.664 ± 0.063 | 0.246 ± 0.078 | 34% ± 6 | 26% ± 4 |
| B+C+D (no length cols) | 0.660 ± 0.041 | 0.750 ± 0.040 | 0.341 ± 0.054 | 37% ± 5 | 35% ± 4 |
| GBM [A+B+C+D] | 0.675 ± 0.046 | 0.719 ± 0.043 | 0.336 ± 0.058 | 41% ± 5 | 33% ± 4 |
| A+B+C+D (trained w/o short) | 0.681 ± 0.040 | 0.746 ± 0.055 | 0.360 ± 0.067 | 43% ± 5 | 34% ± 6 |

### Eval 2: newest quarter by archive date (stand-in for tag date; point [bootstrap 95% CI]) — Excluding short items (n_words < 150) from test sets

| Row | AUC high | AUC low | Spearman | High in top Q | Low in bottom Q |
|---|---|---|---|---|---|
| A | 0.642 [0.55, 0.73] | 0.677 [0.52, 0.83] | 0.232 [0.10, 0.36] | 20% [17, 38] | 17% [8, 27] |
| B | 0.675 [0.59, 0.76] | 0.751 [0.64, 0.86] | 0.299 [0.18, 0.40] | 30% [18, 43] | 13% [5, 23] |
| C (styledistance) | 0.642 [0.55, 0.73] | 0.736 [0.61, 0.87] | 0.256 [0.14, 0.37] | 28% [17, 40] | 17% [7, 27] |
| C' (wegmann) | 0.560 [0.46, 0.65] | 0.745 [0.63, 0.86] | 0.170 [0.04, 0.29] | 20% [12, 32] | 17% [7, 25] |
| D | 0.612 [0.52, 0.70] | 0.744 [0.60, 0.88] | 0.227 [0.10, 0.35] | 27% [15, 37] | 20% [8, 30] |
| B+C | 0.661 [0.57, 0.75] | 0.756 [0.63, 0.88] | 0.286 [0.17, 0.39] | 32% [20, 43] | 15% [7, 27] |
| B+C+D | 0.684 [0.59, 0.77] | 0.770 [0.65, 0.89] | 0.317 [0.20, 0.43] | 33% [20, 45] | 18% [8, 28] |
| A+B+C+D | 0.684 [0.60, 0.77] | 0.771 [0.65, 0.89] | 0.318 [0.20, 0.43] | 33% [20, 47] | 17% [7, 27] |
| A+B | 0.689 [0.60, 0.77] | 0.741 [0.62, 0.85] | 0.310 [0.19, 0.41] | 28% [18, 42] | 15% [5, 23] |
| A+D | 0.630 [0.53, 0.72] | 0.744 [0.60, 0.89] | 0.246 [0.12, 0.36] | 25% [15, 40] | 20% [8, 28] |
| L (log word count) | 0.641 [0.54, 0.74] | 0.680 [0.55, 0.79] | 0.231 [0.10, 0.35] | 33% [20, 45] | 13% [5, 22] |
| B+C+D+L | 0.686 [0.60, 0.77] | 0.771 [0.65, 0.89] | 0.319 [0.21, 0.43] | 33% [20, 45] | 18% [8, 28] |
| D (no length cols) | 0.556 [0.45, 0.65] | 0.712 [0.55, 0.86] | 0.152 [0.02, 0.28] | 22% [12, 33] | 17% [7, 27] |
| B+C+D (no length cols) | 0.662 [0.57, 0.75] | 0.755 [0.62, 0.88] | 0.286 [0.16, 0.40] | 30% [18, 43] | 18% [8, 28] |
| GBM [A+B+C+D] | 0.677 [0.59, 0.76] | 0.756 [0.66, 0.86] | 0.304 [0.18, 0.41] | 32% [18, 43] | 17% [7, 27] |
| A+B+C+D (trained w/o short) | 0.661 [0.56, 0.75] | 0.734 [0.60, 0.86] | 0.275 [0.14, 0.39] | 33% [21, 47] | 14% [5, 24] |

### Eval 3: leave-source-out, StratifiedGroupKFold 5 folds x 3 seeds (mean ± sd across 15 folds) — Excluding short items (n_words < 150) from test sets

| Row | AUC high | AUC low | Spearman | High in top Q | Low in bottom Q |
|---|---|---|---|---|---|
| A | 0.639 ± 0.043 | 0.639 ± 0.061 | 0.245 ± 0.063 | 29% ± 11 | 22% ± 7 |
| B | 0.652 ± 0.057 | 0.734 ± 0.047 | 0.322 ± 0.071 | 39% ± 7 | 31% ± 6 |
| C (styledistance) | 0.652 ± 0.045 | 0.717 ± 0.049 | 0.309 ± 0.070 | 37% ± 6 | 30% ± 6 |
| C' (wegmann) | 0.624 ± 0.035 | 0.685 ± 0.045 | 0.257 ± 0.054 | 35% ± 6 | 28% ± 4 |
| D | 0.670 ± 0.059 | 0.664 ± 0.073 | 0.293 ± 0.097 | 39% ± 7 | 27% ± 8 |
| B+C | 0.658 ± 0.050 | 0.736 ± 0.042 | 0.329 ± 0.065 | 40% ± 6 | 32% ± 6 |
| B+C+D | 0.680 ± 0.054 | 0.727 ± 0.044 | 0.347 ± 0.066 | 44% ± 7 | 31% ± 6 |
| A+B+C+D | 0.685 ± 0.053 | 0.732 ± 0.043 | 0.355 ± 0.064 | 44% ± 7 | 31% ± 6 |
| A+B | 0.667 ± 0.049 | 0.740 ± 0.041 | 0.342 ± 0.061 | 40% ± 7 | 32% ± 5 |
| A+D | 0.678 ± 0.058 | 0.668 ± 0.065 | 0.303 ± 0.091 | 40% ± 7 | 28% ± 7 |
| L (log word count) | 0.671 ± 0.044 | 0.667 ± 0.055 | 0.296 ± 0.064 | 43% ± 4 | 27% ± 5 |
| B+C+D+L | 0.682 ± 0.055 | 0.726 ± 0.044 | 0.348 ± 0.066 | 44% ± 8 | 31% ± 6 |
| D (no length cols) | 0.629 ± 0.060 | 0.654 ± 0.061 | 0.242 ± 0.095 | 34% ± 8 | 26% ± 6 |
| B+C+D (no length cols) | 0.662 ± 0.055 | 0.730 ± 0.039 | 0.329 ± 0.067 | 41% ± 7 | 31% ± 7 |
| GBM [A+B+C+D] | 0.664 ± 0.039 | 0.685 ± 0.063 | 0.301 ± 0.057 | 42% ± 4 | 30% ± 7 |
| A+B+C+D (trained w/o short) | 0.671 ± 0.043 | 0.726 ± 0.092 | 0.336 ± 0.091 | 41% ± 6 | 32% ± 10 |

## Selection scores and chosen hyperparameters

| Row | Selection score | Chosen params (count over 36 fits) |
|---|---|---|
| A | 0.649 | {"C": 1.0, "pca_k": null}: 36 |
| B | 0.698 | {"C": 0.01, "pca_k": 32}: 24, {"C": 0.01, "pca_k": 64}: 4, {"C": 0.1, "pca_k": 32}: 4, {"C": 1.0, "pca_k": 32}: 3, {"C": 1.0, "pca_k": 64}: 1 |
| C (styledistance) | 0.686 | {"C": 0.01, "pca_k": 32}: 32, {"C": 0.01, "pca_k": 64}: 4 |
| C' (wegmann) | 0.660 | {"C": 0.01, "pca_k": 64}: 20, {"C": 0.01, "pca_k": 32}: 8, {"C": 0.1, "pca_k": 64}: 4, {"C": 0.1, "pca_k": 32}: 3, {"C": 1.0, "pca_k": 32}: 1 |
| D | 0.669 | {"C": 0.01, "pca_k": null}: 36 |
| B+C | 0.700 | {"C": 0.01, "pca_k": 32}: 34, {"C": 0.01, "pca_k": 64}: 2 |
| B+C+D | 0.715 | {"C": 0.01, "pca_k": 32}: 34, {"C": 0.01, "pca_k": 64}: 2 |
| A+B+C+D | 0.717 | {"C": 0.01, "pca_k": 32}: 34, {"C": 0.01, "pca_k": 64}: 2 |
| A+B | 0.702 | {"C": 0.1, "pca_k": 32}: 22, {"C": 0.01, "pca_k": 32}: 8, {"C": 0.01, "pca_k": 64}: 3, {"C": 1.0, "pca_k": 32}: 2, {"C": 0.1, "pca_k": 64}: 1 |
| A+D | 0.675 | {"C": 0.01, "pca_k": null}: 25, {"C": 1.0, "pca_k": null}: 6, {"C": 0.1, "pca_k": null}: 5 |
| L (log word count) | 0.664 | {"C": 0.01, "pca_k": null}: 36 |
| B+C+D+L | 0.716 | {"C": 0.01, "pca_k": 32}: 34, {"C": 0.01, "pca_k": 64}: 2 |
| D (no length cols) | 0.632 | {"C": 0.01, "pca_k": null}: 34, {"C": 0.1, "pca_k": null}: 2 |
| B+C+D (no length cols) | 0.702 | {"C": 0.01, "pca_k": 32}: 33, {"C": 0.01, "pca_k": 64}: 3 |
| GBM [A+B+C+D] | 0.692 | {"C": 1.0, "pca_k": 32}: 36 |
| A+B+C+D (trained w/o short) | 0.698 | {"C": 0.01, "pca_k": 32}: 31, {"C": 0.01, "pca_k": 64}: 5 |

## Step 4 confounds (model: A+B+C+D)

### Length bands (out-of-fold, CV averaged over 4 repeats)

| group | n | n_high | n_low | auc_high | auc_low | spearman | topq_high | botq_low |
|---|---|---|---|---|---|---|---|---|
| <800 | 309 | 49 | 81 | 0.577 | 0.699 | 0.270 | 0.195 | 0.455 |
| 800-3000 | 591 | 145 | 67 | 0.659 | 0.760 | 0.323 | 0.405 | 0.304 |
| >3000 | 97 | 45 | 12 | 0.661 | 0.770 | 0.335 | 0.583 | 0.292 |

### Length bands (out-of-fold, leave-source-out averaged over 3 seeds)

| group | n | n_high | n_low | auc_high | auc_low | spearman | topq_high | botq_low |
|---|---|---|---|---|---|---|---|---|
| <800 | 309 | 49 | 81 | 0.548 | 0.663 | 0.212 | 0.208 | 0.416 |
| 800-3000 | 591 | 145 | 67 | 0.661 | 0.750 | 0.321 | 0.419 | 0.243 |
| >3000 | 97 | 45 | 12 | 0.656 | 0.770 | 0.327 | 0.500 | 0.292 |

Partial check: compare rows 'L (log word count)', 'B+C+D+L', 'D (no length cols)' and 'B+C+D (no length cols)' with 'B+C+D' in the ablation tables above. Length columns removed from D: ['log10_n_words', 'n_paragraphs_log'].

### Language (out-of-fold, CV)

Counts: {'en': 977, 'it': 17, 'unknown': 3}. Italian n is tiny; treat the Italian row as descriptive only, no conclusions.

| group | n | n_high | n_low | auc_high | auc_low | spearman | topq_high | botq_low |
|---|---|---|---|---|---|---|---|---|
| en | 977 | 236 | 150 | 0.677 | 0.752 | 0.359 | 0.439 | 0.340 |
| it | 17 | 3 | 8 | 0.810 | 0.556 | 0.230 | 0.250 | 0.250 |

### Language (out-of-fold, leave-source-out)

| group | n | n_high | n_low | auc_high | auc_low | spearman | topq_high | botq_low |
|---|---|---|---|---|---|---|---|---|
| en | 977 | 236 | 150 | 0.674 | 0.738 | 0.347 | 0.439 | 0.311 |
| it | 17 | 3 | 8 | 0.690 | 0.333 | -0.128 | 0.250 | 0.250 |

### Label validation: engagement by predicted-score quartile (CV out-of-fold)

| quartile | n | has_highlight | is_favorite | share_high | share_low |
|---|---|---|---|---|---|
| Q1 (lowest) | 250 | 0.024 | 0.000 | 0.116 | 0.352 |
| Q2 | 249 | 0.092 | 0.008 | 0.193 | 0.161 |
| Q3 | 249 | 0.213 | 0.000 | 0.205 | 0.088 |
| Q4 (highest) | 249 | 0.406 | 0.096 | 0.446 | 0.040 |

AUC of the out-of-fold score for has_highlight: 0.7781649011157208

### Selection bias: archived-unread items scored by a model fitted on all labelled items

Scored 3939 of 3939 archive_unread items (100% have the needed features).

| set | mean | q10 | q25 | q50 | q75 | q90 | share_above_labelled_oof_median |
|---|---|---|---|---|---|---|---|
| archive_unread | 0.799 | 0.388 | 0.521 | 0.766 | 1.040 | 1.272 | 0.210 |
| labelled_oof_cv | 1.052 | 0.571 | 0.783 | 1.094 | 1.328 | 1.471 | 0.499 |
| labelled_in_sample | 1.055 | 0.548 | 0.775 | 1.103 | 1.355 | 1.499 | 0.506 |
| labelled_oof_label0 | 0.788 | 0.433 | 0.549 | 0.718 | 0.988 | 1.277 | 0.200 |
| labelled_oof_label1 | 1.061 | 0.613 | 0.820 | 1.098 | 1.309 | 1.432 | 0.508 |
| labelled_oof_label2 | 1.206 | 0.700 | 0.992 | 1.279 | 1.445 | 1.560 | 0.678 |

Within category (archive_unread is mostly emails, unlike the labelled set; compare like with like):

| category | n_archive | n_labelled | mean_archive | mean_labelled_oof | median_archive | median_labelled_oof | share_archive_above_cat_labelled_median | share_archive_above_overall_labelled_median |
|---|---|---|---|---|---|---|---|---|
| article | 1805 | 914 | 0.855 | 1.058 | 0.840 | 1.099 | 0.258 | 0.262 |
| email | 2054 | 42 | 0.746 | 0.886 | 0.699 | 0.874 | 0.336 | 0.162 |
| video | 36 | 13 | 0.804 | 0.760 | 0.807 | 0.741 | 0.639 | 0.139 |
| tweet | 24 | 21 | 0.973 | 1.264 | 1.016 | 1.262 | 0.250 | 0.375 |
| rss | 14 | 2 |  |  |  |  |  |  |
| pdf | 5 | 4 |  |  |  |  |  |  |
| podcast | 0 | 1 |  |  |  |  |  |  |
| epub | 1 | 0 |  |  |  |  |  |  |

'labelled_oof_cv' uses out-of-fold scores (the fair comparison); 'labelled_in_sample' is the same model scoring its own training data.

## Interpretability

### Set D standardised coefficients (fitted on all labelled items, C = 0.01)

| feature | coef_high | coef_ge_medium |
|---|---|---|
| pron2_rate | 0.206 | 0.098 |
| para_len_sd | 0.199 | 0.058 |
| log10_n_words | 0.187 | 0.188 |
| n_paragraphs_log | 0.172 | 0.120 |
| images_pk | 0.144 | 0.032 |
| para_len_mean | 0.112 | 0.012 |
| blockquotes_pk | 0.087 | 0.060 |
| hedge_rate | 0.084 | 0.173 |
| mattr50 | -0.078 | -0.025 |
| quote_rate | -0.064 | -0.167 |
| lists_pk | 0.063 | 0.037 |
| ttr1000 | 0.062 | -0.097 |
| pron1_rate | 0.058 | -0.118 |
| question_rate | -0.043 | -0.037 |
| syllables_per_word | 0.036 | -0.045 |
| exclamation_rate | 0.033 | -0.060 |
| headings_pk | 0.022 | 0.065 |
| links_pk | 0.021 | 0.066 |
| long_word_share | 0.014 | -0.093 |
| sent_len_mean | 0.013 | -0.030 |
| word_len_mean | -0.011 | -0.116 |
| readability_raw | 0.010 | 0.044 |
| sent_len_sd | 0.008 | 0.070 |
| list_items_pk | 0.007 | 0.062 |
| long_sentence_share | -0.007 | -0.014 |
| readability | -0.006 | 0.003 |
| number_rate | 0.004 | -0.080 |
