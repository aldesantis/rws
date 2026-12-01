"""Steps 3 and 4: train and compare feature sets, then check the known confounds.

Run with `uv run python evaluate.py`. Reads data/items.parquet, data/archive_unread.parquet
and features/*.parquet (see common.py for the contract). Writes:
  results/eval_tables.md      human-readable tables
  results/eval_results.json   the same numbers, machine-readable
  features/oof_<row>.parquet  out-of-fold scores per row (id, scheme, fold, score)

Model (as in PLAN.md): two logistic regressions with class_weight="balanced", one for
P(label >= medium) and one for P(label == high); the score is their sum. Every transformation
(metadata vocabulary, scaling, PCA, imputation) is fitted inside the training fold only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import common

SEED = common.SEED
META_COLS = ["site_name", "author", "word_count", "category", "source"]
BAND_EDGES = [300, 800, 1500, 3000, 6000]
BAND_NAMES = ["<300", "300-800", "800-1500", "1500-3000", "3000-6000", ">6000"]
EMB_FILES = {"B": "B_content", "Csd": "C_styledistance", "Cweg": "C_wegmann"}
C_GRID = [0.01, 0.1, 1.0]
PCA_GRID = [32, 64]
METRICS = ["auc_high", "auc_low", "spearman", "topq_high", "botq_low"]
METRIC_LABELS = {
    "auc_high": "AUC high",
    "auc_low": "AUC low",
    "spearman": "Spearman",
    "topq_high": "High in top Q",
    "botq_low": "Low in bottom Q",
}
N_JOBS = 14
# Set-D columns that directly encode length; dropped in the "Dn" (D without length) variant.
LENGTH_D_COLS = {"log10_n_words", "n_paragraphs_log", "n_words", "log_n_words", "word_count"}


# --------------------------------------------------------------------------- transformers


def word_band(wc) -> str | None:
    if wc is None or (isinstance(wc, float) and math.isnan(wc)):
        return None
    for edge, name in zip(BAND_EDGES, BAND_NAMES):
        if wc < edge:
            return name
    return BAND_NAMES[-1]


class MetaTokens(BaseEstimator, TransformerMixin):
    """Binary tokens for site, author, word band, category and source; vocabulary = tokens
    seen at least `min_count` times in the training fold (the PLAN.md baseline)."""

    def __init__(self, min_count: int = 3):
        self.min_count = min_count

    @staticmethod
    def _tokens(df: pd.DataFrame) -> list[list[str]]:
        out = []
        for site, author, wc, cat, src in df[[f"meta__{c}" for c in META_COLS]].itertuples(index=False):
            toks = []
            for prefix, v in (("site", site), ("author", author), ("cat", cat), ("src", src)):
                if isinstance(v, str) and v.strip():
                    toks.append(f"{prefix}={v.strip().lower()}")
            band = word_band(wc)
            if band:
                toks.append(f"band={band}")
            out.append(toks)
        return out

    def fit(self, X, y=None):
        counts = Counter(t for toks in self._tokens(X) for t in toks)
        self.vocab_ = {t: i for i, t in enumerate(sorted(t for t, n in counts.items() if n >= self.min_count))}
        return self

    def transform(self, X):
        rows, cols = [], []
        for r, toks in enumerate(self._tokens(X)):
            for t in toks:
                j = self.vocab_.get(t)
                if j is not None:
                    rows.append(r)
                    cols.append(j)
        m = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(X), max(len(self.vocab_), 1)))
        return m.toarray()

    def get_feature_names_out(self, input_features=None):
        names = sorted(self.vocab_, key=self.vocab_.get)
        return np.array(names or ["<empty>"], dtype=object)


def make_preprocessor(blocks: tuple[str, ...], cols: dict[str, list[str]], pca_k: int | None) -> ColumnTransformer:
    parts = []
    for b in blocks:
        if b == "A":
            parts.append(("A", MetaTokens(3), cols["A"]))
        elif b in EMB_FILES:
            k = min(pca_k or 32, len(cols[b]))
            parts.append((b, Pipeline([("sc", StandardScaler()), ("pca", PCA(k, whiten=True, random_state=SEED))]), cols[b]))
        elif b in ("D", "Dn"):
            parts.append((b, Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), cols[b]))
        elif b == "L":
            parts.append(("L", Pipeline([("imp", SimpleImputer(strategy="median")), ("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler())]), cols["L"]))
        else:
            raise ValueError(b)
    return ColumnTransformer(parts, sparse_threshold=0.0, verbose_feature_names_out=True)


class TwoThreshold(BaseEstimator):
    """P(>= medium) + P(high) from two binary models sharing one preprocessor."""

    def __init__(self, blocks=("A",), cols=None, C=1.0, pca_k=None, model="lr"):
        self.blocks = blocks
        self.cols = cols
        self.C = C
        self.pca_k = pca_k
        self.model = model

    def _clf(self):
        if self.model == "lr":
            return LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000)
        return HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=20,
            l2_regularization=1.0, class_weight="balanced", early_stopping=False, random_state=SEED,
        )

    def fit(self, X, y):
        y = np.asarray(y)
        self.pre_ = make_preprocessor(self.blocks, self.cols, self.pca_k).fit(X)
        Z = self.pre_.transform(X)
        self.m_med_ = self._clf().fit(Z, (y >= 1).astype(int))
        self.m_high_ = self._clf().fit(Z, (y == 2).astype(int))
        return self

    def score_items(self, X):
        Z = self.pre_.transform(X)
        return self.m_med_.predict_proba(Z)[:, 1] + self.m_high_.predict_proba(Z)[:, 1]


# --------------------------------------------------------------------------- metrics


def metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    out = {}
    hi, lo = (y == 2), (y == 0)
    out["auc_high"] = roc_auc_score(hi, s) if 0 < hi.sum() < len(y) else np.nan
    out["auc_low"] = roc_auc_score(lo, -s) if 0 < lo.sum() < len(y) else np.nan
    out["spearman"] = spearmanr(y, s).statistic if len(np.unique(y)) > 1 else np.nan
    q = max(1, int(round(len(y) * 0.25)))
    order = np.argsort(-s, kind="stable")
    # Share of the top quarter (by score) that is high; share of the bottom quarter that is low.
    out["topq_high"] = hi[order[:q]].mean()
    out["botq_low"] = lo[order[-q:]].mean()
    return {k: float(v) for k, v in out.items()}


def bootstrap(y, s, n=1000, seed=SEED) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    draws = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        draws.append(metrics(y[i], s[i]))
    df = pd.DataFrame(draws)
    return {m: [float(np.nanpercentile(df[m], 2.5)), float(np.nanpercentile(df[m], 97.5))] for m in METRICS}


# --------------------------------------------------------------------------- data


@dataclass
class Data:
    X: pd.DataFrame  # one row per item, prefixed feature columns
    cols: dict[str, list[str]]
    items: pd.DataFrame  # base frame aligned with X


def load_features(feat_dir: Path) -> tuple[dict[str, pd.DataFrame], dict[str, list[str]]]:
    frames, cols = {}, {}
    a = pd.read_parquet(feat_dir / "A_meta.parquet")
    frames["A"] = a
    for b, fname in EMB_FILES.items():
        f = pd.read_parquet(feat_dir / f"{fname}.parquet")
        ecols = [c for c in f.columns if re.fullmatch(r"e\d+", c)]
        f = f[["id"] + ecols]
        f = f.rename(columns={c: f"{b}__{c}" for c in ecols})
        frames[b] = f
        cols[b] = [f"{b}__{c}" for c in ecols]
    d = pd.read_parquet(feat_dir / "D_stats.parquet")
    dcols = [c for c in d.columns if c not in ("id", "short") and pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c])]
    d = d[["id"] + dcols].rename(columns={c: f"D__{c}" for c in dcols})
    frames["D"] = d
    cols["D"] = [f"D__{c}" for c in dcols]
    cols["Dn"] = [c for c in cols["D"] if c[3:] not in LENGTH_D_COLS]
    cols["A"] = [f"meta__{c}" for c in META_COLS]
    cols["L"] = ["L__word_count"]
    return frames, cols


def build_X(base: pd.DataFrame, frames: dict[str, pd.DataFrame], cols: dict[str, list[str]], need: tuple[str, ...]) -> Data:
    """Merge features onto `base`; keep only rows that have every block in `need`."""
    df = base.copy().reset_index(drop=True)
    df["id"] = df["id"].astype(str)
    df = df.drop_duplicates("id").reset_index(drop=True)
    a = frames["A"].copy()
    a["id"] = a["id"].astype(str)
    meta = pd.DataFrame({"id": df["id"]})
    for c in META_COLS:
        src = a.set_index("id")[c] if c in a.columns else None
        fallback = df.set_index("id")[c] if c in df.columns else None
        v = src.reindex(meta["id"]).to_numpy() if src is not None else None
        if fallback is not None:
            fb = fallback.reindex(meta["id"]).to_numpy()
            v = fb if v is None else np.where(pd.isna(v), fb, v)
        meta[f"meta__{c}"] = v
    wc = pd.to_numeric(meta["meta__word_count"], errors="coerce")
    if "n_words" in df.columns:
        wc = wc.fillna(pd.to_numeric(df["n_words"], errors="coerce"))
    meta["meta__word_count"] = wc
    meta["L__word_count"] = wc
    X = meta
    present = {}
    for b in ["B", "Csd", "Cweg", "D"]:
        f = frames[b].copy()
        f["id"] = f["id"].astype(str)
        f = f.drop_duplicates("id")
        present[b] = X["id"].isin(f["id"])
        X = X.merge(f, on="id", how="left")
    keep = np.ones(len(X), dtype=bool)
    for b in need:
        if b in present:
            keep &= present[b].to_numpy()
        if b == "Dn" and "D" in present:
            keep &= present["D"].to_numpy()
    X = X[keep].reset_index(drop=True)
    base_aligned = df.set_index("id").loc[X["id"]].reset_index()
    return Data(X=X, cols=cols, items=base_aligned)


# --------------------------------------------------------------------------- rows & evaluation


@dataclass
class Row:
    name: str
    blocks: tuple[str, ...]
    model: str = "lr"
    grid: list[dict] = field(default_factory=list)
    train_mask: str | None = None  # "no_short" to train (and test) only on items with n_words >= 150

    def make(self, cols, params):
        return TwoThreshold(blocks=self.blocks, cols=cols, model=self.model, **params)


def default_grid(blocks, model="lr"):
    has_emb = any(b in EMB_FILES for b in blocks)
    if model != "lr":
        return [{"C": 1.0, "pca_k": 32}]
    if blocks == ("A",):
        return [{"C": 1.0, "pca_k": None}]
    if has_emb:
        return [{"C": c, "pca_k": k} for c in C_GRID for k in PCA_GRID]
    return [{"C": c, "pca_k": None} for c in C_GRID]


def tune_and_fit(row: Row, X, y, groups, cols, seed):
    """Pick params by inner 3-fold CV on the training fold (grouped by source when `groups`
    is given), scoring the mean of AUC-high and AUC-low; then refit on the whole fold."""
    if len(row.grid) == 1:
        params = row.grid[0]
    else:
        if groups is not None:
            inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(X, y, groups))
        else:
            inner = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(X, y))
        best, params = -np.inf, row.grid[0]
        for p in row.grid:
            vals = []
            for tr, te in inner:
                m = row.make(cols, p).fit(X.iloc[tr], y[tr])
                mt = metrics(y[te], m.score_items(X.iloc[te]))
                vals.append((mt["auc_high"] + mt["auc_low"]) / 2)
            v = float(np.nanmean(vals))
            if v > best:
                best, params = v, p
    model = row.make(cols, params).fit(X, y)
    return model, params


def _run_split(row, X, y, groups, cols, scheme, fold, tr, te, inner_groups):
    g = groups[tr] if inner_groups else None
    model, params = tune_and_fit(row, X.iloc[tr], y[tr], g, cols, SEED + fold)
    return scheme, fold, te, model.score_items(X.iloc[te]), params


def make_splits(data: Data):
    y = data.items["label"].to_numpy().astype(int)
    groups = common.source_key(data.items).to_numpy()
    splits = []
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=SEED)
    for i, (tr, te) in enumerate(rskf.split(data.X, y)):
        splits.append((f"cv_r{i // 5}", i % 5, tr, te, False))
    tr_mask, te_mask = common.time_split(data.items)
    splits.append(("time", 0, np.where(tr_mask)[0], np.where(te_mask)[0], False))
    for s in range(3):
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + s)
        for f, (tr, te) in enumerate(sgk.split(data.X, y, groups)):
            splits.append((f"lso_s{s}", f, tr, te, True))
    return y, groups, splits


def summarise(y, short, results):
    """results: list of (scheme, fold, te, scores, params). Returns metrics for all/no-short."""
    out = {}
    for subset in ["all", "no_short"]:
        per = {"cv": [], "lso": []}
        time_res = None
        for scheme, fold, te, s, _ in results:
            mask = np.ones(len(te), bool) if subset == "all" else ~short[te]
            yt, st = y[te][mask], s[mask]
            if scheme == "time":
                time_res = {"point": metrics(yt, st), "ci95": bootstrap(yt, st), "n_test": int(len(yt))}
            else:
                per[scheme.split("_")[0]].append(metrics(yt, st))
        res = {"time": time_res}
        for k, lst in per.items():
            df = pd.DataFrame(lst)
            res[k] = {m: {"mean": float(df[m].mean()), "sd": float(df[m].std(ddof=1))} for m in METRICS}
            res[k]["n_folds"] = len(lst)
        out[subset] = res
    return out


def oof_frame(ids, results) -> pd.DataFrame:
    parts = [pd.DataFrame({"id": ids[te], "scheme": scheme, "fold": fold, "score": s}) for scheme, fold, te, s, _ in results]
    return pd.concat(parts, ignore_index=True)


def selection_score(summary) -> float:
    """Mean of eval-2 (time holdout) and eval-3 (leave-source-out) AUCs, on all items."""
    t = summary["all"]["time"]["point"]
    l = summary["all"]["lso"]
    return float(np.mean([t["auc_high"], t["auc_low"], l["auc_high"]["mean"], l["auc_low"]["mean"]]))


def evaluate_row(row: Row, data: Data, n_jobs=N_JOBS):
    t0 = time.time()
    if row.train_mask == "no_short":
        keep = ~data.items["short"].to_numpy().astype(bool)
        data = Data(X=data.X[keep].reset_index(drop=True), cols=data.cols, items=data.items[keep].reset_index(drop=True))
    y, groups, splits = make_splits(data)
    if not row.grid:
        row.grid = default_grid(row.blocks, row.model)
    results = Parallel(n_jobs=n_jobs)(
        delayed(_run_split)(row, data.X, y, groups, data.cols, sc, f, tr, te, ig) for sc, f, tr, te, ig in splits
    )
    short = data.items["short"].to_numpy().astype(bool)
    summary = summarise(y, short, results)
    chosen = Counter(json.dumps(p, sort_keys=True) for *_, p in results)
    summary["chosen_params"] = {k: v for k, v in chosen.most_common()}
    summary["selection_score"] = selection_score(summary)
    summary["n_items"] = int(len(y))
    summary["seconds"] = round(time.time() - t0, 1)
    oof = oof_frame(data.items["id"].to_numpy(), results)
    print(f"  {row.name:<22} sel={summary['selection_score']:.3f}  cv AUC-h={summary['all']['cv']['auc_high']['mean']:.3f} "
          f"AUC-l={summary['all']['cv']['auc_low']['mean']:.3f} rho={summary['all']['cv']['spearman']['mean']:.3f}  "
          f"({summary['seconds']}s)", flush=True)
    return summary, oof


def oof_mean(oof: pd.DataFrame, prefix: str) -> pd.Series:
    return oof[oof["scheme"].str.startswith(prefix)].groupby("id")["score"].mean()


# --------------------------------------------------------------------------- formatting


def fmt_cv(r, m):
    v = r[m]
    pct = m in ("topq_high", "botq_low")
    if pct:
        return f"{100 * v['mean']:.0f}% ± {100 * v['sd']:.0f}"
    return f"{v['mean']:.3f} ± {v['sd']:.3f}"


def fmt_time(r, m):
    p, (lo, hi) = r["point"][m], r["ci95"][m]
    if m in ("topq_high", "botq_low"):
        return f"{100 * p:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"
    return f"{p:.3f} [{lo:.2f}, {hi:.2f}]"


def ablation_tables(all_res: dict, order: list[str]) -> str:
    lines = []
    for subset, title in [("all", "All items"), ("no_short", "Excluding short items (n_words < 150) from test sets")]:
        for ev, evtitle, f in [
            ("cv", "Eval 1: repeated stratified 5-fold x 4 (mean ± sd across 20 folds)", fmt_cv),
            ("time", "Eval 2: newest quarter by archive date (stand-in for tag date; point [bootstrap 95% CI])", fmt_time),
            ("lso", "Eval 3: leave-source-out, StratifiedGroupKFold 5 folds x 3 seeds (mean ± sd across 15 folds)", fmt_cv),
        ]:
            lines.append(f"\n### {evtitle} — {title}\n")
            lines.append("| Row | " + " | ".join(METRIC_LABELS[m] for m in METRICS) + " |")
            lines.append("|---|" + "---|" * len(METRICS))
            for name in order:
                r = all_res[name][subset][ev]
                lines.append(f"| {name} | " + " | ".join(f(r, m) for m in METRICS) + " |")
    return "\n".join(lines)


def md_table(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def subset_metrics(y, s, groups_series: pd.Series, labels: list) -> pd.DataFrame:
    rows = []
    for g in labels:
        mask = (groups_series == g).to_numpy()
        yt, st = y[mask], s[mask]
        r = {"group": g, "n": int(mask.sum()), "n_high": int((yt == 2).sum()), "n_low": int((yt == 0).sum())}
        if mask.sum() >= 10:
            r.update(metrics(yt, st))
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=common.DATA)
    ap.add_argument("--features", type=Path, default=common.FEATURES)
    ap.add_argument("--results", type=Path, default=common.ROOT / "results")
    ap.add_argument("--n-jobs", type=int, default=N_JOBS)
    args = ap.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    nj = args.n_jobs

    items = pd.read_parquet(args.data / "items.parquet")
    items = items[items["label"].notna()].copy()
    items["label"] = items["label"].astype(int)
    if "short" not in items.columns:
        items["short"] = items["n_words"] < 150
    items["short"] = items["short"].fillna(True).astype(bool)
    frames, cols = load_features(args.features)
    data = build_X(items, frames, cols, need=("B", "Csd", "Cweg", "D"))
    n_dropped = len(items) - len(data.items)
    print(f"Labelled items: {len(items)}; with all feature blocks: {len(data.items)} (dropped {n_dropped})")
    y_all = data.items["label"].to_numpy()
    info = {
        "n_items": int(len(data.items)),
        "n_dropped_missing_features": int(n_dropped),
        "label_counts": {int(k): int(v) for k, v in pd.Series(y_all).value_counts().sort_index().items()},
        "n_short": int(data.items["short"].sum()),
        "dims": {b: len(cols[b]) for b in ["B", "Csd", "Cweg", "D"]},
        "D_columns": [c[3:] for c in cols["D"]],
    }

    all_res: dict[str, dict] = {}
    oofs: dict[str, pd.DataFrame] = {}
    rowdefs: dict[str, Row] = {}

    def run(row: Row):
        rowdefs[row.name] = row
        s, o = evaluate_row(row, data, nj)
        all_res[row.name] = s
        oofs[row.name] = o
        safe = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9]+", "_", row.name.replace("'", "p"))).strip("_")
        o.to_parquet(args.features / f"oof_{safe}.parquet", index=False)

    print("Single sets:")
    for r in [Row("A", ("A",)), Row("B", ("B",)), Row("C (styledistance)", ("Csd",)), Row("C' (wegmann)", ("Cweg",)), Row("D", ("D",))]:
        run(r)
    sd, wg = all_res["C (styledistance)"]["selection_score"], all_res["C' (wegmann)"]["selection_score"]
    C = "Csd" if sd >= wg else "Cweg"
    c_name = "styledistance" if C == "Csd" else "wegmann"
    print(f"Style model for combinations: {c_name} (selection score {sd:.3f} vs {wg:.3f})")

    print("Combinations:")
    combos = [
        Row("B+C", ("B", C)),
        Row("B+C+D", ("B", C, "D")),
        Row("A+B+C+D", ("A", "B", C, "D")),
        Row("A+B", ("A", "B")),
        Row("A+D", ("A", "D")),
        Row("L (log word count)", ("L",)),
        Row("B+C+D+L", ("B", C, "D", "L")),
        Row("D (no length cols)", ("Dn",)),
        Row("B+C+D (no length cols)", ("B", C, "Dn")),
    ]
    for r in combos:
        run(r)

    lr_rows = [n for n in all_res]
    best = max(lr_rows, key=lambda n: all_res[n]["selection_score"])
    best_row = rowdefs[best]
    print(f"Best linear row: {best} ({all_res[best]['selection_score']:.3f})")

    print("Non-linear check and short-item retrain:")
    gbm = Row(f"GBM [{best}]", best_row.blocks, model="hgb")
    run(gbm)
    run(Row(f"{best} (trained w/o short)", best_row.blocks, train_mask="no_short"))

    candidates = [n for n in all_res if "w/o short" not in n]
    overall_best = max(candidates, key=lambda n: all_res[n]["selection_score"])
    ob_row = rowdefs[overall_best]
    print(f"Best overall (by eval-2/eval-3 AUCs): {overall_best}")

    # ------------------------------------------------------------------ step 4 confounds
    conf = {}
    ids = data.items["id"].to_numpy()
    idx = pd.Index(ids)
    ob_oof = oofs[overall_best]
    s_cv = oof_mean(ob_oof, "cv").reindex(idx).to_numpy()
    s_lso = oof_mean(ob_oof, "lso").reindex(idx).to_numpy()
    nw = pd.to_numeric(data.items["n_words"], errors="coerce").fillna(data.X["meta__word_count"])
    band = pd.Series(np.where(nw < 800, "<800", np.where(nw <= 3000, "800-3000", ">3000")))
    bands = ["<800", "800-3000", ">3000"]
    len_cv = subset_metrics(y_all, s_cv, band, bands)
    len_lso = subset_metrics(y_all, s_lso, band, bands)
    conf["length_bands_cv_oof"] = len_cv.to_dict("records")
    conf["length_bands_lso_oof"] = len_lso.to_dict("records")

    lang = data.items["lang"].fillna("unknown").astype(str) if "lang" in data.items else pd.Series(["unknown"] * len(ids))
    langs = [l for l in ["en", "it"] if (lang == l).any()]
    lang_counts = lang.value_counts().to_dict()
    lang_cv = subset_metrics(y_all, s_cv, lang, langs)
    lang_lso = subset_metrics(y_all, s_lso, lang, langs)
    conf["language_counts"] = {str(k): int(v) for k, v in lang_counts.items()}
    conf["language_cv_oof"] = lang_cv.to_dict("records")
    conf["language_lso_oof"] = lang_lso.to_dict("records")

    quart = pd.qcut(pd.Series(s_cv).rank(method="first"), 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
    lv = pd.DataFrame({"quartile": quart, "has_highlight": data.items["has_highlight"].astype(float).to_numpy(),
                       "is_favorite": data.items["is_favorite"].astype(float).to_numpy(), "label": y_all})
    lv_tab = lv.groupby("quartile", observed=True).agg(
        n=("label", "size"), has_highlight=("has_highlight", "mean"), is_favorite=("is_favorite", "mean"),
        share_high=("label", lambda v: (v == 2).mean()), share_low=("label", lambda v: (v == 0).mean())).reset_index()
    conf["label_validation_cv_oof"] = lv_tab.to_dict("records")
    hh = data.items["has_highlight"].astype(int).to_numpy()
    conf["auc_has_highlight_cv_oof"] = float(roc_auc_score(hh, s_cv)) if 0 < hh.sum() < len(hh) else None

    # Selection bias: fit on all labelled, score archive_unread.
    sel = {}
    arch_path = args.data / "archive_unread.parquet"
    if arch_path.exists():
        arch = pd.read_parquet(arch_path)
        arch_full = build_X(arch, frames, cols, need=tuple(b for b in ob_row.blocks if b in ("B", "Csd", "Cweg", "D", "Dn")))
        sel["n_archive_unread"] = int(len(arch))
        sel["n_scored"] = int(len(arch_full.X))
        sel["coverage"] = float(len(arch_full.X) / max(len(arch), 1))
        if len(arch_full.X):
            final, fparams = tune_and_fit(ob_row, data.X, y_all, None, cols, SEED)
            s_arch = final.score_items(arch_full.X)
            s_lab_in = final.score_items(data.X)
            qs = [0.1, 0.25, 0.5, 0.75, 0.9]
            med = float(np.median(s_cv))

            def desc(s):
                return {"mean": float(np.mean(s)), **{f"q{int(q * 100)}": float(np.quantile(s, q)) for q in qs},
                        "share_above_labelled_oof_median": float((s > med).mean())}

            sel["params"] = fparams
            sel["archive_unread"] = desc(s_arch)
            # Within-category comparison: archive_unread is dominated by emails, unlike the labelled set.
            a_cat = arch_full.items["category"].fillna("unknown").astype(str).to_numpy()
            l_cat = data.items["category"].fillna("unknown").astype(str).to_numpy()
            by_cat = []
            for cat in sorted(set(a_cat) | set(l_cat), key=lambda c: -((a_cat == c).sum() + (l_cat == c).sum())):
                na, nl = int((a_cat == cat).sum()), int((l_cat == cat).sum())
                if na >= 5 and nl >= 5:
                    cmed = float(np.median(s_cv[l_cat == cat]))
                    da, dl = desc(s_arch[a_cat == cat]), desc(s_cv[l_cat == cat])
                    by_cat.append({"category": cat, "n_archive": na, "n_labelled": nl,
                                   "mean_archive": da["mean"], "mean_labelled_oof": dl["mean"],
                                   "median_archive": da["q50"], "median_labelled_oof": dl["q50"],
                                   "share_archive_above_cat_labelled_median": float((s_arch[a_cat == cat] > cmed).mean()),
                                   "share_archive_above_overall_labelled_median": da["share_above_labelled_oof_median"]})
                else:
                    by_cat.append({"category": cat, "n_archive": na, "n_labelled": nl})
            sel["by_category"] = by_cat
            sel["labelled_oof_cv"] = desc(s_cv)
            sel["labelled_in_sample"] = desc(s_lab_in)
            for k in [0, 1, 2]:
                sel[f"labelled_oof_label{k}"] = desc(s_cv[y_all == k])
            if "short" in arch_full.items:
                sel["archive_short_share"] = float(arch_full.items["short"].mean())
    conf["selection_bias"] = sel

    # Interpretability.
    interp = {}
    d_par = json.loads(next(iter(all_res["D"]["chosen_params"])))
    dm = rowdefs["D"].make(cols, d_par).fit(data.X, y_all)
    names = [n.split("__")[-1] for n in dm.pre_.get_feature_names_out()]
    coef = pd.DataFrame({"feature": names, "coef_high": dm.m_high_.coef_[0], "coef_ge_medium": dm.m_med_.coef_[0]})
    coef = coef.reindex(coef["coef_high"].abs().sort_values(ascending=False).index)
    interp["D_coefficients"] = {"C": d_par["C"], "table": coef.to_dict("records")}
    c_row = "C (styledistance)" if C == "Csd" else "C' (wegmann)"
    for rn in ["B", c_row]:
        s = oof_mean(oofs[rn], "cv").reindex(idx).to_numpy()
        df = pd.DataFrame({"title": data.items["title"].fillna("").str.slice(0, 90), "site": data.items["site_name"].fillna(""),
                           "label": y_all, "oof_score": s})
        df = df.sort_values("oof_score", ascending=False)
        interp[f"{rn}_top5"] = df.head(5).to_dict("records")
        interp[f"{rn}_bottom5"] = df.tail(5).to_dict("records")

    # ------------------------------------------------------------------ write
    order = list(all_res)
    out_json = {"info": info, "style_model_for_C": c_name, "best_linear": best, "best_overall": overall_best,
                "rows": all_res, "confounds": conf, "interpretability": interp}
    (args.results / "eval_results.json").write_text(json.dumps(out_json, indent=2, default=str))

    md = ["# Step 3 and 4 evaluation\n",
          f"Items: {info['n_items']} labelled with all feature blocks ({info['n_dropped_missing_features']} dropped for missing features); "
          f"labels {info['label_counts']} (0 low, 1 medium, 2 high); {info['n_short']} short (n_words < 150).",
          f"Embedding dims: {info['dims']}.\n",
          "Note on eval 2: label_at is not the scoring date (most score tags were rewritten on 2026-11-29), so it is last_moved_at "
          "(the move to the archive), falling back to last_opened_at then saved_at. Eval 2 is the newest quarter by archive date, a stand-in for tag date.\n",
          "Score = P(>= medium) + P(high) from two balanced logistic regressions. Metadata vocabulary, scaling, PCA (per embedding block, "
          "whitened) and imputation are fitted inside each training fold. Embedding rows tune C in {0.01, 0.1, 1} and PCA dims in {32, 64} "
          "by inner 3-fold CV on the training fold (grouped by source inside the leave-source-out eval), scoring mean(AUC-high, AUC-low). "
          "Row A is the PLAN.md baseline with C = 1 and no tuning.",
          "'High in top Q' = share of the top-scored quarter that is high (base rate ~24%); 'Low in bottom Q' = share of the bottom quarter "
          "that is low (base rate ~16%). Short-item tables use the same models, with short items removed from each test set.\n",
          f"**Style model used as C in combinations: {c_name}** (mean of eval-2 and eval-3 AUCs: styledistance {sd:.3f}, wegmann {wg:.3f}).",
          f"**Best linear row: {best}. Best overall: {overall_best}** (selection = mean of eval-2 AUC-high, AUC-low and eval-3 AUC-high, AUC-low).\n",
          "## Ablation\n", ablation_tables(all_res, order), "\n## Selection scores and chosen hyperparameters\n"]
    md.append("| Row | Selection score | Chosen params (count over 36 fits) |\n|---|---|---|")
    for n in order:
        cp = ", ".join(f"{k}: {v}" for k, v in all_res[n]["chosen_params"].items())
        md.append(f"| {n} | {all_res[n]['selection_score']:.3f} | {cp} |")
    md.append(f"\n## Step 4 confounds (model: {overall_best})\n")
    md.append("### Length bands (out-of-fold, CV averaged over 4 repeats)\n")
    md.append(md_table(len_cv))
    md.append("\n### Length bands (out-of-fold, leave-source-out averaged over 3 seeds)\n")
    md.append(md_table(len_lso))
    md.append("\nPartial check: compare rows 'L (log word count)', 'B+C+D+L', 'D (no length cols)' and 'B+C+D (no length cols)' with 'B+C+D' "
              f"in the ablation tables above. Length columns removed from D: {sorted(set(c[3:] for c in cols['D']) - set(c[3:] for c in cols['Dn']))}.\n")
    md.append("### Language (out-of-fold, CV)\n")
    md.append(f"Counts: {conf['language_counts']}. Italian n is tiny; treat the Italian row as descriptive only, no conclusions.\n")
    md.append(md_table(lang_cv))
    md.append("\n### Language (out-of-fold, leave-source-out)\n")
    md.append(md_table(lang_lso))
    md.append("\n### Label validation: engagement by predicted-score quartile (CV out-of-fold)\n")
    md.append(md_table(lv_tab))
    md.append(f"\nAUC of the out-of-fold score for has_highlight: {conf['auc_has_highlight_cv_oof']}\n")
    md.append("### Selection bias: archived-unread items scored by a model fitted on all labelled items\n")
    if sel.get("n_scored"):
        md.append(f"Scored {sel['n_scored']} of {sel['n_archive_unread']} archive_unread items ({100 * sel['coverage']:.0f}% have the needed features).\n")
        rows_ = [{"set": k, **v} for k, v in sel.items() if isinstance(v, dict) and "mean" in v]
        md.append(md_table(pd.DataFrame(rows_)))
        md.append("\nWithin category (archive_unread is mostly emails, unlike the labelled set; compare like with like):\n")
        md.append(md_table(pd.DataFrame(sel["by_category"])))
        md.append("\n'labelled_oof_cv' uses out-of-fold scores (the fair comparison); 'labelled_in_sample' is the same model scoring its own training data.")
    else:
        md.append(f"Not available: {sel}")
    md.append("\n## Interpretability\n")
    md.append(f"### Set D standardised coefficients (fitted on all labelled items, C = {d_par['C']})\n")
    md.append(md_table(coef))
    for rn in ["B", c_row]:
        for which in ["top5", "bottom5"]:
            md.append(f"\n### {rn}: {which} labelled articles by out-of-fold score\n")
            md.append(md_table(pd.DataFrame(interp[f"{rn}_{which}"])))
    (args.results / "eval_tables.md").write_text("\n".join(md) + "\n")
    print(f"Wrote {args.results / 'eval_tables.md'} and eval_results.json")


if __name__ == "__main__":
    main()
