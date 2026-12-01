"""Step 6 (combine and decide) and step 7 (Later-queue sanity check).

Run with `uv run python combine.py`. Optional: `--time-embeddings` re-times feature extraction on
20 labelled articles on this machine (writes results/embedding_timing.json; reused afterwards).

What it does:
  1. Stacking. Per-block base models (A metadata LR at C=1 as in the baseline; B content, C
     styledistance, D style stats, each with its own C and PCA tuned by inner CV; L log word count;
     plus the LLM block E = v1 rubric single run, features/E_llm_rubric.parquet, when it exists;
     E3 = v1 3-run mean, features/E_llm_best_avg.parquet, is evaluated alone). Inside every outer fold: each block is
     tuned on the outer-train part, inner 5-fold out-of-fold block scores are produced on it, and a
     logistic meta-model (two balanced LRs, P(>= medium) + P(high), on standardised block scores)
     is fitted on those. Blocks are then refitted on the whole outer-train part and the meta-model
     scores the outer test part. A cheap alternative, the equal-weight mean of block scores
     standardised with the inner-OOF mean/sd, is evaluated on the same splits.
     Same three evaluation schemes, metrics and splits as evaluate.py (functions imported).
  2. Chooses the recommended algorithm by the mean of time-holdout and leave-source-out AUCs,
     preferring the simpler model when the gap is under 0.01.
  3. Error analysis from the recommended model's out-of-fold scores (repeated-CV mean), with
     notes merged from results/error_notes.csv (id, note) when present.
  4. Fits the recommended model on all labelled items and scores data/later.parquet.

Writes results/combine_tables.md, results/combine_results.json, results/error_analysis.md,
results/later_ranking.md, results/later_scores.csv and features/oof_stack_*.parquet.
Nothing is sent to Readwise or to any API.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import common
import evaluate as ev

SEED = common.SEED
RESULTS = common.ROOT / "results"
# LLM block: the four 1-5 sub-scores plus p_high and p_low (ordinal and score are functions of these).
E_NUM_COLS = ["insight", "originality", "relevance", "writing", "p_high", "p_low"]
# E = v1 rubric, single run (no labelled examples in its prompt, so usable as a fixed feature in every scheme);
# E3 = the mean of v1's three runs. v2 / v3 put training-fold labels in the prompt and are left out of stacking.
E_FILES = {"E": "E_llm_rubric.parquet", "E3": "E_llm_best_avg.parquet"}
BLOCK_LABEL = {"A": "A", "B": "B", "Csd": "C", "D": "D", "L": "L", "E": "LLM", "E3": "LLM3"}
INNER_K = 5


# --------------------------------------------------------------------------- base models


_base_make_preprocessor = ev.make_preprocessor


def make_preprocessor(blocks, cols, pca_k):
    """evaluate.make_preprocessor plus the LLM blocks E / E3 (median-imputed with indicators, standardised)."""
    llm = [b for b in blocks if b in E_FILES]
    other = tuple(b for b in blocks if b not in E_FILES)
    parts = list(_base_make_preprocessor(other, cols, pca_k).transformers) if other else []
    for b in llm:
        parts.append((b, Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), cols[b]))
    return ColumnTransformer(parts, sparse_threshold=0.0, verbose_feature_names_out=True)


class LLMThreshold(ev.TwoThreshold):
    """evaluate.TwoThreshold with the preprocessor above (identical for blocks without LLM features)."""

    def fit(self, X, y):
        y = np.asarray(y)
        self.pre_ = make_preprocessor(self.blocks, self.cols, self.pca_k).fit(X)
        Z = self.pre_.transform(X)
        self.m_med_ = self._clf().fit(Z, (y >= 1).astype(int))
        self.m_high_ = self._clf().fit(Z, (y == 2).astype(int))
        return self


class BlockRow(ev.Row):
    def make(self, cols, params):
        cls = LLMThreshold if any(b in E_FILES for b in self.blocks) else ev.TwoThreshold
        return cls(blocks=self.blocks, cols=cols, model=self.model, **params)


def block_row(b: str) -> BlockRow:
    if b == "A":
        grid = [{"C": 1.0, "pca_k": None}]  # the PLAN.md baseline, untuned
    elif b in ("D", "L", "E", "E3"):
        grid = [{"C": c, "pca_k": None} for c in ev.C_GRID]
    else:
        grid = [{"C": c, "pca_k": k} for c in ev.C_GRID for k in ev.PCA_GRID]
    return BlockRow(BLOCK_LABEL[b], (b,), grid=grid)


def inner_splits(X, y, groups, seed):
    if groups is not None:
        return list(StratifiedGroupKFold(INNER_K, shuffle=True, random_state=seed).split(X, y, groups))
    return list(StratifiedKFold(INNER_K, shuffle=True, random_state=seed).split(X, y))


def fit_blocks(blocks, X, y, groups, cols, seed):
    """On one training set: tune each block, produce inner-OOF block scores, refit on all of it.
    Returns (fitted models, params, inner-OOF score matrix [n x n_blocks])."""
    models, params = {}, {}
    oof = np.zeros((len(y), len(blocks)))
    splits = inner_splits(X, y, groups, seed + 7)
    for j, b in enumerate(blocks):
        row = block_row(b)
        m, p = ev.tune_and_fit(row, X, y, groups, cols, seed)
        models[b], params[b] = m, p
        for tr, te in splits:
            oof[te, j] = row.make(cols, p).fit(X.iloc[tr], y[tr]).score_items(X.iloc[te])
    return models, params, oof


class MetaCombiner:
    """'stack': two balanced LRs on standardised block scores, score = P(>= med) + P(high).
    'avg': mean of block scores standardised with the inner-OOF mean and sd."""

    def __init__(self, kind: str):
        self.kind = kind

    def fit(self, S, y):
        self.sc_ = StandardScaler().fit(S)
        if self.kind == "stack":
            Z = self.sc_.transform(S)
            self.m_med_ = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(Z, (y >= 1).astype(int))
            self.m_high_ = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(Z, (y == 2).astype(int))
        return self

    def score(self, S):
        Z = self.sc_.transform(S)
        if self.kind == "avg":
            return Z.mean(axis=1)
        return self.m_med_.predict_proba(Z)[:, 1] + self.m_high_.predict_proba(Z)[:, 1]


class StackModel:
    """A fitted combination of per-block models (used for the final fit and for Later)."""

    def __init__(self, blocks, kind):
        self.blocks, self.kind = tuple(blocks), kind

    def fit(self, X, y, cols, groups=None, seed=SEED):
        self.models_, self.params_, oof = fit_blocks(self.blocks, X, y, groups, cols, seed)
        self.meta_ = MetaCombiner(self.kind).fit(oof, y)
        self.inner_oof_ = oof
        return self

    def block_scores(self, X):
        return np.column_stack([self.models_[b].score_items(X) for b in self.blocks])

    def score_items(self, X):
        return self.meta_.score(self.block_scores(X))


def combos_for(blocks_avail):
    """(row name, block subset, kind) for every combination evaluated."""
    base = [b for b in ["A", "B", "Csd", "D"] if b in blocks_avail]
    subsets = [("A+B+C+D", tuple(base)), ("B+C+D", tuple(b for b in base if b != "A")), ("A+B", ("A", "B")),
               ("B+L", ("B", "L"))]
    if "E" in blocks_avail:
        subsets += [("B+L+LLM", ("B", "L", "E")), ("A+B+C+D+LLM", tuple(base) + ("E",))]
    out = []
    for name, sub in subsets:
        for kind in ["stack", "avg"]:
            if len(sub) == 1 and kind == "avg":
                continue
            out.append((f"{'Stack' if kind == 'stack' else 'Avg'} [{name}]", sub, kind))
    return out


def run_outer_split(blocks, X, y, groups, cols, scheme, fold, tr, te, grouped, combos):
    g = groups[tr] if grouped else None
    seed = SEED + 100 * sum(map(ord, scheme)) + int(fold)
    models, params, oof = fit_blocks(blocks, X.iloc[tr], y[tr], g, cols, seed)
    S_te = np.column_stack([models[b].score_items(X.iloc[te]) for b in blocks])
    idx = {b: j for j, b in enumerate(blocks)}
    out = {}
    for name, sub, kind in combos:
        cols_ix = [idx[b] for b in sub]
        meta = MetaCombiner(kind).fit(oof[:, cols_ix], y[tr])
        info = {"params": {BLOCK_LABEL[b]: params[b] for b in sub}}
        if kind == "stack":
            info["coef_high"] = meta.m_high_.coef_[0].tolist()
            info["coef_med"] = meta.m_med_.coef_[0].tolist()
        out[name] = (meta.score(S_te[:, cols_ix]), info)
    block_te = {BLOCK_LABEL[b]: S_te[:, idx[b]] for b in blocks}
    return scheme, fold, te, out, block_te


# --------------------------------------------------------------------------- data


def load_data():
    items = common.load_items()
    items = items[items["label"].notna()].copy()
    items["label"] = items["label"].astype(int)
    items["short"] = items["short"].fillna(True).astype(bool)
    frames, cols = ev.load_features(common.FEATURES)
    data = ev.build_X(items, frames, cols, need=("B", "Csd", "D"))
    blocks = ["A", "B", "Csd", "D", "L"]
    for b, fname in E_FILES.items():
        e_path = common.FEATURES / fname
        if not e_path.exists():
            print(f"LLM block {b} not found ({fname} missing); running without it")
            continue
        e = pd.read_parquet(e_path)
        e["id"] = e["id"].astype(str)
        ecols = [c for c in E_NUM_COLS if c in e.columns]
        if "prompt_input" in e.columns:  # features made with the item's own label in the prompt: treat as missing
            e.loc[e["prompt_input"].astype(bool), ecols] = np.nan
        e = e[["id"] + ecols].rename(columns={c: f"{b}__{c}" for c in ecols})
        data.X = data.X.merge(e, on="id", how="left")
        cols[b] = [f"{b}__{c}" for c in ecols]
        if b == "E":
            blocks.append("E")
            if "reason" in pd.read_parquet(e_path, columns=None).columns:
                r = pd.read_parquet(e_path, columns=["id", "reason"])
                data.items = data.items.merge(r.rename(columns={"reason": "llm_reason"}).astype({"id": str}), on="id", how="left")
        print(f"LLM block {b} found: {fname}, {data.X[cols[b][0]].notna().sum()} of {len(data.X)} items with features")
    data.cols = cols
    return data, frames, cols, blocks


def later_X(frames, cols, labelled_ids):
    later = pd.read_parquet(common.DATA / "later.parquet")
    later = later[~later["id"].astype(str).isin(set(labelled_ids))]
    ld = ev.build_X(later, frames, cols, need=("B", "Csd", "D"))
    p = common.FEATURES / "E_llm_later.parquet"
    e = pd.read_parquet(p).astype({"id": str}) if p.exists() else None
    for b in [b for b in E_FILES if b in cols]:
        if e is not None:  # one v1 run on Later; used for both E and E3
            sub = e[["id"] + [c.split("__", 1)[1] for c in cols[b]]].rename(columns={c.split("__", 1)[1]: c for c in cols[b]})
            ld.X = ld.X.merge(sub, on="id", how="left")
        else:
            print(f"WARNING: LLM block {b} in use but features/E_llm_later.parquet missing; Later LLM features imputed")
            for c in cols[b]:
                ld.X[c] = np.nan
    if e is not None and "reason" in e.columns:
        ld.items = ld.items.merge(e[["id", "reason"]].rename(columns={"reason": "llm_reason"}), on="id", how="left")
        ld.items["llm_score"] = ld.items["id"].map(e.set_index("id")["p_high"] - e.set_index("id")["p_low"])
    return later, ld


# --------------------------------------------------------------------------- timing


def time_embeddings(n=20):
    """Re-time B, C (styledistance) and D extraction on n labelled non-short articles (model load excluded)."""
    import torch
    from sentence_transformers import SentenceTransformer

    import features as fx

    df = fx.load_all(common.DATA)
    df = df[(df["_split"] == "items") & (df["category"] == "article") & (~df["short"])]
    df = df.sample(n=n, random_state=SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    out = {"n_articles": n, "device": device, "mean_words": float(df["n_words"].mean()),
           "median_words": float(df["n_words"].median())}
    for name in ["B_content", "C_styledistance"]:
        spec = fx.SPECS[name]
        t0 = time.time()
        model = SentenceTransformer(spec.model_id, device=device)
        model.max_seq_length = min(model.max_seq_length, spec.max_tokens + (96 if spec.prepend_title else 8))
        if spec.model_id == "BAAI/bge-m3" and device == "mps":
            model.half()
        load_s = time.time() - t0
        rows = list(df.itertuples(index=False))
        warm = [fx.doc_chunks(r, spec, model.tokenizer)[0] for r in rows[:2]]
        model.encode([c for w in warm for c in w], batch_size=spec.batch_size, show_progress_bar=False)
        t0 = time.time()
        chunks = [c for r in rows for c in fx.doc_chunks(r, spec, model.tokenizer)[0]]
        model.encode(chunks, batch_size=spec.batch_size, normalize_embeddings=True, show_progress_bar=False)
        if device == "mps":
            torch.mps.synchronize()
        el = time.time() - t0
        out[name] = {"model": spec.model_id, "load_s": round(load_s, 1), "total_s": round(el, 2),
                     "per_article_s": round(el / n, 3), "chunks": len(chunks)}
        del model
    t0 = time.time()
    fx.build_D(df)
    out["D_stats"] = {"total_s": round(time.time() - t0, 2), "per_article_s": round((time.time() - t0) / n, 3)}
    (RESULTS / "embedding_timing.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------------- selection


def complexity(name: str) -> tuple:
    """Lower is simpler: LLM calls, then embedding models, then blocks (L, a single number already in
    the metadata, counts half), then combination type."""
    m = re.search(r"\[(.*)\]", name)
    blocks_s = m.group(1) if m else name
    blocks = [b for b in re.split(r"\+", blocks_s.split(" ")[0]) if b]
    n_emb = sum(b in ("B", "C") for b in blocks)
    n_llm = sum(b.startswith("LLM") for b in blocks)
    kind = 2 if name.startswith("Stack") else 1 if name.startswith("Avg") else 0
    return (n_llm, n_emb, len(blocks) - 0.5 * blocks.count("L"), kind)


def choose(sel: dict[str, float]) -> tuple[str, str]:
    best = max(sel, key=sel.get)
    close = [n for n in sel if sel[best] - sel[n] < 0.01]
    pick = min(close, key=lambda n: (complexity(n), -sel[n]))
    return pick, best


# --------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=ev.N_JOBS)
    ap.add_argument("--time-embeddings", action="store_true")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)

    if args.time_embeddings:
        time_embeddings()
        return

    data, frames, cols, blocks = load_data()
    y, groups, splits = ev.make_splits(data)
    short = data.items["short"].to_numpy().astype(bool)
    ids = data.items["id"].to_numpy()
    combos = combos_for(blocks)
    print(f"Stacking: blocks {blocks}, {len(splits)} outer splits, combos {[c[0] for c in combos]}", flush=True)
    t0 = time.time()
    outer = Parallel(n_jobs=args.n_jobs)(
        delayed(run_outer_split)(blocks, data.X, y, groups, data.cols, sc, f, tr, te, gr, combos)
        for sc, f, tr, te, gr in splits
    )
    print(f"  outer loop done in {time.time() - t0:.0f}s", flush=True)

    all_res, oofs, coefs = {}, {}, {}
    for name, sub, kind in combos:
        results = [(sc, f, te, out[name][0], out[name][1]["params"]) for sc, f, te, out, _ in outer]
        s = ev.summarise(y, short, results)
        s["selection_score"] = ev.selection_score(s)
        chosen = Counter(json.dumps(p, sort_keys=True) for *_, p in results)
        s["chosen_params"] = dict(chosen.most_common(5))
        all_res[name] = s
        oofs[name] = ev.oof_frame(ids, results)
        safe = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
        oofs[name].to_parquet(common.FEATURES / f"oof_{safe}.parquet", index=False)
        if kind == "stack":
            ch = np.array([o[3][name][1]["coef_high"] for o in outer])
            cm = np.array([o[3][name][1]["coef_med"] for o in outer])
            coefs[name] = {"blocks": [BLOCK_LABEL[b] for b in sub],
                           "coef_high_mean": ch.mean(0).tolist(), "coef_high_sd": ch.std(0).tolist(),
                           "coef_med_mean": cm.mean(0).tolist(), "coef_med_sd": cm.std(0).tolist()}
        print(f"  {name:<22} sel={s['selection_score']:.3f}  time AUC-h={s['all']['time']['point']['auc_high']:.3f} "
              f"AUC-l={s['all']['time']['point']['auc_low']:.3f}  lso AUC-h={s['all']['lso']['auc_high']['mean']:.3f} "
              f"AUC-l={s['all']['lso']['auc_low']['mean']:.3f}", flush=True)

    # Block-score correlations on the outer test sets (CV only), to show how much the blocks overlap.
    bs = pd.concat([pd.DataFrame({**bt, "id": ids[te]}) for sc, f, te, _, bt in outer if sc.startswith("cv")])
    block_corr = bs.groupby("id").mean().corr(method="spearman")

    # Comparison with evaluate.py rows.
    prev = json.loads((RESULTS / "eval_results.json").read_text())["rows"]
    ref_rows = ["A", "B", "B+C+D", "A+B+C+D", "A+B"]
    table_res = {n: prev[n] for n in ref_rows}
    # Two extra joint rows not in evaluate.py: content plus style statistics (no style embedding),
    # and content plus length alone, to see whether the style embedding or the style stats earn their cost.
    extra = {"B+D": ("B", "D"), "B+L": ("B", "L")}
    if "E" in data.cols:  # LLM rows: the judge's outputs alone (single run and 3-run mean), and joint with B+L
        extra.update({"LLM (v1)": ("E",), "LLM (v1, 3-run avg)": ("E3",), "B+L+LLM": ("B", "L", "E")})
    print("Extra joint rows (evaluate.py model, same splits):")
    for n, bl in extra.items():
        s_, o_ = ev.evaluate_row(BlockRow(n, bl, grid=ev.default_grid(bl)), data, args.n_jobs)
        table_res[n] = s_
        oofs[n] = o_
        safe = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9]+", "_", n)).strip("_")
        o_.to_parquet(common.FEATURES / f"oof_{safe}.parquet", index=False)
    raw_rows = []
    if "E" in data.cols:  # untrained reference: the judge's own p_high - p_low, scored on the same test sets
        raw = (data.X["E__p_high"] - data.X["E__p_low"]).to_numpy()
        n = "LLM raw p_high-p_low (v1)"
        results = [(sc, f, te, raw[te], {}) for sc, f, tr, te, gr in splits]
        s_ = ev.summarise(y, short, results)
        s_["selection_score"] = ev.selection_score(s_)
        table_res[n], oofs[n] = s_, ev.oof_frame(ids, results)
        raw_rows.append(n)
        print(f"  {n:<22} sel={s_['selection_score']:.3f}")
    table_res.update(all_res)
    order = ref_rows + list(extra) + raw_rows + list(all_res)
    sel = {n: table_res[n]["selection_score"] for n in order}
    pick, best = choose(sel)
    print(f"Best by selection score: {best} ({sel[best]:.3f}); recommended (simpler within 0.01): {pick} ({sel[pick]:.3f})")

    # ------------------------------------------------------------------ recommended model: OOF + final fit
    def rec_blocks(name):
        if name in all_res:
            return next(sub for n, sub, k in combos if n == name)
        if name in extra:
            return extra[name]
        return {"A": ("A",), "B": ("B",), "B+C+D": ("B", "Csd", "D"), "A+B+C+D": ("A", "B", "Csd", "D"), "A+B": ("A", "B")}[name]

    if pick in oofs:
        rec_oof = oofs[pick]
    else:
        safe = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9]+", "_", pick)).strip("_")
        rec_oof = pd.read_parquet(common.FEATURES / f"oof_{safe}.parquet")
    idx = pd.Index(ids)
    s_cv = ev.oof_mean(rec_oof, "cv").reindex(idx).to_numpy()
    s_lso = ev.oof_mean(rec_oof, "lso").reindex(idx).to_numpy()

    nw = pd.to_numeric(data.items["n_words"], errors="coerce").fillna(0)
    band = pd.Series(np.where(nw < 800, "<800", np.where(nw <= 3000, "800-3000", ">3000")))
    len_tabs = {k: ev.subset_metrics(y, v, band, ["<800", "800-3000", ">3000"]) for k, v in [("cv", s_cv), ("lso", s_lso)]}

    rb = rec_blocks(pick)
    if pick in all_res:
        kind = "stack" if pick.startswith("Stack") else "avg"
        final = StackModel(rb, kind).fit(data.X, y, data.cols)
        final_params = {BLOCK_LABEL[b]: final.params_[b] for b in rb}
        final_meta = {}
        if kind == "stack":
            final_meta = {"blocks": [BLOCK_LABEL[b] for b in rb], "scaler_mean": final.meta_.sc_.mean_.tolist(),
                          "scaler_sd": final.meta_.sc_.scale_.tolist(),
                          "coef_high": final.meta_.m_high_.coef_[0].tolist(), "intercept_high": float(final.meta_.m_high_.intercept_[0]),
                          "coef_med": final.meta_.m_med_.coef_[0].tolist(), "intercept_med": float(final.meta_.m_med_.intercept_[0])}
        else:
            final_meta = {"blocks": [BLOCK_LABEL[b] for b in rb], "scaler_mean": final.meta_.sc_.mean_.tolist(),
                          "scaler_sd": final.meta_.sc_.scale_.tolist()}
    elif pick in raw_rows:
        raise SystemExit("the untrained LLM score won; scoring it needs no fit (use p_high - p_low directly)")
    else:
        row = BlockRow(pick, rb, grid=ev.default_grid(rb))
        final, p = ev.tune_and_fit(row, data.X, y, None, data.cols, SEED)
        final_params, final_meta = p, {}
    s_in = final.score_items(data.X)

    # ------------------------------------------------------------------ error analysis
    notes = {}
    npath = RESULTS / "error_notes.csv"
    if npath.exists():
        nd = pd.read_csv(npath, dtype=str)
        notes = dict(zip(nd["id"], nd["note"].fillna("")))
    it = data.items
    ea = pd.DataFrame({"id": ids, "title": it["title"].fillna("").str.slice(0, 80), "site": it["site_name"].fillna(""),
                       "words": pd.to_numeric(it["n_words"], errors="coerce").fillna(0).astype(int).to_numpy(),
                       "category": it["category"].fillna(""), "label": y, "score_cv": s_cv, "score_lso": s_lso,
                       "pct_cv": pd.Series(s_cv).rank(pct=True).to_numpy()})
    ea["note"] = [notes.get(i, "") for i in ea["id"]]
    has_llm = "E" in data.cols
    if has_llm:
        llm_raw = (data.X["E__p_high"] - data.X["E__p_low"]).to_numpy()
        ea["llm_pct"] = pd.Series(llm_raw).rank(pct=True).to_numpy()
        ea["llm_reason"] = it["llm_reason"].fillna("").to_numpy() if "llm_reason" in it else ""
    fp = ea[ea["label"] == 0].sort_values("score_cv", ascending=False).head(20)
    fn = ea[ea["label"] == 2].sort_values("score_cv", ascending=True).head(20)
    fp.assign(kind="pred_high_label_low").to_csv(RESULTS / "error_cases.csv", index=False)
    fn.assign(kind="label_high_pred_low").to_csv(RESULTS / "error_cases.csv", index=False, mode="a", header=False)

    def ea_table(df, cols_=None):
        cols_ = cols_ or (["title", "site", "words", "category", "score_cv", "pct_cv"] + (["llm_pct"] if has_llm else []) + ["note"])
        d = df[cols_].copy()
        for c in ("pct_cv", "llm_pct"):
            if c in d:
                d[c] = (100 * d[c]).round().astype(int).astype(str) + "%"
        if "llm_reason" in d:
            d["llm_reason"] = d["llm_reason"].str.replace("|", "/", regex=False).str.replace("\n", " ", regex=False)
        d["title"] = d["title"].str.replace("|", "/", regex=False)
        d["site"] = d["site"].str.replace("|", "/", regex=False)
        return ev.md_table(d)

    ea_md = ["# Error analysis\n",
             f"Model: **{pick}**. Scores are out-of-fold, the mean over the 4 repeats of 5-fold CV (scale 0-2 for "
             "two-threshold scores; z-score scale for averages). 'pct' is the item's percentile among all 997 OOF scores. "
             "Notes come from reading the first ~300 words of each text (results/error_notes.csv).\n",
             ("'llm_pct' is the percentile of the LLM judge's own p_high - p_low (v1, single run) among the 997 items: "
              "low for a predicted-high/labelled-low item means the LLM got it right.\n" if has_llm else ""),
             "## Predicted high, labelled low (20 worst)\n", ea_table(fp),
             "\n## Labelled high, predicted low (20 worst)\n", ea_table(fn)]
    llm_fix = {}
    if has_llm:
        # How the LLM sees the misses of the no-API model B+L (the 'derivative / promotional on-topic' pattern).
        bl = ev.oof_mean(oofs["B+L"], "cv").reindex(idx).to_numpy()
        eb = ea.assign(score_bl=bl, pct_bl=pd.Series(bl).rank(pct=True).to_numpy())
        bfp = eb[eb["label"] == 0].sort_values("score_bl", ascending=False).head(20)
        bfn = eb[eb["label"] == 2].sort_values("score_bl", ascending=True).head(20)
        rec_pct = pd.Series(s_cv).rank(pct=True).to_numpy()
        eb["pct_rec"] = rec_pct
        for nm, d_ in [("bl_pred_high_label_low", bfp), ("bl_label_high_pred_low", bfn)]:
            d_ = eb.loc[d_.index]
            llm_fix[nm] = {"n": len(d_), "llm_pct_median": float(d_["llm_pct"].median()),
                           "llm_below_median": int((d_["llm_pct"] < 0.5).sum()), "llm_above_median": int((d_["llm_pct"] > 0.5).sum()),
                           "bl_pct_median": float(d_["pct_bl"].median()), "rec_pct_median": float(d_["pct_rec"].median())}
        cols_b = ["title", "site", "words", "pct_bl", "llm_pct", "note", "llm_reason"]
        tb = lambda d_: ea_table(eb.loc[d_.index].assign(pct_cv=eb.loc[d_.index, "pct_bl"]), ["title", "site", "words", "pct_cv", "llm_pct", "note", "llm_reason"])
        ea_md += ["\n## The LLM's view of B+L's worst misses\n",
                  "B+L (the no-API model) out-of-fold percentile ('pct_cv' here) against the LLM's own percentile, with its one-sentence reason.\n",
                  f"Summary: `{json.dumps(llm_fix)}`\n",
                  "### B+L: predicted high, labelled low\n", tb(bfp), "\n### B+L: labelled high, predicted low\n", tb(bfn)]
    (RESULTS / "error_analysis.md").write_text("\n".join(ea_md) + "\n")

    # ------------------------------------------------------------------ medium items (all 4 CV repeats)
    def medium_analysis(oof):
        from sklearn.metrics import cohen_kappa_score, roc_auc_score
        cms, accs, kappas, aucs, meds = [], [], [], [], []
        nl, nh, n = int((y == 0).sum()), int((y == 2).sum()), len(y)
        for r in sorted(oof["scheme"].unique()):
            if not r.startswith("cv_r"):
                continue
            sc = oof[oof["scheme"] == r].set_index("id")["score"].reindex(idx).to_numpy()
            rk = pd.Series(sc).rank(method="first").to_numpy()
            pr = np.where(rk <= nl, 0, np.where(rk > n - nh, 2, 1))  # base-rate-matched cut-offs
            cms.append(pd.crosstab(pd.Categorical(y, [0, 1, 2]), pd.Categorical(pr, [0, 1, 2]), dropna=False).to_numpy())
            accs.append(float((pr == y).mean()))
            kappas.append(float(cohen_kappa_score(y, pr, weights="linear")))
            aucs.append(float(roc_auc_score(y == 1, -np.abs(sc - np.median(sc)))))
            meds.append([float(np.median(sc[y == k])) for k in range(3)])
        cm = np.mean(cms, axis=0)
        return {"n_repeats": len(cms), "median_score_by_label": np.mean(meds, axis=0).round(3).tolist(),
                "confusion_mean": cm.round(1).tolist(), "accuracy": float(np.mean(accs)), "accuracy_sd": float(np.std(accs)),
                "always_medium": float((y == 1).mean()), "kappa_linear": float(np.mean(kappas)), "kappa_sd": float(np.std(kappas)),
                "medium_recall": float(cm[1, 1] / cm[1].sum()), "medium_precision": float(cm[1, 1] / cm[:, 1].sum()),
                "auc_medium_vs_extremes": float(np.mean(aucs)), "low_high_swaps": float(cm[0, 2] + cm[2, 0])}

    medium = {pick: medium_analysis(rec_oof)}
    if pick != "B+L":
        medium["B+L"] = medium_analysis(oofs["B+L"])

    # ------------------------------------------------------------------ step 7: Later queue
    later_raw, ld = later_X(frames, cols, ids)
    n_later_labelled = int(pd.read_parquet(common.DATA / "later.parquet")["id"].astype(str).isin(set(ids)).sum())
    s_later = final.score_items(ld.X)
    B = data.X[data.cols["B"]].to_numpy()
    BL = ld.X[data.cols["B"]].to_numpy()
    B = B / np.linalg.norm(B, axis=1, keepdims=True)
    BL = BL / np.linalg.norm(BL, axis=1, keepdims=True)
    sim = BL @ B.T
    nn = np.argsort(-sim, axis=1)[:, :3]
    lab_name = {0: "low", 1: "med", 2: "high"}
    titles = it["title"].fillna("").str.slice(0, 60).str.replace("|", "/", regex=False).to_numpy()

    def nn_str(i):
        return "; ".join(f"{titles[j]} ({lab_name[y[j]]}, {sim[i, j]:.2f})" for j in nn[i])

    lt = ld.items
    lr = pd.DataFrame({"id": lt["id"].to_numpy(), "title": lt["title"].fillna("").to_numpy(),
                       "site": lt["site_name"].fillna("").to_numpy(),
                       "words": pd.to_numeric(lt["n_words"], errors="coerce").fillna(0).astype(int).to_numpy(),
                       "category": lt["category"].fillna("").to_numpy(), "score": s_later})
    lr["rank"] = lr["score"].rank(ascending=False, method="first").astype(int)
    lr["nearest_labelled"] = [nn_str(i) for i in range(len(lr))]
    if "llm_reason" in lt:
        lr["llm_reason"] = lt["llm_reason"].fillna("").to_numpy()
        lr["llm_score"] = lt["llm_score"].to_numpy()
    lr = lr.sort_values("rank")
    lr[["id", "title", "site", "score", "rank"]].to_csv(RESULTS / "later_scores.csv", index=False)

    hi_med_oof = float(np.median(s_cv[y == 2]))
    hi_med_in = float(np.median(s_in[y == 2]))
    lo_med_oof = float(np.median(s_cv[y == 0]))
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    dist = pd.DataFrame([
        {"set": "Later (fit on all labelled)", "n": len(s_later), "mean": s_later.mean(), **{f"q{int(q*100)}": np.quantile(s_later, q) for q in qs}},
        {"set": "Labelled, OOF (CV)", "n": len(s_cv), "mean": s_cv.mean(), **{f"q{int(q*100)}": np.quantile(s_cv, q) for q in qs}},
        {"set": "Labelled high, OOF", "n": int((y == 2).sum()), "mean": s_cv[y == 2].mean(), **{f"q{int(q*100)}": np.quantile(s_cv[y == 2], q) for q in qs}},
        {"set": "Labelled low, OOF", "n": int((y == 0).sum()), "mean": s_cv[y == 0].mean(), **{f"q{int(q*100)}": np.quantile(s_cv[y == 0], q) for q in qs}},
        {"set": "Labelled, in-sample", "n": len(s_in), "mean": s_in.mean(), **{f"q{int(q*100)}": np.quantile(s_in, q) for q in qs}},
    ])
    n_above_hi = int((s_later > hi_med_oof).sum())
    n_above_hi_in = int((s_later > hi_med_in).sum())
    n_below_lo = int((s_later < lo_med_oof).sum())
    by_cat = lr.groupby("category").agg(n=("score", "size"), mean_score=("score", "mean"),
                                        above_high_median=("score", lambda v: int((v > hi_med_oof).sum()))).sort_values("n", ascending=False).reset_index()
    words_above = int(lr.loc[lr["score"] > hi_med_oof, "words"].sum())

    def later_table(df):
        d = df[["rank", "title", "site", "words", "score"] + (["llm_score", "llm_reason"] if "llm_reason" in df else []) + ["nearest_labelled"]].copy()
        if "llm_reason" in d:
            d["llm_reason"] = d["llm_reason"].str.replace("|", "/", regex=False).str.replace("\n", " ", regex=False)
        d["title"] = d["title"].str.slice(0, 80).str.replace("|", "/", regex=False)
        d["site"] = d["site"].str.replace("|", "/", regex=False)
        return ev.md_table(d)

    lm = ["# Later queue ranking (step 7 sanity check)\n",
          f"Model: **{pick}**, fitted on all {len(y)} labelled items, scoring {len(lr)} Later items "
          f"({n_later_labelled} Later item(s) already labelled left out). Nothing was written to Readwise. Full ranking: results/later_scores.csv.\n",
          "Nearest labelled = the 3 labelled articles with the highest bge-m3 cosine similarity (label, cosine). "
          "llm_score / llm_reason = the LLM judge's p_high - p_low (in points, -100 to 100) and its one-sentence reason "
          "(v1 rubric, one run, features/E_llm_later.parquet).\n",
          "## Headline\n",
          f"- Later items scoring above the median OOF score of labelled-high items ({hi_med_oof:.3f}): **{n_above_hi} of {len(lr)}** "
          f"({100 * n_above_hi / len(lr):.0f}%), holding {words_above:,} words. Against the in-sample high median ({hi_med_in:.3f}): {n_above_hi_in}.",
          f"- Later items below the median OOF score of labelled-low items ({lo_med_oof:.3f}): {n_below_lo} ({100 * n_below_lo / len(lr):.0f}%).",
          "- For calibration: in the labelled set, by construction half the high items sit above that line, and so do "
          f"{100 * (s_cv > hi_med_oof).mean():.0f}% of all labelled items (OOF).\n",
          "## Score distribution\n", ev.md_table(dist), "\n### By category\n", ev.md_table(by_cat, floatfmt="{:.3f}"),
          "\n## Top 30\n", later_table(lr.head(30)), "\n## Bottom 30\n", later_table(lr.tail(30).iloc[::-1])]
    (RESULTS / "later_ranking.md").write_text("\n".join(lm) + "\n")

    # ------------------------------------------------------------------ tables + json
    timing = json.loads((RESULTS / "embedding_timing.json").read_text()) if (RESULTS / "embedding_timing.json").exists() else None
    md = ["# Step 6: stacking and the recommended model\n",
          "Eval 2 note: label_at is a stand-in (the archive date), because the score tags were rewritten on 2026-11-29; "
          "eval 2 is the newest quarter by archive date.\n",
          f"Blocks available: {[BLOCK_LABEL[b] for b in blocks]}" + (
              ". LLM = the v1 rubric judge, single run: insight, originality, relevance, writing (1-5), p_high, p_low; "
              "no labelled examples in its prompt, so it is a fixed feature valid in every scheme. Note for leave-source-out: "
              "the LLM saw the site name and may know the source, so its LSO numbers only guarantee that the downstream model "
              "never saw the source. v2 / v3 put training labels in their prompts and are left out (see data/llm/eval.md)"
              if "E" in blocks else " (no LLM block: step 5 not run)") + ".",
          "Stack = per-block two-threshold LRs (A at C = 1 untuned; B, C, D tuned on inner 3-fold CV: C in {0.01, 0.1, 1}, PCA in {32, 64}), "
          "inner 5-fold OOF block scores, then two balanced LRs (C = 1) on the standardised block scores; Avg = equal-weight mean of "
          "standardised block scores. Everything nested inside each outer fold; leave-source-out folds are grouped by source at every level. "
          "Rows A, B, B+C+D, A+B+C+D and A+B are copied from evaluate.py (one joint LR on concatenated features); B+D and B+L are "
          "the same joint model, run here on the same splits, as are the joint LLM rows. 'LLM raw' is the judge's untrained p_high - p_low.\n",
          f"**Best by selection score: {best} ({sel[best]:.3f}). Recommended (simplest within 0.01): {pick} ({sel[pick]:.3f}).**\n",
          "## Comparison\n", ev.ablation_tables(table_res, order),
          "\n## Selection scores (mean of eval-2 and eval-3 AUC-high and AUC-low)\n",
          "| Row | Selection | Complexity (LLM, embedding models, blocks, combiner) |\n|---|---|---|"]
    for n in sorted(order, key=lambda n: -sel[n]):
        md.append(f"| {n} | {sel[n]:.3f} | {complexity(n)} |")
    md.append("\n## Meta-model weights (standardised block scores; mean ± sd over the 36 outer fits)\n")
    md.append("| Row | Block | coef P(high) | coef P(>= medium) |\n|---|---|---|---|")
    for n, c in coefs.items():
        for k, b in enumerate(c["blocks"]):
            md.append(f"| {n} | {b} | {c['coef_high_mean'][k]:.2f} ± {c['coef_high_sd'][k]:.2f} | {c['coef_med_mean'][k]:.2f} ± {c['coef_med_sd'][k]:.2f} |")
    md.append("\n## Block-score rank correlations (outer-test CV scores, averaged over repeats)\n")
    md.append(ev.md_table(block_corr.reset_index().rename(columns={"index": "block"}), floatfmt="{:.2f}"))
    for k, title in [("cv", "repeated CV"), ("lso", "leave-source-out")]:
        md.append(f"\n## {pick}: within length bands (out-of-fold, {title})\n")
        md.append(ev.md_table(len_tabs[k]))
    md.append("\n## Medium items (base-rate-matched 3-way cut-offs, all 4 CV repeats, confusion matrix averaged)\n")
    for k, v in medium.items():
        md.append(f"**{k}:** `{json.dumps({kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})}`\n")
    md.append(f"\n## Final fit of {pick} on all {len(y)} labelled items\n")
    md.append(f"Block hyperparameters: `{json.dumps(final_params)}`\n")
    if final_meta:
        md.append(f"Meta-model: `{json.dumps({k: (np.round(v, 4).tolist() if isinstance(v, list) else round(v, 4) if isinstance(v, float) else v) for k, v in final_meta.items()})}`\n")
    if timing:
        md.append(f"Timing (results/embedding_timing.json): `{json.dumps(timing)}`\n")
    (RESULTS / "combine_tables.md").write_text("\n".join(md) + "\n")

    out = {"blocks": [BLOCK_LABEL[b] for b in blocks], "rows": {**{n: table_res[n] for n in list(extra) + raw_rows}, **all_res}, "selection": sel, "best": best, "recommended": pick,
           "meta_coefs": coefs, "medium": medium, "llm_vs_bl_misses": llm_fix if "E" in data.cols else None, "block_corr": block_corr.round(3).to_dict(), "final_params": final_params, "final_meta": final_meta,
           "later": {"n": len(lr), "high_median_oof": hi_med_oof, "n_above_high_median_oof": n_above_hi,
                     "high_median_in_sample": hi_med_in, "n_above_high_median_in_sample": n_above_hi_in,
                     "low_median_oof": lo_med_oof, "n_below_low_median_oof": n_below_lo, "words_above_high_median": words_above},
           "timing": timing}
    (RESULTS / "combine_results.json").write_text(json.dumps(out, indent=2, default=str))
    print("Wrote results/combine_tables.md, combine_results.json, error_analysis.md, error_cases.csv, later_ranking.md, later_scores.csv")


if __name__ == "__main__":
    main()
