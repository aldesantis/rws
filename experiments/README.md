# Experiments

This folder holds the research code that chose `rws`'s method, kept so the results can be checked and extended. [FINDINGS.md](FINDINGS.md) summarises it. The tool itself lives in `src/readwise_scorer/`, and none of this code is part of it.

The code here is a snapshot. It reads and writes its own `data/` and `features/` folders inside `experiments/`, both gitignored, and it expects your rating tags to be named `score-low`, `score-medium` and `score-high`. It was written for one library: some paths, sample sizes and dates are hard-coded.

## Running it

Run from the repository root with the `experiments` dependency group:

```sh
uv sync --group experiments
export READWISE_ACCESS_TOKEN=...   # read-only use
export ANTHROPIC_API_KEY=...       # llm_judge.py and novelty_llm.py only

uv run python experiments/fetch.py      # step 1: rated, Later and unread-archive documents to experiments/data/
uv run python experiments/features.py   # step 2: feature sets A–D to experiments/features/
uv run python experiments/evaluate.py   # steps 3–4: ablations, confound checks
uv run python experiments/llm_judge.py smoke && uv run python experiments/llm_judge.py run --variant v1 --run 1
uv run python experiments/llm_judge.py features
uv run python experiments/combine.py    # step 6: stacking, the recommendation, error analysis
```

Each step caches its output, so later steps never call Readwise again. `llm_judge.py` has its own spending cap and ledger.

| Script | What it does |
|---|---|
| `common.py` | Shared paths, the data contract (see its docstring), the time split and the source key |
| `fetch.py` | Step 1: Readwise API to Parquet |
| `features.py` | Step 2: metadata, content and style-embedding features, and style statistics |
| `evaluate.py` | Steps 3–4: ablations under the three evaluation schemes, confound checks |
| `llm_judge.py` | Step 5: Claude judging, in three prompt variants |
| `combine.py` | Steps 6–7: stacking, model choice, error analysis, Later-queue ranking |
| `novelty.py`, `novelty_llm.py` | Follow-ups on novelty against past reading (null results) |
| `scripts/` | Reference fixtures used to check a TypeScript port of the B+L scorer |

## Privacy

Several outputs list individual documents with their titles and scores: error cases, the Later ranking and the novelty checks. They're gitignored. Keep it that way if you run this on your own library. The committed files in `results/` hold aggregate metrics only.
