# rws: a reading-queue scorer for Readwise Reader

You save more than you can read. `rws` learns how you rate documents in [Readwise Reader](https://readwise.io/read), then predicts that rating for everything you haven't read yet, so you know what to skip and what to read first.

It trains on documents you've already tagged `score-low`, `score-medium` or `score-high` (the tag names are configurable), and writes `pred-low`, `pred-medium` or `pred-high` tags to the rest. Nothing is written to Reader unless you pass `--apply`.

> **Status: alpha.** The method is evaluated (see [Findings](experiments/FINDINGS.md)), but the tool is young and has been used on one library so far. Expect rough edges and report them.

## How it works

For each document, `rws` combines three signals:

1. **Content.** A local [bge-m3](https://huggingface.co/BAAI/bge-m3) embedding of the full text. It runs on your machine; text never leaves it for this step.
2. **Length.** The word count.
3. **Claude's judgement** (optional). Claude Sonnet reads the opening ~3,000 tokens and rates insight, originality, relevance and writing. Its prompt holds no labelled examples, only your label base rates.

Two logistic regressions turn these into a score from 0 to 2, which is split into three bands at your own label base rates. Details are in [How it works](docs/how-it-works.md).

**What to expect.** On the library it was developed on (about 1,000 rated documents), the score separated low-rated documents from the rest with an AUC of 0.76–0.80 and high-rated ones with 0.68–0.73. It's a good filter for what to skip and a fair ranker of what to read first. It isn't a reliable three-way classifier: "medium" means "no strong opinion". `rws train` reports the cross-validated numbers for your library, so you can judge it on your own data.

## Requirements

- Python 3.12 or 3.13.
- A Readwise access token, from <https://readwise.io/access_token>.
- **At least 10 rated documents per rating**, and ideally several hundred in total.
- Optionally, an [Anthropic API key](https://console.anthropic.com/) for Claude's judgement. It costs about **$0.003 per document** through the Batch API (about $3 per 1,000). Use `--no-llm` to run free, at about 0.03 lower AUC.
- About 2 GB of disk for the embedding model, downloaded on first use. It runs on Apple Silicon (MPS), NVIDIA GPUs (CUDA) or the CPU. The CPU is slower but fine for a few thousand documents.

## Install

```sh
uv tool install git+https://github.com/aldesantis/rws   # or: pipx install git+https://github.com/aldesantis/rws
```

## Use

```sh
export READWISE_ACCESS_TOKEN=...
export ANTHROPIC_API_KEY=...         # skip with --no-llm

rws train                            # fit on your rated documents; prints cross-validated AUC
rws predict-score                    # dry run: score your Later queue, write predictions.csv
rws predict-score --apply --limit 5  # tag 5 documents, then check them in Reader
rws predict-score --apply            # tag everything
```

Re-run `rws train` whenever you've rated a batch of new documents. Each document is embedded and judged once, so retraining only pays for new ones.

### Commands

| Command | What it does |
|---|---|
| `rws train` | Downloads your rated documents, embeds them, asks Claude to judge them, and fits the model. `--low-tag`, `--medium-tag` and `--high-tag` set your rating tags. |
| `rws predict-score` | Scores unrated documents in `--locations` (default `later`; also `new`, `shortlist`, `archive`, `feed`). It writes `predictions.csv` with the score, band and Claude's one-line reason. Documents that already have a prediction tag are skipped unless you pass `--rescore`. `--apply` writes the tags, and `--prefix` changes them from `pred-`. |
| `rws predict-topics` | Suggests topic tags (`topic-*` by default) for documents with none, using only the topics already in your archive. Claude picks them by default; `--no-llm` trains a classifier instead. |

**Shared options:**

- `--no-llm`: content and length only, with no API calls.
- `--max-spend`: the Claude spending cap for the run, in USD. A run that would exceed it stops before sending anything.
- `--cached`: reuse the last Readwise download.
- `--data-dir`: keep all of `rws`'s files in this one folder.

Run `rws <command> --help` for the rest.

### Tagging safely

- `--apply` rewrites each changed document's tag list. Other tags are kept, and only `rws`'s own prediction tags are replaced.
- Documents you rate by hand are never touched.
- Tags are re-read just before writing. An edit you make in Reader in the seconds between that read and the write can still be lost, so don't tag by hand while `--apply` runs.

## Data and privacy

`rws` stores its files in the XDG base directories:

- `$XDG_DATA_HOME/rws` (default `~/.local/share/rws`): the model.
- `$XDG_STATE_HOME/rws` (default `~/.local/state/rws`): Claude's judgements and topic picks, which cost money to redo, and the predictions CSVs.
- `$XDG_CACHE_HOME/rws` (default `~/.cache/rws`): Readwise downloads and embeddings, which are safe to delete.

To keep everything in one folder instead, pass `--data-dir` or set `RWS_DATA_DIR`.

- Your Readwise token is only sent to Readwise.
- With Claude enabled, each document's metadata and opening text are sent to the Anthropic API.
- Nothing is sent anywhere else.

## Development

```sh
uv sync
uv run pytest
uv run ruff check && uv run ruff format --check
```

See [CONTRIBUTING.md](CONTRIBUTING.md). The research that chose this method is in [`experiments/`](experiments/).

## License

[MIT](LICENSE)
