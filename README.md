# rws: a reading-queue scorer for Readwise Reader

You save more than you can read. `rws` learns from how you've rated and tagged documents in [Readwise Reader](https://readwise.io/read), and predicts both for everything you haven't read yet:

- **A score**: whether you'd rate a document low, medium or high, so you know what to skip and what to read first. It's written as a `pred-low`, `pred-medium` or `pred-high` tag.
- **Topics**: one to three of the `topic-*` tags you already use, for documents that have none.

Both are dry runs until you pass `--apply`, and both use Claude unless you pass `--no-llm`.

> **Status: alpha.** The method is evaluated (see [Findings](experiments/FINDINGS.md)), but the tool is young and has been used on one library so far. Expect rough edges and report them.

## Requirements

- Python 3.12 or 3.13.
- A Readwise access token, from <https://readwise.io/access_token>.
- Optionally, an [Anthropic API key](https://console.anthropic.com/). Claude costs about **$0.003 per document** for either job. Use `--no-llm` to run free, at somewhat lower accuracy.
- About 2 GB of disk for the embedding model, downloaded on first use. It runs on Apple Silicon (MPS), NVIDIA GPUs (CUDA) or the CPU. The CPU is slower but fine for a few thousand documents.

## Install

```sh
uv tool install git+https://github.com/aldesantis/rws   # or: pipx install git+https://github.com/aldesantis/rws
```

Then set your keys:

```sh
export READWISE_ACCESS_TOKEN=...
export ANTHROPIC_API_KEY=...   # not needed with --no-llm
```

## Predicting scores

Scoring has a training step: `rws` fits a model on documents you've rated, then uses it on the rest.

**1. Rate some documents.** Tag documents you've read `score-low`, `score-medium` or `score-high` in Reader. You need **at least 10 per rating**, and ideally several hundred in total. If you use other tag names, pass them to `rws train` with `--low-tag`, `--medium-tag` and `--high-tag`.

**2. Train.**

```sh
rws train
```

This downloads your rated documents, embeds them, asks Claude to judge them and fits the model. It prints the cross-validated AUC, so you can see how well it predicts your ratings before trusting it.

**3. Predict and check.**

```sh
rws predict-score                    # dry run: scores your Later queue and writes predictions.csv
rws predict-score --apply --limit 5  # tag 5 documents, then check them in Reader
rws predict-score --apply            # tag everything
```

`predictions.csv` holds each document's score, band and Claude's one-line reason. Documents that already have a `pred-*` tag are skipped; pass `--rescore` to score them again, for example after retraining.

**4. Keep it current.** Re-run `rws train` after you've rated a batch of new documents, then `rws predict-score --apply --rescore`. Each document is embedded and judged once, so retraining only pays for new ones.

**What to expect.** On the library it was developed on (about 1,000 rated documents), the score separated low-rated documents from the rest with an AUC of 0.76–0.80 and high-rated ones with 0.68–0.73. Claude's judgement adds about 0.03. It's a good filter for what to skip and a fair ranker of what to read first. It isn't a reliable three-way classifier: "medium" means "no strong opinion".

## Predicting topics

Topics need no training step. Each run learns from the `topic-*` tags on documents in your archive, so the only setup is tagging some of them.

**1. Tag some archived documents** with the topics you use, such as `topic-ai` or `topic-ecommerce`. `rws` only ever suggests topics that are already in your archive. Give each topic at least 10 documents; with `--no-llm`, rarer topics are never predicted.

**2. Predict and check.**

```sh
rws predict-topics                    # dry run: suggests topics for your Later queue, writes topic_predictions.csv
rws predict-topics --apply --limit 5  # tag 5 documents, then check them in Reader
rws predict-topics --apply            # tag everything
```

Only documents with no `topic-*` tag get suggestions, and they keep any other tags they have. Use `--prefix` if your topic tags start with something else.

**How it picks.** By default Claude reads each document's opening and chooses one to three of your topics, guided by up to eight titles you filed under each. With `--no-llm`, `rws` instead trains a classifier per topic on the embeddings of your archived documents, prints its cross-validated quality, and then predicts. That classifier is fitted on every run and never saved, so new topic tags in your archive count straight away.

## Options

Both `predict-*` commands take:

- `--locations`: the Reader locations to work on, comma-separated (default `later`; also `new`, `shortlist`, `archive`, `feed`).
- `--apply`: write the tags to Reader. Without it, nothing is written.
- `--limit`: with `--apply`, change at most this many documents.
- `--prefix`: the tag prefix (`pred-` for scores, `topic-` for topics).

Every command takes:

- `--no-llm`: don't call Claude: no API key needed and no cost.
- `--max-spend`: the Claude spending cap for the run, in USD. A run that would exceed it stops before sending anything.
- `--cached`: reuse the last Readwise download instead of downloading again.
- `--data-dir`: keep all of `rws`'s files in this one folder.

Run `rws <command> --help` for the rest.

### Tagging safely

- `--apply` rewrites each changed document's tag list. Other tags are kept: `predict-score` only replaces its own `pred-*` tags, and `predict-topics` only adds tags.
- Documents you rated by hand are never given a `pred-*` tag, and documents you've given a topic are never given more.
- Tags are re-read just before writing. An edit you make in Reader in the seconds between that read and the write can still be lost, so don't tag by hand while `--apply` runs.

## How scoring works

For each document, `rws` combines three signals:

1. **Content.** A local [bge-m3](https://huggingface.co/BAAI/bge-m3) embedding of the full text. It runs on your machine; text never leaves it for this step.
2. **Length.** The word count.
3. **Claude's judgement** (optional). Claude Sonnet reads the opening ~3,000 tokens and rates insight, originality, relevance and writing. Its prompt holds no labelled examples, only your label base rates.

Two logistic regressions turn these into a score from 0 to 2, which is split into three bands at your own label base rates. Details are in [How it works](docs/how-it-works.md).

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
