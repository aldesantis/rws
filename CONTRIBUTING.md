# Contributing

Issues and pull requests are welcome.

## Setup

```sh
uv sync
uv run pytest
uv run ruff check && uv run ruff format --check
```

The tests use fakes for Readwise, Claude and the embedding model, so they need no tokens and no network, and they run in about a second. CI runs the same three commands on every pull request.

## Guidelines

- **No real data in the repository.** Never commit Readwise documents, titles, embeddings, judgements or models, even in test fixtures. Build fixtures from made-up documents, like `tests/conftest.py` does.
- **No surprise writes.** Anything that changes a user's Reader library must stay behind `--apply`, and must never touch documents the user rated by hand.
- **Changing the method** (features, model, prompt) needs evidence. Show the effect on cross-validated AUC, ideally under the three evaluation schemes in `experiments/`. Note that changing the Claude prompt invalidates every stored judgement.
- **Keep spending visible.** Every Claude call goes through the spend ledger and respects `--max-spend`.
