# Changelog

## 0.1.0 (unreleased)

First public version.

- `rws train`: fits the content + length (+ Claude) scorer on your rated documents and reports cross-validated AUC.
- `rws score`: scores unrated documents and writes `pred-*` tags with `--apply`. Documents that already have one are skipped unless you pass `--rescore`.
- `rws topics`: suggests `topic-*` tags from the topics already in your archive.
- `rws spend`: shows Claude spend.
