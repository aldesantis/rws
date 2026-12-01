import pytest

from readwise_scorer.cli import build_parser, main


def test_missing_token(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("READWISE_ACCESS_TOKEN", raising=False)
    assert main(["--data-dir", str(tmp_path), "train", "--no-llm"]) == 1
    assert "READWISE_ACCESS_TOKEN" in capsys.readouterr().err


def test_score_needs_a_model(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("READWISE_ACCESS_TOKEN", "x")
    assert main(["--data-dir", str(tmp_path), "score", "--no-llm"]) == 1
    assert "rws train" in capsys.readouterr().err


def test_locations_are_validated():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["score", "--locations", "later,inbox"])
    assert build_parser().parse_args(["score", "--locations", "later, new"]).locations == ["later", "new"]


def test_spend_with_no_history(tmp_path, capsys):
    assert main(["--data-dir", str(tmp_path), "spend"]) == 0
    assert "Total: $0.00" in capsys.readouterr().out
