from types import SimpleNamespace

import pytest

from readwise_scorer.cli import _write_tags, build_parser, main


def test_missing_token(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("READWISE_ACCESS_TOKEN", raising=False)
    assert main(["--data-dir", str(tmp_path), "train", "--no-llm"]) == 1
    assert "READWISE_ACCESS_TOKEN" in capsys.readouterr().err


def test_score_needs_a_model(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("READWISE_ACCESS_TOKEN", "x")
    assert main(["--data-dir", str(tmp_path), "predict-score", "--no-llm"]) == 1
    assert "rws train" in capsys.readouterr().err


def test_locations_are_validated():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["predict-score", "--locations", "later,inbox"])
    assert build_parser().parse_args(["predict-score", "--locations", "later, new"]).locations == ["later", "new"]


@pytest.mark.parametrize("command", ["predict-score", "predict-topics"])
def test_predict_commands_share_defaults(command):
    args = build_parser().parse_args([command])
    assert (args.apply, args.no_llm, args.limit, args.locations) == (False, False, 0, ["later"])


def test_write_tags_is_a_dry_run_without_apply(capsys):
    client = SimpleNamespace(set_tags=lambda updates: pytest.fail("wrote in a dry run"))
    _write_tags(SimpleNamespace(client=client), SimpleNamespace(apply=False, limit=0), lambda: pytest.fail("planned"))
    assert "Dry run" in capsys.readouterr().out


def test_write_tags_applies_up_to_the_limit():
    written = []
    ctx = SimpleNamespace(client=SimpleNamespace(set_tags=written.extend))
    _write_tags(ctx, SimpleNamespace(apply=True, limit=2), lambda: [{"id": "a"}, {"id": "b"}, {"id": "c"}])
    assert written == [{"id": "a"}, {"id": "b"}]


def test_paths_follow_xdg(monkeypatch, tmp_path):
    from readwise_scorer.settings import Paths

    monkeypatch.delenv("RWS_DATA_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CACHE_HOME", "relative/is/ignored")
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    paths = Paths.default()
    assert paths.judgements == tmp_path / "state" / "rws" / "judgements"
    assert paths.raw == tmp_path / ".cache" / "rws" / "raw"
    assert paths.model == tmp_path / ".local" / "share" / "rws" / "model.joblib"


def test_rws_data_dir_keeps_everything_together(monkeypatch, tmp_path):
    from readwise_scorer.settings import Paths

    monkeypatch.setenv("RWS_DATA_DIR", str(tmp_path))
    paths = Paths.default()
    assert {paths.data, paths.state, paths.cache} == {tmp_path}
