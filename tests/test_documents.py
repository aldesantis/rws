import pandas as pd

from readwise_scorer import documents as d


def test_html_to_text_separates_blocks_and_drops_scripts():
    html = """<html><head><title>x</title></head><body>
      <h1>Heading</h1><p>First  paragraph<br>second line</p>
      <script>alert(1)</script><ul><li>one</li><li>two</li></ul>
      <div><p>nested</p> tail</div></body></html>"""
    assert d.html_to_text(html) == "Heading\n\nFirst paragraph\n\nsecond line\n\none\n\ntwo\n\nnested\n\ntail"


def test_html_to_text_empty():
    assert d.html_to_text(None) == ""
    assert d.html_to_text("") == ""


def test_is_document():
    assert d.is_document({"category": "article"})
    assert not d.is_document({"category": "highlight"})
    assert not d.is_document({"category": "article", "parent_id": "x"})


def test_tag_names_prefers_name():
    assert d.tag_names({"tags": {"slug": {"name": "Real Name"}, "plain": {}}}) == ["Real Name", "plain"]
    assert d.tag_names({"tags": None}) == []


def test_to_frame_and_length():
    df = d.to_frame(
        [
            {"id": 1, "html_content": "<p>a b c</p>", "word_count": None, "title": None},
            {"id": "2", "html_content": "<p>a</p>", "word_count": 99},
        ]
    )
    assert list(df.columns) == d.COLUMNS
    assert df["id"].tolist() == ["1", "2"]
    assert df.loc[0, "title"] == ""
    assert d.length(df).tolist() == [3.0, 99.0]
    assert isinstance(df["word_count"].dtype, pd.Int64Dtype)


def test_dedupe_keeps_first():
    assert d.dedupe([{"id": 1, "v": "a"}, {"id": 1, "v": "b"}]) == [{"id": 1, "v": "a"}]
