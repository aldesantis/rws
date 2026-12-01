import pandas as pd

from readwise_scorer.embed import EmbeddingCache, EmbedSpec, chunk_text, document_chunks

from .conftest import FakeEmbedder


def test_chunk_text_packs_paragraphs(tokenizer):
    text = "a b c\n\nd e\n\nf g h i"
    assert chunk_text(text, tokenizer, 5) == ["a b c\n\nd e", "f g h i"]


def test_chunk_text_splits_long_paragraph_into_sentences(tokenizer):
    text = "One two three. Four five six. Seven eight."
    assert chunk_text(text, tokenizer, 4) == ["One two three.", "Four five six.", "Seven eight."]


def test_chunk_text_splits_long_sentence_into_windows(tokenizer):
    assert chunk_text("a b c d e f g", tokenizer, 3) == ["a b c", "d e f", "g"]


def test_chunk_text_empty(tokenizer):
    assert chunk_text("   ", tokenizer, 3) == []


def test_document_chunks_prepends_title_and_caps(tokenizer):
    spec = EmbedSpec(max_tokens=2, max_chunks=2)
    text = " ".join(f"w{i}" for i in range(40))
    chunks = document_chunks("My title", text, 40, "site", tokenizer, spec)
    assert chunks == ["My title\n\nw0 w1", "w2 w3"]


def test_document_chunks_thin_text_uses_title(tokenizer):
    chunks = document_chunks("Title here", "tiny", 1, "site", tokenizer, EmbedSpec())
    assert chunks == ["Title here\n\ntiny"]
    assert document_chunks("", "", 0, "site", tokenizer, EmbedSpec()) == ["site"]


def test_embedding_cache_embeds_each_document_once(tmp_path):
    emb = FakeEmbedder()
    cache = EmbeddingCache(tmp_path, emb)
    df = pd.DataFrame(
        {"id": ["a", "b"], "title": ["", ""], "text": ["great", "bad"], "n_words": [1, 1], "site_name": ["", ""]}
    )
    first = cache.get(df)
    again = cache.get(df.iloc[::-1])
    assert emb.calls == 1
    assert again["id"].tolist() == ["b", "a"]
    assert first.shape == (2, 17)
    assert cache.get(df.iloc[:0]).empty
