"""Generate text-processing reference fixtures for the TypeScript port (aldesantis/rws).

Run with `uv run python scripts/make_text_fixtures.py <out_dir>`. Writes, into <out_dir>:
  python-html-to-text.json  fetch.html_to_text on synthetic HTML samples
  python-chunks.json        features.doc_chunks on synthetic texts, with the Qwen3-Embedding-8B
                            tokenizer the cloud app counts tokens with (not bge-m3's)

The samples are synthetic, so no Readwise content ends up in the other repo.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transformers import AutoTokenizer  # noqa: E402

from fetch import html_to_text  # noqa: E402
from features import EmbedSpec, chunk_text, doc_chunks  # noqa: E402

TOKENIZER = "Qwen/Qwen3-Embedding-8B"
TOKENIZER_REVISION = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"

HTML_CASES = {
    "empty": "",
    "paragraphs": "<html><head><title>T</title><style>p{color:red}</style></head>"
    "<body><h1>Heading</h1><p>First  paragraph,\twith   spaces.</p><p>Second<br>line two</p></body></html>",
    "scripts_removed": "<div><script>var x = 1;</script><p>Kept</p><noscript>no</noscript>"
    "<template><p>hidden</p></template><svg><text>svg text</text></svg></div>",
    "inline_and_blocks": "<article><p>Some <b>bold</b> and <a href='x'>a link</a>.</p>"
    "<ul><li>one</li><li>two <em>em</em></li></ul><blockquote>Quote&nbsp;here</blockquote>"
    "<table><tr><td>a</td><td>b</td></tr></table><hr><figure><img src='i'><figcaption>Cap</figcaption></figure></article>",
    "nested_divs": "<div>outer<div>inner <span>span</span></div>tail</div><section>sec<pre>code\n  block</pre></section>",
    "fragment_text": "Just text with &amp; entities &lt;3 and  non-breaking spaces",
    "unicode": "<p>Caffè — “quoted” 日本語</p><p>émojis \U0001F600 ok</p><!-- a comment -->",
    "dl": "<dl><dt>Term</dt><dd>Definition</dd></dl><h2>Sub</h2>Loose text<h3>Three</h3>",
}

LOREM = (
    "Readers often skim. Good writing earns attention! Does it? "
    "“Quoted sentence ends here.” Then another one follows… And a final one."
)

CHUNK_CASES = [
    # name, title, text, max_tokens, cap
    ("short_paragraphs", "A title", "\n\n".join(f"Paragraph {i}. " + LOREM for i in range(6)), 400, 24),
    ("pack_small_cap", "Packed", "\n\n".join(f"Para {i} has a few words in it." for i in range(30)), 20, 24),
    ("cap_first", "Capped", "\n\n".join(f"Paragraph number {i}: " + LOREM for i in range(40)), 30, 5),
    ("long_paragraph_sentences", "Sentences", " ".join([LOREM] * 8), 25, 24),
    ("token_windows", "Windows", "word " * 300 + "end.", 40, 24),
    ("mixed", "Mixed", "Intro paragraph.\n\n" + ("x" * 50 + " ") * 30 + "\n\nOutro. " + LOREM, 35, 24),
    ("thin", "Thin title", "only a few words here", 400, 24),
    ("thin_empty", "Title only", "", 400, 24),
    ("no_title", "", "\n\n".join(LOREM for _ in range(3)), 30, 24),
    ("unicode", "Caffè", "Caffè — 日本語 text. " * 40 + "\n\n\U0001F600 emoji para.", 30, 24),
    ("blank_paragraphs", "Blanks", "First.\n\n   \n\nSecond.\n \nThird line\nsame para.", 400, 24),
]


def n_words(text: str) -> int:
    return len(text.split())


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)

    html = [{"name": k, "html": v, "text": html_to_text(v)[0]} for k, v in HTML_CASES.items()]
    (out / "python-html-to-text.json").write_text(json.dumps(html, ensure_ascii=False, indent=1))

    tok = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    chunks = []
    for name, title, text, max_tokens, cap in CHUNK_CASES:
        spec = EmbedSpec("B_content", TOKENIZER, max_tokens, cap, "first", True, 32)
        row = SimpleNamespace(text=text, title=title, n_words=n_words(text), site_name="")
        got, n_total = doc_chunks(row, spec, tok)
        chunks.append({
            "name": name, "title": title, "text": text, "nWords": row.n_words,
            "maxTokens": max_tokens, "cap": cap,
            "rawChunks": chunk_text(text, tok, max_tokens),
            "chunks": got, "nTotal": n_total,
        })
    (out / "python-chunks.json").write_text(json.dumps(
        {"tokenizer": TOKENIZER, "revision": TOKENIZER_REVISION, "cases": chunks}, ensure_ascii=False, indent=1))
    print(f"wrote {len(html)} HTML and {len(chunks)} chunking cases to {out}")


if __name__ == "__main__":
    main()
