"""Topics step 0: the gold audit. You re-label a sample of archived documents with every topic
that applies, without seeing their current tags.

    uv run python experiments/topics/audit.py sample                 # draw the sample, write the page
    open experiments/data/topics/audit.html                          # label, then Export
    uv run python experiments/topics/audit.py compare <export.json>  # gold vs your existing tags

`sample` draws documents with a topic tag, stratified so every topic appears at least
MIN_PER_TOPIC times, plus some archived documents with no topic tag, to check whether "no
topic applies" is real. The draw is seeded and saved, so re-running it gives the same sample.

The page is a local file that keeps progress in the browser's storage and exports the labels as
JSON. It never sends anything anywhere. It and the export list your documents, so both live in
data/topics/, which is gitignored.

`compare` writes aggregate numbers to results/topics_audit.md and the per-topic breakdown, which
names your topics, to data/topics/audit_per_topic.csv.
"""

from __future__ import annotations

import argparse
import html
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "topics"
RESULTS = ROOT / "results"
SEED = 20261202
N_TAGGED = 150
N_UNTAGGED = 25
MIN_PER_TOPIC = 4
OPENING_WORDS = 600


# ---------------------------------------------------------------------- sample


def draw(archive: pd.DataFrame, n_tagged: int, n_untagged: int, min_per_topic: int, seed: int) -> list[str]:
    """Ids of the sample: rarest topics first up to `min_per_topic` each, then at random; then untagged."""
    rng = random.Random(seed)
    tagged = archive[archive["topics"].map(len) > 0]
    untagged = archive[archive["topics"].map(len) == 0]
    by_topic: dict[str, list[str]] = {}
    for doc_id, topics in zip(tagged["id"], tagged["topics"], strict=True):
        for t in topics:
            by_topic.setdefault(t, []).append(doc_id)
    chosen: list[str] = []
    counts: Counter[str] = Counter()
    topics_of = dict(zip(tagged["id"], tagged["topics"], strict=True))
    for t in sorted(by_topic, key=lambda t: (len(by_topic[t]), t)):
        pool = [i for i in by_topic[t] if i not in chosen]
        rng.shuffle(pool)
        while counts[t] < min_per_topic and pool and len(chosen) < n_tagged:
            doc_id = pool.pop()
            chosen.append(doc_id)
            counts.update(topics_of[doc_id])
    rest = [i for i in tagged["id"] if i not in chosen]
    rng.shuffle(rest)
    chosen += rest[: max(0, n_tagged - len(chosen))]
    pool = list(untagged["id"])
    rng.shuffle(pool)
    chosen += pool[:n_untagged]
    rng.shuffle(chosen)
    return chosen


def opening(text: str, words: int = OPENING_WORDS) -> str:
    out, n = [], 0
    for para in (text or "").split("\n\n"):
        out.append(para)
        n += len(para.split())
        if n >= words:
            break
    return "\n\n".join(out)


def cmd_sample(args) -> None:
    archive = pd.read_parquet(DATA / "archive.parquet")
    archive["topics"] = archive["topics"].map(list)
    sample_path = DATA / "gold_sample.json"
    if sample_path.exists() and not args.redraw:
        ids = json.loads(sample_path.read_text())["ids"]
        print(f"Reusing the sample in {sample_path} ({len(ids)} documents); pass --redraw to draw a new one")
    else:
        ids = draw(archive, args.n, args.untagged, args.min_per_topic, args.seed)
        sample_path.write_text(json.dumps({"seed": args.seed, "ids": ids}, indent=1))
        print(f"Drew {len(ids)} documents into {sample_path}")
    topics = sorted({t for ts in archive["topics"] for t in ts})
    rows = archive.set_index("id").loc[ids]
    docs = [
        {
            "id": doc_id,
            "title": r["title"],
            "site": r["site_name"],
            "author": r["author"],
            "url": r["url"],
            "words": int(r["word_count"]) if pd.notna(r["word_count"]) else int(r["n_words"]),
            "opening": opening(r["text"]),
        }
        for doc_id, r in rows.iterrows()
    ]
    page = DATA / "audit.html"
    page.write_text(render(docs, topics))
    print(f"Wrote {page}: {len(docs)} documents, {len(topics)} topics")


# ---------------------------------------------------------------------- page


def render(docs: list[dict], topics: list[str]) -> str:
    payload = json.dumps({"docs": docs, "topics": topics, "key": f"rws-topic-audit-{SEED}"})
    payload = payload.replace("</", "<\\/")
    return PAGE.replace("__DATA__", payload).replace("__COUNT__", html.escape(str(len(docs))))


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Topic audit</title>
<style>
:root { --bg:#fbfaf7; --fg:#1d1c1a; --muted:#6b6862; --line:#e3e0d8; --card:#fff; --on:#1f5f8b; --on-fg:#fff; --none:#8b3a1f; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#161514; --fg:#ecebe7; --muted:#9c9890; --line:#34322e; --card:#1f1e1c; --on:#5aa6dc; --on-fg:#0b1720; --none:#e08a66; }
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 -apple-system, system-ui, sans-serif; }
main { max-width:1180px; margin:0 auto; padding:16px; display:grid; grid-template-columns: minmax(0,1fr) 380px; gap:20px; }
@media (max-width:900px) { main { grid-template-columns:1fr; } }
header { max-width:1180px; margin:0 auto; padding:16px 16px 0; display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
header h1 { font-size:17px; margin:0 auto 0 0; }
.bar { height:4px; background:var(--line); border-radius:2px; max-width:1180px; margin:10px auto 0; }
.bar > div { height:100%; background:var(--on); border-radius:2px; }
button { font:inherit; padding:6px 12px; border:1px solid var(--line); background:var(--card); color:var(--fg); border-radius:6px; cursor:pointer; }
button:hover { border-color:var(--muted); }
.doc { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:20px; min-width:0; }
.doc h2 { margin:0 0 4px; font-size:21px; line-height:1.3; }
.doc h2 a { color:inherit; }
.meta { color:var(--muted); font-size:13px; margin-bottom:14px; }
.text { white-space:pre-wrap; max-height:65vh; overflow:auto; border-top:1px solid var(--line); padding-top:12px; }
aside { position:sticky; top:12px; align-self:start; }
.panel { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; }
.panel input[type=search], textarea { width:100%; font:inherit; padding:6px 8px; border:1px solid var(--line); border-radius:6px; background:var(--bg); color:var(--fg); }
.chips { display:flex; flex-wrap:wrap; gap:6px; margin:10px 0; max-height:48vh; overflow:auto; }
.chip { padding:4px 10px; border-radius:999px; font-size:13px; }
.chip.on { background:var(--on); color:var(--on-fg); border-color:var(--on); }
.chip.none.on { background:var(--none); border-color:var(--none); color:var(--on-fg); }
.row { display:flex; gap:8px; align-items:center; margin-top:10px; flex-wrap:wrap; }
.nav { display:flex; justify-content:space-between; margin-top:12px; }
.hint { color:var(--muted); font-size:12px; margin-top:10px; }
.status { font-size:13px; color:var(--muted); }
</style>
</head>
<body>
<header>
  <h1>Topic audit</h1>
  <span class="status" id="status"></span>
  <button id="jump">Next unlabelled</button>
  <button id="import">Import…</button>
  <button id="export">Export</button>
  <input type="file" id="file" accept=".json" hidden>
</header>
<div class="bar"><div id="progress"></div></div>
<main>
  <article class="doc">
    <h2><a id="title" target="_blank" rel="noopener"></a></h2>
    <div class="meta" id="meta"></div>
    <div class="text" id="text"></div>
  </article>
  <aside>
    <div class="panel">
      <input type="search" id="filter" placeholder="Filter topics ( / )">
      <div class="chips" id="chips"></div>
      <div class="row">
        <button class="chip none" id="none">No topic applies</button>
        <label><input type="checkbox" id="unsure"> Unsure</label>
      </div>
      <div class="row"><textarea id="note" rows="2" placeholder="Note (optional), e.g. a topic you're missing"></textarea></div>
      <div class="nav"><button id="prev">← Previous</button><button id="next">Save &amp; next →</button></div>
      <div class="hint">Tick every topic that applies, not just the main one. ←/→ to move, / to filter, Enter in the filter toggles the first match. Progress is saved in this browser; Export to hand it back.</div>
    </div>
  </aside>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const $ = id => document.getElementById(id);
let labels = {}, i = 0;
try { labels = JSON.parse(localStorage.getItem(D.key) || '{}'); } catch (e) {}
const save = () => { try { localStorage.setItem(D.key, JSON.stringify(labels)); } catch (e) {} };
const done = id => { const l = labels[id]; return l && (l.none || l.topics.length > 0); };
const cur = () => { const id = D.docs[i].id; return labels[id] || (labels[id] = { topics: [], none: false, unsure: false, note: '' }); };

function show() {
  const d = D.docs[i], l = cur();
  $('title').textContent = d.title || '(untitled)';
  $('title').href = d.url || '#';
  $('meta').textContent = [d.site, d.author, d.words + ' words', `${i + 1} of ${D.docs.length}`].filter(Boolean).join(' · ');
  $('text').textContent = d.opening || '(no text)';
  $('text').scrollTop = 0;
  $('unsure').checked = l.unsure;
  $('note').value = l.note;
  $('none').classList.toggle('on', l.none);
  chips();
  const n = D.docs.filter(x => done(x.id)).length;
  $('status').textContent = `${n} / ${D.docs.length} labelled`;
  $('progress').style.width = (100 * n / D.docs.length) + '%';
}
function chips() {
  const l = cur(), q = $('filter').value.toLowerCase();
  $('chips').innerHTML = '';
  for (const t of D.topics.filter(t => t.toLowerCase().includes(q))) {
    const b = document.createElement('button');
    b.className = 'chip' + (l.topics.includes(t) ? ' on' : '');
    b.textContent = t;
    b.onclick = () => toggle(t);
    $('chips').appendChild(b);
  }
}
function toggle(t) {
  const l = cur();
  l.topics = l.topics.includes(t) ? l.topics.filter(x => x !== t) : [...l.topics, t].sort();
  if (l.topics.length) l.none = false;
  save(); show();
}
function go(k) { cur().note = $('note').value; save(); i = Math.max(0, Math.min(D.docs.length - 1, k)); $('filter').value = ''; show(); }
$('none').onclick = () => { const l = cur(); l.none = !l.none; if (l.none) l.topics = []; save(); show(); };
$('unsure').onchange = e => { cur().unsure = e.target.checked; save(); };
$('note').oninput = e => { cur().note = e.target.value; save(); };
$('prev').onclick = () => go(i - 1);
$('next').onclick = () => go(i + 1);
$('jump').onclick = () => { const k = D.docs.findIndex(x => !done(x.id)); if (k >= 0) go(k); };
$('filter').oninput = chips;
$('filter').onkeydown = e => {
  if (e.key === 'Enter') { const first = D.topics.find(t => t.toLowerCase().includes($('filter').value.toLowerCase())); if (first) toggle(first); $('filter').value = ''; chips(); }
  if (e.key === 'Escape') { $('filter').value = ''; $('filter').blur(); chips(); }
};
document.addEventListener('keydown', e => {
  if (['INPUT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
  if (e.key === 'ArrowRight') go(i + 1);
  if (e.key === 'ArrowLeft') go(i - 1);
  if (e.key === '/') { e.preventDefault(); $('filter').focus(); }
});
$('export').onclick = () => {
  const out = Object.fromEntries(Object.entries(labels).filter(([id]) => done(id) || labels[id].note));
  const blob = new Blob([JSON.stringify({ key: D.key, labels: out }, null, 1)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'topic_audit.json';
  a.click();
};
$('import').onclick = () => $('file').click();
$('file').onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  try { const j = JSON.parse(await f.text()); Object.assign(labels, j.labels || {}); save(); show(); } catch (err) { $('status').textContent = 'Could not read that file'; }
};
const first = D.docs.findIndex(x => !done(x.id));
i = first < 0 ? 0 : first;
show();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------- compare


def compare(archive: pd.DataFrame, gold: dict[str, dict]) -> tuple[dict, pd.DataFrame]:
    """Aggregate agreement between the gold labels and the existing tags, and a per-topic table."""
    old = dict(zip(archive["id"], archive["topics"].map(list), strict=True))
    rows = [(i, set(old[i]), set(g["topics"]), g) for i, g in gold.items() if i in old]
    tagged = [(i, o, g, x) for i, o, g, x in rows if o]
    untagged = [(i, o, g, x) for i, o, g, x in rows if not o]
    inter = sum(len(o & g) for _, o, g, _ in tagged)
    n_old = sum(len(o) for _, o, _, _ in tagged)
    n_gold = sum(len(g) for _, _, g, _ in tagged)
    summary = {
        "audited": len(rows),
        "tagged": len(tagged),
        "untagged": len(untagged),
        "unsure": sum(bool(x.get("unsure")) for *_, x in rows),
        "topics_per_doc_old": n_old / max(1, len(tagged)),
        "topics_per_doc_gold": n_gold / max(1, len(tagged)),
        # Of the topics that apply, how many your existing tags already had.
        "old_recall": inter / max(1, n_gold),
        # Of your existing tags, how many you'd still give.
        "old_precision": inter / max(1, n_old),
        "exact_match": sum(o == g for _, o, g, _ in tagged) / max(1, len(tagged)),
        "docs_missing_a_topic": sum(bool(g - o) for _, o, g, _ in tagged) / max(1, len(tagged)),
        "docs_with_a_dropped_tag": sum(bool(o - g) for _, o, g, _ in tagged) / max(1, len(tagged)),
        "gold_none_marked": sum(bool(x.get("none")) for *_, x in rows),
        "untagged_none_applies": sum(bool(x.get("none")) for *_, x in untagged) / max(1, len(untagged)),
    }
    per = Counter(), Counter(), Counter()
    for _, o, g, _ in tagged:
        for t in g & o:
            per[0][t] += 1
        for t in g - o:
            per[1][t] += 1
        for t in o - g:
            per[2][t] += 1
    names = sorted(set(per[0]) | set(per[1]) | set(per[2]))
    table = pd.DataFrame(
        {"topic": names, "agreed": [per[0][t] for t in names], "missing_from_old": [per[1][t] for t in names],
         "dropped_from_old": [per[2][t] for t in names]}
    )  # fmt: skip
    return summary, table


def cmd_compare(args) -> None:
    archive = pd.read_parquet(DATA / "archive.parquet")
    gold = {i: g for i, g in json.loads(Path(args.export).read_text())["labels"].items() if g.get("none") or g["topics"]}
    if not gold:
        sys.exit("the export holds no labelled documents")
    summary, table = compare(archive, gold)
    (DATA / "gold_labels.json").write_text(json.dumps(gold, indent=1))
    table.to_csv(DATA / "audit_per_topic.csv", index=False)
    s = summary
    lines = [
        "# Topic audit",
        "",
        f"{s['audited']} documents re-labelled blind: {s['tagged']} with existing topic tags, {s['untagged']} without. "
        f"{s['unsure']} marked unsure.",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Topics per document, existing tags | {s['topics_per_doc_old']:.2f} |",
        f"| Topics per document, gold | {s['topics_per_doc_gold']:.2f} |",
        f"| Existing tags' recall (topics that apply and were tagged) | {s['old_recall']:.3f} |",
        f"| Existing tags' precision (tags you'd still give) | {s['old_precision']:.3f} |",
        f"| Exact match | {s['exact_match']:.3f} |",
        f"| Documents missing at least one topic | {s['docs_missing_a_topic']:.3f} |",
        f"| Documents with a tag you'd drop | {s['docs_with_a_dropped_tag']:.3f} |",
        f"| Untagged documents where no topic applies | {s['untagged_none_applies']:.3f} |",
        "",
    ]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "topics_audit.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"Per-topic breakdown (names your topics, not committed): {DATA / 'audit_per_topic.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--n", type=int, default=N_TAGGED, help="documents with a topic tag")
    s.add_argument("--untagged", type=int, default=N_UNTAGGED, help="documents without one")
    s.add_argument("--min-per-topic", type=int, default=MIN_PER_TOPIC)
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--redraw", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("export")
    args = ap.parse_args()
    {"sample": cmd_sample, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
