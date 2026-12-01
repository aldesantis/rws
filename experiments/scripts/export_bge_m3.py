"""Export the experiment's B+L inputs (bge-m3 content embeddings + length) for the TypeScript
evaluation in aldesantis/rws, so it can check that its port reproduces selection ~0.711.

Run with `uv run python scripts/export_bge_m3.py <out.json>`. The output holds personal
reading data: keep it out of git (rws writes it under its gitignored .cache/).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import common  # noqa: E402


def main() -> None:
    out = Path(sys.argv[1])
    items = common.load_items().reset_index(drop=True)
    b = pd.read_parquet(common.FEATURES / "B_content.parquet")
    ecols = [c for c in b.columns if re.fullmatch(r"e\d+", c)]
    b = b.drop_duplicates("id").set_index("id")
    items = items[items["id"].isin(b.index)].reset_index(drop=True)
    wc = pd.to_numeric(items["word_count"], errors="coerce").fillna(pd.to_numeric(items["n_words"], errors="coerce"))
    emb = b.loc[items["id"], ecols].to_numpy(dtype=np.float64)
    data = {
        "ids": items["id"].astype(str).tolist(),
        "label": items["label"].astype(int).tolist(),
        "labelAt": ((items["label_at"] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)).astype(int).tolist(),
        "sourceKey": common.source_key(items).tolist(),
        "wordCount": [None if pd.isna(v) else float(v) for v in wc],
        "embeddings": [[float(x) for x in row] for row in emb],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data))
    print(f"wrote {len(data['ids'])} items x {len(ecols)} dims to {out}")


if __name__ == "__main__":
    main()
