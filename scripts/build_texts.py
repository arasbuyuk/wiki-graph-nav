"""Build texts.parquet: the text to embed for every article, from the CirrusSearch dump.

Row i = article index i of the graph (same order as pages.parquet). Download the dump first:
  uv run python scripts/download_data.py --cirrus <date>
"""

import time
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from wikigraph.ingest.cirrus import build_texts

CIRRUS = Path("data/raw/simplewiki/cirrus")
OUT = Path("data/processed/simplewiki")
EXAMPLES = ["Munich", "Albert_Einstein", "Difference_engine", "Belgrade,_Minnesota"]


def main() -> None:
    files = sorted(CIRRUS.glob("*.json.bz2"))
    if not files:
        raise SystemExit(f"no *.json.bz2 files in {CIRRUS}")

    pages = pq.read_table(OUT / "pages.parquet", columns=["page_id", "title"])
    titles = pages["title"].to_pylist()

    t0 = time.perf_counter()
    table = build_texts(files, pages["page_id"].to_pylist(), titles)
    print(f"read {', '.join(f.name for f in files)} in {time.perf_counter() - t0:.0f} s")

    sources = np.array(table["source"].to_pylist())
    lengths = pc.utf8_length(table["text"]).to_numpy()
    for source in ["opening_text", "text", "title"]:
        mask = sources == source
        if mask.any():
            print(
                f"  {source:13} {mask.sum():>8,} articles, "
                f"median {np.median(lengths[mask]):>5.0f} characters"
            )

    path = OUT / "texts.parquet"
    pq.write_table(table, path)
    print(f"wrote {len(table):,} texts -> {path} ({path.stat().st_size / 1e6:.0f} MB)")

    index = {title: i for i, title in enumerate(titles)}
    for title in EXAMPLES:
        if title in index:
            i = index[title]
            print(f"\n{title} [{sources[i]}]: {table['text'][i].as_py()[:200]}")


if __name__ == "__main__":
    main()
