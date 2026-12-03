"""Embed every article title with a sentence-transformer and save the vectors.

Needs the optional "embed" dependency group (PyTorch + sentence-transformers):
  uv run --group embed python scripts/embed_titles.py

The first run downloads the model (about 90 MB) into ~/.cache/huggingface.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer

from wikigraph.search.embedding import normalize, save_embeddings, title_to_text

GRAPH = Path("data/processed/simplewiki")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EXAMPLES = ["Munich", "Banana", "Albert_Einstein", "Pizza"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--out", type=Path, default=GRAPH / "title_embeddings.npz")
    args = parser.parse_args()

    # Same file and same row order as Graph.from_parquet: row i = article index i
    pages = pq.read_table(GRAPH / "pages.parquet", columns=["page_id", "title"])
    titles = pages["title"].to_pylist()
    texts = [title_to_text(title) for title in titles]

    model = SentenceTransformer(args.model)
    print(f"{len(texts):,} titles | {args.model} on {model.device}")

    t0 = time.perf_counter()
    vectors = model.encode(texts, batch_size=args.batch_size, show_progress_bar=True)
    seconds = time.perf_counter() - t0
    print(f"embedded in {seconds:.0f} s, shape {vectors.shape}")

    save_embeddings(args.out, pages["page_id"].to_numpy(), vectors)
    print(f"saved -> {args.out} ({args.out.stat().st_size / 1e6:.0f} MB)")

    # Sanity check: the most similar titles should be related to the example
    unit = normalize(vectors)
    index = {title: i for i, title in enumerate(titles)}
    for title in EXAMPLES:
        if title not in index:
            continue
        i = index[title]
        similarity = unit @ unit[i]
        similarity[i] = -np.inf  # leave out the title itself
        best = similarity.argsort()[::-1][:5]
        near = ", ".join(f"{titles[j]} ({similarity[j]:.2f})" for j in best)
        print(f"{title}: {near}")


if __name__ == "__main__":
    main()
