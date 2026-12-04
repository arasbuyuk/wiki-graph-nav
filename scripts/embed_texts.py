"""Embed the text of every article (texts.parquet) with a sentence-transformer and save the vectors.

Needs the optional "embed" dependency group (PyTorch + sentence-transformers):
  uv run --group embed python scripts/embed_texts.py

Same model as scripts/embed_titles.py, so the two heuristics differ only in what is embedded.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer

from wikigraph.search.embedding import normalize, save_embeddings

GRAPH = Path("data/processed/simplewiki")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EXAMPLES = ["Munich", "Banana", "Albert_Einstein", "Pizza"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", type=Path, default=GRAPH / "text_embeddings.npz")
    args = parser.parse_args()

    pages = pq.read_table(GRAPH / "pages.parquet", columns=["page_id", "title"])
    table = pq.read_table(GRAPH / "texts.parquet")
    page_ids = pages["page_id"].to_numpy()
    if not np.array_equal(page_ids, table["page_id"].to_numpy()):
        raise SystemExit("texts.parquet was made for a different graph; run build_texts.py again")
    titles = pages["title"].to_pylist()
    texts = table["text"].to_pylist()

    model = SentenceTransformer(args.model)
    print(f"{len(texts):,} texts | {args.model} on {model.device}")

    # How many texts are longer than the model reads? The rest of those is cut off.
    n_tokens = np.array([len(ids) for ids in model.tokenizer(texts)["input_ids"]])
    longer = (n_tokens > model.max_seq_length).mean()
    print(
        f"tokens per text: median {np.median(n_tokens):.0f}, "
        f"{longer:.1%} longer than {model.max_seq_length} (cut off)"
    )

    t0 = time.perf_counter()
    vectors = model.encode(texts, batch_size=args.batch_size, show_progress_bar=True)
    seconds = time.perf_counter() - t0
    print(f"embedded in {seconds:.0f} s, shape {vectors.shape}")

    save_embeddings(args.out, page_ids, vectors)
    print(f"saved -> {args.out} ({args.out.stat().st_size / 1e6:.0f} MB)")

    # Sanity check: the most similar articles should be related to the example
    unit = normalize(vectors)
    index = {title: i for i, title in enumerate(titles)}
    for title in EXAMPLES:
        if title not in index:
            continue
        i = index[title]
        similarity = unit @ unit[i]
        similarity[i] = -np.inf
        best = similarity.argsort()[::-1][:5]
        near = ", ".join(f"{titles[j]} ({similarity[j]:.2f})" for j in best)
        print(f"{title}: {near}")


if __name__ == "__main__":
    main()
