"""Text embeddings of articles: one vector per article, row i belongs to article index i.

The vectors are computed once, offline, by scripts/embed_titles.py (it needs the heavy
"embed" dependency group). Everything in this file only needs numpy, so the rest of the
project and CI never have to install PyTorch.
"""

from pathlib import Path

import numpy as np

from wikigraph.graph import Graph


def title_to_text(title: str) -> str:
    """Turn a Wikipedia title into the text we embed: "Albert_Einstein" -> "Albert Einstein"."""
    return title.replace("_", " ")


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to length 1, so that cosine similarity is just a dot product.

    A row of zeros stays zeros (instead of 0 / 0 = NaN).
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, lengths, out=np.zeros_like(vectors), where=lengths > 0)


def save_embeddings(path: str | Path, page_ids: np.ndarray, vectors: np.ndarray) -> None:
    """Save normalized vectors as float16, together with the page_id of every row.

    The page_ids are the contract with the graph: load_embeddings checks that the rows
    are in exactly the graph's article order.
    """
    page_ids = np.asarray(page_ids, np.int64)
    if len(page_ids) != len(vectors):
        raise ValueError(f"{len(page_ids)} page_ids but {len(vectors)} vectors")
    np.savez(path, page_ids=page_ids, vectors=normalize(vectors).astype(np.float16))


def load_embeddings(path: str | Path, graph: Graph) -> np.ndarray:
    """Load the vectors and check that row i really is article index i of this graph."""
    with np.load(path) as f:
        page_ids = f["page_ids"]
        vectors = f["vectors"]
    if not np.array_equal(page_ids, graph.page_ids):
        raise ValueError(
            f"{path} was made for a different graph; run scripts/embed_titles.py again"
        )
    return vectors
