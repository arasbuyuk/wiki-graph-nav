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


class Embedding:
    """Inadmissible heuristic: the less an article means what the goal means, the further.

    h(v) = scale * (1 - cos(v, goal)), with one embedding vector per article (row i =
    article index i, normalized, as load_embeddings returns them).

    1 - cos is 0 for the same meaning and about 1 for unrelated articles, so scale says
    how many clicks "unrelated" is worth. It plays the role of the weight w in weighted
    A* (f = g + w * h): small scale behaves almost like BFS, large scale almost like a
    greedy search that always follows the most similar article.

    Not admissible: two unrelated articles can be one click apart, so A* may return a
    path longer than the shortest one. Never inf either, so on unreachable pairs A*
    searches everything it can reach, like BFS.
    """

    def __init__(self, vectors: np.ndarray, scale: float = 1.0):
        if scale < 0:
            raise ValueError("scale must be >= 0")
        self.vectors = vectors
        self.scale = scale

    def __call__(self, nodes: np.ndarray, goal: int) -> np.ndarray:
        # float16 is only for storage: numpy multiplies float16 slowly and imprecisely,
        # so the few rows needed right now are converted to float32 first
        goal_vector = self.vectors[goal].astype(np.float32)
        similarity = self.vectors[nodes].astype(np.float32) @ goal_vector

        h = self.scale * (1.0 - similarity.astype(np.float64))
        h = np.maximum(h, 0.0)  # rounding can make cos a tiny bit larger than 1
        h[nodes == goal] = 0.0  # exactly 0 at the goal, whatever the rounding
        return h
