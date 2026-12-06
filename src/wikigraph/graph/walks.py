"""Random walks on the link graph: the training data for node2vec (the DeepWalk version).

A walk starts at an article and clicks a random outgoing link, again and again. Articles
that are only a few clicks apart often appear close together on the same walk, and
word2vec turns that into similar vectors.
"""

import numpy as np

from wikigraph.graph.csr import Graph


def random_walks(graph: Graph, walks_per_node: int, length: int, seed: int = 0) -> np.ndarray:
    """Start walks_per_node walks of up to `length` articles from every article.

    Every link of the current article is equally likely (node2vec with p = q = 1, also
    called DeepWalk). A walk that reaches an article without outgoing links stops there,
    and the rest of its row is -1.

    Returns an int32 array of shape (num_nodes * walks_per_node, length), one walk per
    row, in random order. The same graph and seed always give the same walks.
    """

    if walks_per_node < 1 or length < 1:
        raise ValueError("walks_per_node and length must be at least 1")
    rng = np.random.default_rng(seed)

    # Every article starts walks_per_node walks. Shuffled, so that word2vec doesn't
    # see all the walks of one article (and one region of the graph) in a row.
    starts = np.repeat(np.arange(graph.num_nodes, dtype=np.int32), walks_per_node)
    rng.shuffle(starts)

    walks = np.full((len(starts), length), -1, dtype=np.int32)
    walks[:, 0] = starts

    # All walks take each step together. rows = the walks that are still going,
    # current = the article each of them is on right now (in the same order as rows).
    rows = np.arange(len(starts))
    current = starts.astype(np.int64)
    for step in range(1, length):
        degree = graph.offsets[current + 1] - graph.offsets[current]
        going = degree > 0  # a dead end stops the walk; its row stays -1 from here on
        rows, current, degree = rows[going], current[going], degree[going]
        if len(rows) == 0:
            break
        # For every walk: a random position 0 ... degree-1 among the current article's links
        pick = rng.integers(degree)
        current = graph.targets[graph.offsets[current] + pick].astype(np.int64)
        walks[rows, step] = current
    return walks
