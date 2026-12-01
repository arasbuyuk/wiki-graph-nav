"""Distances from one article to all others, layer by layer (BFS without paths)."""

import numpy as np

from wikigraph.graph import Graph

UNREACHED = -1


def bfs_distances(graph: Graph, source: int, max_depth: int | None = None) -> np.ndarray:
    """Fewest clicks from source to every article; UNREACHED if not reachable.

    With max_depth, stop after that many layers; anything further stays UNREACHED.
    Run it on graph.reverse() to get distances *to* source instead.
    """
    dist = np.full(graph.num_nodes, UNREACHED, dtype=np.int32)
    dist[source] = 0
    frontier = np.array([source], dtype=np.int64)
    depth = 0

    while len(frontier) > 0 and (max_depth is None or depth < max_depth):
        depth += 1
        nbrs = graph.neighbours_of_many(frontier)
        new = np.unique(nbrs[dist[nbrs] == UNREACHED])
        dist[new] = depth
        frontier = new
    return dist
