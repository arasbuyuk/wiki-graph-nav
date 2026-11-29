"""Small helpers shared by BFS and A*."""

import numpy as np

from wikigraph.graph import Graph


def check_indices(graph: Graph, start: int, goal: int) -> None:
    """Fail with a clear message if start or goal is not an article index."""
    n = graph.num_nodes
    for name, i in (("start", start), ("goal", goal)):
        if not 0 <= i < n:
            raise IndexError(f"{name} index {i} is outside the graph (0 ... {n - 1})")


def walk_back(parent: np.ndarray, start: int, goal: int) -> list[int]:
    """Follow the parent links from goal back to start, then reverse."""
    path = [goal]
    while path[-1] != start:
        path.append(int(parent[path[-1]]))
    path.reverse()
    return path
