"""Bidirectional BFS: search forward from the start and backward from the goal at once.

The baseline for Perimeter, which turned out to work like a bidirectional search.
"""

import numpy as np

from wikigraph.graph import Graph
from wikigraph.search.common import check_indices, walk_back
from wikigraph.search.distances import UNREACHED
from wikigraph.search.result import SearchResult

FORWARD, BACKWARD = 0, 1


def bidirectional_bfs(graph: Graph, reverse: Graph, start: int, goal: int) -> SearchResult:
    """Find a shortest path from start to goal by growing two BFS trees towards each other.

    reverse must be graph.reverse(). Each round expands one whole layer of the side whose
    layer has fewer links to scan. The search stops at the first link that connects the
    two sides, which always closes a shortest path:

    Say the forward side has reached every article within a clicks of the start, the
    backward side every article within b clicks of the goal, and they haven't touched.
    Then there is no path of length a + b or less, as its article after a clicks would
    have been reached by both sides. Expanding the next forward layer, every connecting
    link leads from an article at a clicks to one at exactly b clicks from the goal (one
    nearer than b would have pulled the article at a into the backward side already),
    so every connection gives a path of a + 1 + b clicks: the shortest possible length.

    expanded counts the articles whose links were scanned, on both sides together.
    """
    check_indices(graph, start, goal)
    if start == goal:
        return SearchResult([start], 0)

    n = graph.num_nodes
    graphs = (graph, reverse)
    dist = [np.full(n, UNREACHED, dtype=np.int32) for _ in range(2)]
    parent = [np.full(n, -1, dtype=np.int32) for _ in range(2)]
    frontier = [np.array([start], dtype=np.int64), np.array([goal], dtype=np.int64)]
    for side, root in ((FORWARD, start), (BACKWARD, goal)):
        dist[side][root] = 0
        parent[side][root] = root
    expanded = 0

    while len(frontier[FORWARD]) > 0 and len(frontier[BACKWARD]) > 0:
        forward_cost = _cost(graph, frontier[FORWARD])
        backward_cost = _cost(reverse, frontier[BACKWARD])
        side = FORWARD if forward_cost <= backward_cost else BACKWARD
        other = 1 - side
        g, layer = graphs[side], frontier[side]
        expanded += len(layer)

        src = np.repeat(layer, g.offsets[layer + 1] - g.offsets[layer])
        dst = g.neighbours_of_many(layer)

        # Links that land on an article the other side has already reached. Any of them
        # closes a shortest path (see the docstring), so we take the first one.
        meets = np.flatnonzero(dist[other][dst] != UNREACHED)
        if len(meets) > 0:
            u, v = int(src[meets[0]]), int(dst[meets[0]])
            a, b = (u, v) if side == FORWARD else (v, u)
            to_a = walk_back(parent[FORWARD], start, a)
            to_b = walk_back(parent[BACKWARD], goal, b)
            return SearchResult(path=to_a + to_b[::-1], expanded=expanded)

        fresh = dist[side][dst] == UNREACHED
        new, first = np.unique(dst[fresh], return_index=True)
        dist[side][new] = dist[side][layer[0]] + 1
        parent[side][new] = src[fresh][first]
        frontier[side] = new

    return SearchResult(path=None, expanded=expanded)


def _cost(graph: Graph, layer: np.ndarray) -> int:
    """How many links expanding this layer would scan."""
    return int((graph.offsets[layer + 1] - graph.offsets[layer]).sum())
