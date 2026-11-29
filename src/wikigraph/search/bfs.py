"""Breadth-first search: shortest path in clicks. The ground truth for A*."""

from collections import deque

import numpy as np

from wikigraph.graph import Graph
from wikigraph.search.common import check_indices, walk_back
from wikigraph.search.result import SearchResult


def bfs(graph: Graph, start: int, goal: int) -> SearchResult:
    """Find a shortest path (fewest clicks) from start to goal. Both are article indices."""
    check_indices(graph, start, goal)

    if start == goal:
        return SearchResult(path=[start], expanded=0)

    # parent[j] = the article we reached j from; -1 = not reached yet.
    # The start is its own parent, which also marks it as reached.
    parent = np.full(graph.num_nodes, -1, dtype=np.int32)
    parent[start] = start
    queue = deque([start])
    expanded = 0

    while queue:
        u = queue.popleft()
        expanded += 1

        nbrs = graph.neighbours(u)
        new = np.unique(nbrs[parent[nbrs] == -1])
        if len(new) == 0:
            continue
        parent[new] = u

        # Goal check when the goal is first reached, not when it's taken out of the
        # queue. In BFS the first time is already on a shortest path, so we can stop
        # one layer earlier.
        if parent[goal] != -1:
            return SearchResult(path=walk_back(parent, start, goal), expanded=expanded)

        queue.extend(new.tolist())

    return SearchResult(path=None, expanded=expanded)
