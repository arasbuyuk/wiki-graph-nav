"""A* search: like BFS, but explores the most promising article first."""

import heapq

import numpy as np

from wikigraph.graph import Graph
from wikigraph.search.common import check_indices, walk_back
from wikigraph.search.heuristics import Heuristic
from wikigraph.search.result import SearchResult

NOT_REACHED = np.iinfo(np.int32).max


def astar(graph: Graph, start: int, goal: int, heuristic: Heuristic) -> SearchResult:
    """Find a shortest path from start to goal, guided by the heuristic.

    The path is guaranteed to be a shortest one if the heuristic never overestimates.
    """
    check_indices(graph, start, goal)
    h_start = float(heuristic(np.array([start]), goal)[0])
    if h_start == np.inf:
        return SearchResult(path=None, expanded=0)

    # dist[j]   = fewest clicks from start to j found so far ("g" in the A* literature)
    # parent[j] = the article we reached j from, on that best path
    dist = np.full(graph.num_nodes, NOT_REACHED, dtype=np.int32)
    parent = np.full(graph.num_nodes, -1, dtype=np.int32)
    dist[start] = 0
    parent[start] = start

    # Priority queue of (f, -g, not_goal, article), where f = g + h is the estimated total
    # length of a path through that article. heapq always pops the smallest tuple: smallest
    # f first, among equal f the largest g (the article furthest along), and among those
    # the goal (False < True). Without that last rule the goal waits behind every other
    # article with the same f and g, sorted by index, and A* expands them all for nothing.
    heap = [(h_start, 0, start != goal, start)]
    expanded = 0

    while heap:
        _, neg_g, _, u = heapq.heappop(heap)
        if -neg_g != dist[u]:
            continue  # outdated entry: u was pushed again later with a shorter distance

        # Goal check when the goal is taken out of the queue. Unlike in BFS, the first
        # time the goal is *reached* may be by a detour, so stopping then could be wrong.
        if u == goal:
            return SearchResult(path=walk_back(parent, start, goal), expanded=expanded)
        expanded += 1

        g_new = int(dist[u]) + 1
        nbrs = graph.neighbours(u)
        better = np.unique(nbrs[dist[nbrs] > g_new])  # neighbours we found a shorter way to
        if len(better) == 0:
            continue
        dist[better] = g_new
        parent[better] = u

        estimates = heuristic(better, goal)
        for v, h in zip(better.tolist(), estimates.tolist(), strict=True):
            if h != np.inf:
                heapq.heappush(heap, (g_new + h, -g_new, v != goal, v))

    return SearchResult(path=None, expanded=expanded)
