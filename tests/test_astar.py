"""Tests for A*: the same random graphs as BFS, plus cases only A* has."""

from itertools import pairwise

import numpy as np
import pytest

from wikigraph.graph import Graph
from wikigraph.search import astar, bfs, zero_heuristic


def perfect_heuristic(dist):
    """A heuristic that knows the true distances. Real ones can only approximate this."""
    return lambda nodes, goal: dist[nodes, goal]


def test_zero_heuristic_matches_bfs(random_graph):
    g, dist, edges = random_graph
    for s in range(g.num_nodes):
        for t in range(g.num_nodes):
            r = astar(g, s, t, zero_heuristic)
            assert r.hops == bfs(g, s, t).hops
            if r.found:
                assert r.hops == dist[s, t]
                assert r.path[0] == s and r.path[-1] == t
                assert all((a, b) in edges for a, b in pairwise(r.path))


def test_perfect_heuristic_goes_straight_to_the_goal(random_graph):
    g, dist, _ = random_graph
    h = perfect_heuristic(dist)
    for s in range(g.num_nodes):
        for t in range(g.num_nodes):
            r = astar(g, s, t, h)
            if np.isinf(dist[s, t]):
                # the heuristic says "unreachable" for the start already: no work at all
                assert not r.found and r.expanded == 0
            else:
                assert r.hops == dist[s, t]
                # only the articles on the path are expanded (the goal itself isn't)
                assert r.expanded == r.hops


def test_better_heuristic_expands_less(random_graph):
    g, dist, _ = random_graph
    total_zero = total_perfect = 0
    for s in range(g.num_nodes):
        for t in range(g.num_nodes):
            total_zero += astar(g, s, t, zero_heuristic).expanded
            total_perfect += astar(g, s, t, perfect_heuristic(dist)).expanded
    assert total_perfect < total_zero


def test_start_is_goal():
    g = Graph.from_edges([0, 1], list("ab"), [0], [1])
    r = astar(g, 0, 0, zero_heuristic)
    assert r.path == [0]
    assert r.expanded == 0


def test_shorter_way_found_later():
    """An admissible but "inconsistent" heuristic lures A* onto a detour to C first.

    S=0, A=1, B=2, C=3, D=4, G=5.  Detour S -> A -> B -> C,  shortcut S -> D -> C,  C -> G.
    The heuristic underestimates A, B and C (0) but is exact for D (2), so A* first
    reaches C with 3 clicks. When it later finds C in 2 clicks via D, it must put C back
    into the queue. Without that, it would return a path of 4 clicks instead of 3.
    """
    g = Graph.from_edges(range(6), list("SABCDG"), [0, 1, 2, 0, 4, 3], [1, 2, 3, 4, 3, 5])
    h_values = np.array([0, 0, 0, 0, 2, 0], dtype=float)
    r = astar(g, 0, 5, lambda nodes, goal: h_values[nodes])
    assert r.path == [0, 4, 3, 5]
    assert r.expanded == 6  # S, A, B, C (detour), D, C again


def test_invalid_index():
    g = Graph.from_edges([0, 1], list("ab"), [0], [1])
    with pytest.raises(IndexError):
        astar(g, 0, 2, zero_heuristic)


def test_zero_heuristic_expands_exactly_the_articles_closer_than_the_goal(random_graph):
    # With h = 0, A* must expand every article closer to the start than the goal (f < d),
    # and nothing at the goal's distance: there the goal is taken out first.
    g, dist, _ = random_graph
    for s in range(g.num_nodes):
        for t in range(g.num_nodes):
            if s != t and not np.isinf(dist[s, t]):
                r = astar(g, s, t, zero_heuristic)
                assert r.expanded == (dist[s] < dist[s, t]).sum()
