"""ALT heuristic and landmark selection, checked against Floyd-Warshall distances.

random_graph comes from conftest.py: (graph, true distances dist[v, t], set of links).
"""

from itertools import pairwise

import numpy as np
import pytest

from wikigraph.graph import Graph
from wikigraph.search.astar import astar
from wikigraph.search.distances import bfs_distances
from wikigraph.search.landmarks import ALT, select_landmarks

METHODS = ["random", "degree", "farthest"]


def make_alt(g: Graph, count: int, method: str) -> ALT:
    r = g.reverse()
    return ALT(g, r, select_landmarks(g, r, count, method))


# --- the heuristic ---


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("count", [1, 3, 8])
def test_alt_admissible(random_graph, method, count):
    g, dist, _ = random_graph
    h = make_alt(g, count, method)
    everyone = np.arange(g.num_nodes)
    for t in range(g.num_nodes):
        assert np.all(h(everyone, t) <= dist[:, t])  # never overestimates (inf <= inf ok)


@pytest.mark.parametrize("method", METHODS)
def test_alt_consistent(random_graph, method):
    g, _, edges = random_graph
    h = make_alt(g, 4, method)
    everyone = np.arange(g.num_nodes)
    for t in range(g.num_nodes):
        est = h(everyone, t)
        for u, v in edges:
            assert est[u] <= 1 + est[v]


def test_alt_exact_when_goal_is_a_landmark(random_graph):
    # With t = L the second bound is d(v, L) - d(L, L) = d(v, t): the true distance.
    g, dist, _ = random_graph
    h = make_alt(g, 3, "random")
    everyone = np.arange(g.num_nodes)
    for t in h.landmarks:
        assert np.array_equal(h(everyone, int(t)), dist[:, t])


def test_alt_zero_at_goal(random_graph):
    g, _, _ = random_graph
    h = make_alt(g, 3, "random")
    for t in range(g.num_nodes):
        assert h(np.array([t]), t)[0] == 0


@pytest.mark.parametrize("method", METHODS)
def test_astar_with_alt_finds_shortest_paths(random_graph, method):
    g, dist, edges = random_graph
    h = make_alt(g, 3, method)
    for s in range(g.num_nodes):
        for t in range(g.num_nodes):
            r = astar(g, s, t, h)
            if np.isinf(dist[s, t]):
                assert not r.found
            else:
                assert r.hops == dist[s, t]
                assert r.path[0] == s and r.path[-1] == t
                assert all((a, b) in edges for a, b in pairwise(r.path))


def test_alt_tables_are_small():
    g = Graph.from_edges([1, 2, 3], ["A", "B", "C"], [1, 2], [2, 3])
    h = ALT(g, g.reverse(), np.array([0, 2]))
    assert h.d_from.dtype == np.uint8 and h.d_from.shape == (3, 2)
    assert h.nbytes == 2 * 3 * 2


def test_alt_needs_a_landmark():
    g = Graph.from_edges([1, 2], ["A", "B"], [1], [2])
    with pytest.raises(ValueError):
        ALT(g, g.reverse(), np.array([], dtype=np.int64))


# --- choosing landmarks ---


@pytest.mark.parametrize("method", METHODS)
def test_select_landmarks_distinct_and_repeatable(random_graph, method):
    g, _, _ = random_graph
    r = g.reverse()
    chosen = select_landmarks(g, r, 6, method, seed=1)
    assert len(chosen) == 6 and len(set(chosen.tolist())) == 6
    assert np.all((0 <= chosen) & (chosen < g.num_nodes))
    assert np.array_equal(chosen, select_landmarks(g, r, 6, method, seed=1))


def test_select_landmarks_can_take_every_article(random_graph):
    g, _, _ = random_graph
    for method in METHODS:
        chosen = select_landmarks(g, g.reverse(), g.num_nodes, method)
        assert sorted(chosen.tolist()) == list(range(g.num_nodes))


def test_degree_picks_the_hub():
    # B is linked from A, C and D and links to all of them: by far the most links.
    g = Graph.from_edges([1, 2, 3, 4], ["A", "B", "C", "D"], [1, 3, 4, 2, 2, 2], [2, 2, 2, 1, 3, 4])
    assert select_landmarks(g, g.reverse(), 1, "degree").tolist() == [1]


def test_farthest_second_landmark_is_farthest_from_the_first():
    # A chain 0 -> 1 -> ... -> 9: from any start, the farthest reachable article is 9.
    n = 10
    g = Graph.from_edges(range(n), [str(i) for i in range(n)], range(n - 1), range(1, n))
    for seed in range(5):
        first, second = select_landmarks(g, g.reverse(), 2, "farthest", seed=seed).tolist()
        if first != n - 1:  # from 9 nothing is reachable, so the fallback picks randomly
            assert second == n - 1
            assert bfs_distances(g, first)[second] == n - 1 - first


def test_select_landmarks_rejects_bad_input(random_graph):
    g, _, _ = random_graph
    r = g.reverse()
    with pytest.raises(ValueError):
        select_landmarks(g, r, 0)
    with pytest.raises(ValueError):
        select_landmarks(g, r, g.num_nodes + 1)
    with pytest.raises(ValueError):
        select_landmarks(g, r, 2, "best")
