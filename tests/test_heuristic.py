"""Admissible heuristics, checked against true distances on small random graphs."""

import numpy as np
import pytest

from wikigraph.graph import Graph
from wikigraph.search.astar import astar
from wikigraph.search.bfs import bfs
from wikigraph.search.distances import UNREACHED, bfs_distances
from wikigraph.search.heuristics import Perimeter


def random_graph(seed: int, n: int = 60, m: int = 150) -> Graph:
    """Sparse directed graph: varied distances, and some articles can't reach others."""
    rng = np.random.default_rng(seed)
    src, tgt = rng.integers(0, n, m), rng.integers(0, n, m)
    keep = src != tgt
    page_ids = np.arange(1, n + 1)  # page_ids start at 1, indices at 0
    return Graph.from_edges(page_ids, [f"A{i}" for i in range(n)], src[keep] + 1, tgt[keep] + 1)


def true_distances_to(graph: Graph, goal: int) -> np.ndarray:
    """Exact clicks from every article to goal, np.inf if it can't get there."""
    d = bfs_distances(graph.reverse(), goal).astype(np.float64)
    d[d == UNREACHED] = np.inf
    return d


# --- Graph.reverse and Graph.neighbours_of_many ---


def test_reverse_flips_every_link():
    g = random_graph(0)
    r = g.reverse()
    forward = {(u, int(v)) for u in range(g.num_nodes) for v in g.neighbours(u)}
    backward = {(int(v), u) for u in range(r.num_nodes) for v in r.neighbours(u)}
    assert forward == backward
    assert len(r.targets) == len(g.targets)  # duplicate links kept too


def test_reverse_twice_is_original():
    g = random_graph(1)
    rr = g.reverse().reverse()
    for u in range(g.num_nodes):
        assert sorted(rr.neighbours(u)) == sorted(g.neighbours(u))


def test_neighbours_of_many_matches_loop():
    g = random_graph(2)
    nodes = np.array([5, 0, 5, 17, 33])  # repeats and any order allowed
    expected = np.concatenate([g.neighbours(i) for i in nodes])
    assert np.array_equal(g.neighbours_of_many(nodes), expected)
    assert len(g.neighbours_of_many(np.array([], dtype=np.int64))) == 0


# --- bfs_distances ---


@pytest.mark.parametrize("seed", range(5))
def test_bfs_distances_match_bfs_paths(seed):
    g = random_graph(seed)
    dist = bfs_distances(g, 0)
    for goal in range(g.num_nodes):
        path = bfs(g, 0, goal).path
        assert dist[goal] == (UNREACHED if path is None else len(path) - 1)


def test_bfs_distances_max_depth_stops_early():
    g = random_graph(3)
    full = bfs_distances(g, 0)
    limited = bfs_distances(g, 0, max_depth=2)
    near = (full != UNREACHED) & (full <= 2)
    assert np.array_equal(limited[near], full[near])
    assert np.all(limited[~near] == UNREACHED)


# --- Perimeter ---


@pytest.mark.parametrize("k", [0, 1, 2, 3])
@pytest.mark.parametrize("seed", range(5))
def test_perimeter_admissible_and_exact_inside(seed, k):
    g = random_graph(seed)
    h = Perimeter(g.reverse(), k)
    everyone = np.arange(g.num_nodes)
    for goal in range(g.num_nodes):
        est, true = h(everyone, goal), true_distances_to(g, goal)
        assert np.all(est <= true)  # never overestimates (inf <= inf is fine)
        assert np.array_equal(est[true <= k], true[true <= k])  # exact inside the perimeter


@pytest.mark.parametrize("seed", range(5))
def test_perimeter_consistent(seed):
    g = random_graph(seed)
    h = Perimeter(g.reverse(), 2)
    everyone = np.arange(g.num_nodes)
    for goal in range(g.num_nodes):
        est = h(everyone, goal)
        for u in range(g.num_nodes):
            for v in g.neighbours(u):
                assert est[u] <= 1 + est[v]


@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize("seed", range(5))
def test_astar_with_perimeter_finds_shortest_paths(seed, k):
    g = random_graph(seed)
    h = Perimeter(g.reverse(), k)
    for start in range(0, g.num_nodes, 7):
        for goal in range(g.num_nodes):
            expected = bfs(g, start, goal).path
            got = astar(g, start, goal, h).path
            if expected is None:
                assert got is None
            else:
                assert got is not None and len(got) == len(expected)
                assert got[0] == start and got[-1] == goal
                assert all(b in g.neighbours(a) for a, b in zip(got, got[1:], strict=False))


def test_perimeter_marks_unreachable_when_complete():
    # A -> B -> C, D on its own. Only A and B can reach C, and the backward search
    # from C runs out after 2 layers, so with k = 5 D must get inf.
    g = Graph.from_edges([1, 2, 3, 4], ["A", "B", "C", "D"], [1, 2], [2, 3])
    h = Perimeter(g.reverse(), k=5)
    assert h(np.array([0, 1, 2, 3]), 2).tolist() == [2, 1, 0, np.inf]
    assert h.backward_visited == 3


def test_perimeter_rejects_negative_k():
    with pytest.raises(ValueError):
        Perimeter(random_graph(0).reverse(), k=-1)
