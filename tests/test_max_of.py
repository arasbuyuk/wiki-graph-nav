"""MaxOf: combining heuristics. random_graph comes from conftest.py."""

from itertools import pairwise

import numpy as np
import pytest

from wikigraph.search.astar import astar
from wikigraph.search.heuristics import MaxOf, Perimeter, zero_heuristic
from wikigraph.search.landmarks import ALT, select_landmarks


def perimeter_and_alt(g):
    r = g.reverse()
    return Perimeter(r, k=1), ALT(g, r, select_landmarks(g, r, 3, "farthest"))


def test_max_of_takes_the_largest_estimate_per_article():
    def low(nodes, goal):
        return np.array([1.0, 5.0, 0.0])

    def high(nodes, goal):
        return np.array([2.0, 3.0, np.inf])

    h = MaxOf(low, high)
    assert h(np.array([0, 1, 2]), 0).tolist() == [2.0, 5.0, np.inf]


def test_max_of_one_part_is_that_part():
    h = MaxOf(zero_heuristic)
    assert h(np.array([3, 1, 4]), 0).tolist() == [0.0, 0.0, 0.0]


def test_max_of_admissible_and_at_least_as_good_as_each_part(random_graph):
    g, dist, _ = random_graph
    perimeter, alt = perimeter_and_alt(g)
    h = MaxOf(perimeter, alt)
    everyone = np.arange(g.num_nodes)
    for t in range(g.num_nodes):
        est = h(everyone, t)
        assert np.all(est <= dist[:, t])  # never overestimates
        assert np.all(est >= perimeter(everyone, t))
        assert np.all(est >= alt(everyone, t))


def test_max_of_consistent(random_graph):
    g, _, edges = random_graph
    h = MaxOf(*perimeter_and_alt(g))
    everyone = np.arange(g.num_nodes)
    for t in range(g.num_nodes):
        est = h(everyone, t)
        for u, v in edges:
            assert est[u] <= 1 + est[v]


def test_astar_with_max_of_finds_shortest_paths(random_graph):
    g, dist, edges = random_graph
    h = MaxOf(*perimeter_and_alt(g))
    for s in range(g.num_nodes):
        for t in range(g.num_nodes):
            r = astar(g, s, t, h)
            if np.isinf(dist[s, t]):
                assert not r.found
            else:
                assert r.hops == dist[s, t]
                assert r.path[0] == s and r.path[-1] == t
                assert all((a, b) in edges for a, b in pairwise(r.path))


def test_max_of_passes_on_the_perimeter_cost(random_graph):
    g, _, _ = random_graph
    perimeter, alt = perimeter_and_alt(g)
    h = MaxOf(perimeter, alt)
    for t in range(g.num_nodes):
        h(np.array([0]), t)  # a new goal makes the perimeter rebuild
        assert h.backward_visited == perimeter.backward_visited  # ALT adds nothing


def test_max_of_adds_up_several_costs_and_nests(random_graph):
    g, _, _ = random_graph
    r = g.reverse()
    p1, p2 = Perimeter(r, k=1), Perimeter(r, k=2)
    h = MaxOf(MaxOf(p1, zero_heuristic), p2)
    h(np.array([0]), 3)
    assert h.backward_visited == p1.backward_visited + p2.backward_visited > 0


def test_max_of_needs_a_part():
    with pytest.raises(ValueError):
        MaxOf()
