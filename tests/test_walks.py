"""Random walks: they use only real links, stop at dead ends and can be reproduced.

random_graph comes from conftest.py: (graph, true distances dist[v, t], set of links).
"""

from itertools import pairwise

import numpy as np
import pytest

from wikigraph.graph import Graph
from wikigraph.graph.walks import random_walks


def small_graph(n: int, sources: list[int], targets: list[int]) -> Graph:
    return Graph.from_edges(range(n), [str(i) for i in range(n)], sources, targets)


def test_every_article_starts_the_same_number_of_walks(random_graph):
    g, _, _ = random_graph
    walks = random_walks(g, walks_per_node=3, length=5)
    assert walks.shape == (g.num_nodes * 3, 5)
    starts = np.bincount(walks[:, 0], minlength=g.num_nodes)
    assert np.all(starts == 3)


def test_every_step_follows_a_link(random_graph):
    g, _, edges = random_graph
    walks = random_walks(g, walks_per_node=4, length=10)
    for walk in walks:
        for u, v in pairwise(walk.tolist()):
            if v == -1:
                break
            assert (u, v) in edges


def test_walk_stops_at_dead_end():
    g = small_graph(3, [0, 1], [1, 2])  # 0 -> 1 -> 2, and 2 links nowhere
    walks = random_walks(g, walks_per_node=1, length=5)
    by_start = {int(w[0]): w.tolist() for w in walks}
    assert by_start[0] == [0, 1, 2, -1, -1]
    assert by_start[2] == [2, -1, -1, -1, -1]


def test_once_stopped_stays_stopped(random_graph):
    g, _, _ = random_graph
    stopped = random_walks(g, walks_per_node=4, length=10) == -1
    # a -1 is never followed by an article in the same row
    assert not np.any(stopped[:, :-1] & ~stopped[:, 1:])


def test_cycle_is_followed_exactly():
    g = small_graph(3, [0, 1, 2], [1, 2, 0])  # 0 -> 1 -> 2 -> 0, one link out of each
    for walk in random_walks(g, walks_per_node=2, length=5):
        start = int(walk[0])
        assert walk.tolist() == [(start + k) % 3 for k in range(5)]


def test_links_are_equally_likely():
    g = small_graph(4, [0, 0, 0], [1, 2, 3])  # 0 links to 1, 2 and 3
    walks = random_walks(g, walks_per_node=3000, length=2)
    second = walks[walks[:, 0] == 0, 1]
    shares = np.bincount(second, minlength=4)[1:] / len(second)
    assert np.all(np.abs(shares - 1 / 3) < 0.03)


def test_same_seed_same_walks(random_graph):
    g, _, _ = random_graph
    a = random_walks(g, walks_per_node=2, length=8, seed=1)
    assert np.array_equal(a, random_walks(g, walks_per_node=2, length=8, seed=1))
    assert not np.array_equal(a, random_walks(g, walks_per_node=2, length=8, seed=2))


@pytest.mark.parametrize(("walks_per_node", "length"), [(0, 5), (3, 0)])
def test_rejects_bad_arguments(random_graph, walks_per_node, length):
    g, _, _ = random_graph
    with pytest.raises(ValueError):
        random_walks(g, walks_per_node, length)
