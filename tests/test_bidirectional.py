"""Bidirectional BFS: hand-made graphs, plus random graphs checked against Floyd-Warshall.

The random graphs come from the random_graph fixture in conftest.py.
"""

from itertools import pairwise

import numpy as np
import pytest

from wikigraph.graph import Graph
from wikigraph.search import bidirectional_bfs

# A -> B -> C -> D -> E in a line, plus F, which nothing links to.
TITLES = ["A", "B", "C", "D", "E", "F"]
SOURCES = [0, 1, 2, 3, 5]
TARGETS = [1, 2, 3, 4, 0]


@pytest.fixture
def line() -> tuple[Graph, Graph]:
    g = Graph.from_edges(range(6), TITLES, SOURCES, TARGETS)
    return g, g.reverse()


def test_same_article(line):
    g, r = line
    result = bidirectional_bfs(g, r, 2, 2)
    assert result.path == [2]
    assert result.expanded == 0


def test_path_along_the_line(line):
    g, r = line
    result = bidirectional_bfs(g, r, 0, 4)
    assert [g.title(i) for i in result.path] == ["A", "B", "C", "D", "E"]


def test_links_are_one_way(line):
    g, r = line
    assert not bidirectional_bfs(g, r, 4, 0).found


def test_orphan_goal_is_noticed_right_away(line):
    g, r = line
    result = bidirectional_bfs(g, r, 0, 5)  # nothing links to F
    assert not result.found
    assert result.expanded == 1  # only F itself: its (empty) layer is the cheaper one


def test_shortest_paths_on_random_graphs(random_graph):
    g, dist, edges = random_graph
    r = g.reverse()
    for s in range(g.num_nodes):
        for t in range(g.num_nodes):
            result = bidirectional_bfs(g, r, s, t)
            if np.isinf(dist[s, t]):
                assert not result.found
            else:
                assert result.hops == dist[s, t]
                assert result.path[0] == s and result.path[-1] == t
                assert all((a, b) in edges for a, b in pairwise(result.path))


def test_rejects_bad_indices(line):
    g, r = line
    with pytest.raises(IndexError):
        bidirectional_bfs(g, r, 0, 99)
