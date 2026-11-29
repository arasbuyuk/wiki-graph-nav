"""Shared test fixtures. pytest finds this file automatically; no import needed."""

import numpy as np
import pytest

from wikigraph.graph import Graph


def floyd_warshall(n, sources, targets):
    """All-pairs shortest distances, computed in a completely different way than BFS."""
    dist = np.full((n, n), np.inf)
    np.fill_diagonal(dist, 0)
    dist[sources, targets] = np.minimum(dist[sources, targets], 1)
    for k in range(n):
        dist = np.minimum(dist, dist[:, [k]] + dist[[k], :])
    return dist


@pytest.fixture(params=range(5))
def random_graph(request):
    """A random graph (25 articles, 50 links), its true distances and its set of links.

    params=range(5) runs every test that uses this fixture 5 times, with seeds 0 ... 4.
    """
    rng = np.random.default_rng(request.param)
    n, m = 25, 50
    sources = rng.integers(0, n, m)
    targets = rng.integers(0, n, m)
    g = Graph.from_edges(range(n), [str(i) for i in range(n)], sources, targets)
    edges = set(zip(sources.tolist(), targets.tolist(), strict=True))
    return g, floyd_warshall(n, sources, targets), edges
