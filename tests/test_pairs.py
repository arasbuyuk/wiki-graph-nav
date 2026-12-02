"""Test pairs for the evaluation. random_graph comes from conftest.py."""

import numpy as np
import pytest

from wikigraph.evaluation.pairs import load_pairs, sample_pairs, save_pairs
from wikigraph.graph import Graph
from wikigraph.search.distances import UNREACHED


def test_same_seed_same_pairs(random_graph):
    g, _, _ = random_graph
    assert sample_pairs(g, 20, seed=1).equals(sample_pairs(g, 20, seed=1))
    assert not sample_pairs(g, 20, seed=1).equals(sample_pairs(g, 20, seed=2))


def test_stops_at_exactly_n_reachable(random_graph):
    g, _, _ = random_graph
    distances = sample_pairs(g, 20).column("distance").to_numpy()
    assert (distances != UNREACHED).sum() == 20
    assert distances[-1] != UNREACHED  # the last draw is the one that completed the set


def test_distances_are_the_true_distances(random_graph):
    g, dist, _ = random_graph
    pairs = sample_pairs(g, 30).to_pydict()
    for s, t, d in zip(pairs["start"], pairs["goal"], pairs["distance"], strict=True):
        assert s != t
        if np.isinf(dist[s, t]):
            assert d == UNREACHED
        else:
            assert d == dist[s, t]


def test_titles_match_indices(random_graph):
    g, _, _ = random_graph
    pairs = sample_pairs(g, 10).to_pydict()
    assert pairs["start_title"] == [g.title(i) for i in pairs["start"]]
    assert pairs["goal_title"] == [g.title(i) for i in pairs["goal"]]


def test_save_and_load_round_trip(random_graph, tmp_path):
    g, _, _ = random_graph
    pairs = sample_pairs(g, 10)
    save_pairs(pairs, tmp_path / "sub" / "pairs.parquet")
    assert load_pairs(g, tmp_path / "sub" / "pairs.parquet").equals(pairs)


def test_load_rejects_pairs_from_another_graph(random_graph, tmp_path):
    g, _, _ = random_graph
    save_pairs(sample_pairs(g, 10), tmp_path / "pairs.parquet")
    other = Graph.from_edges(range(25), [f"other {i}" for i in range(25)], [0], [1])
    with pytest.raises(ValueError, match="different graph"):
        load_pairs(other, tmp_path / "pairs.parquet")


def test_load_rejects_a_smaller_graph(random_graph, tmp_path):
    g, _, _ = random_graph
    save_pairs(sample_pairs(g, 10), tmp_path / "pairs.parquet")
    tiny = Graph.from_edges([0, 1], ["0", "1"], [0], [1])  # same titles, but too few
    with pytest.raises(ValueError, match="different graph"):
        load_pairs(tiny, tmp_path / "pairs.parquet")


def test_graph_without_paths_fails_instead_of_looping():
    g = Graph.from_edges([0, 1, 2], ["A", "B", "C"], [], [])
    with pytest.raises(RuntimeError, match="reachable pairs"):
        sample_pairs(g, 5)


def test_needs_at_least_one_pair(random_graph):
    g, _, _ = random_graph
    with pytest.raises(ValueError):
        sample_pairs(g, 0)
