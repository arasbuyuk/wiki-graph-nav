"""Calibration samples: checked against true distances. random_graph is from conftest.py."""

import numpy as np
import pyarrow as pa
import pytest

from wikigraph.evaluation.calibration import add_estimates, p_nearer_first, sample_by_distance


def test_sample_distances_are_true_distances(random_graph):
    g, dist, _ = random_graph
    sample = sample_by_distance(g.reverse(), range(g.num_nodes), per_distance=3)
    s = sample.to_pydict()
    for goal, article, d in zip(s["goal"], s["article"], s["distance"], strict=True):
        assert d == dist[article, goal]  # clicks from article to goal
        assert article != goal


def test_sample_takes_up_to_per_distance_from_each_layer(random_graph):
    g, dist, _ = random_graph
    per_distance = 2
    sample = sample_by_distance(g.reverse(), range(g.num_nodes), per_distance)
    s = sample.to_pandas()
    for goal in range(g.num_nodes):
        to_goal = dist[:, goal]
        for d in range(1, g.num_nodes):
            in_layer = int((to_goal == d).sum())
            taken = s[(s["goal"] == goal) & (s["distance"] == d)]
            assert len(taken) == min(in_layer, per_distance)
            assert taken["article"].is_unique  # no article drawn twice


def test_sample_is_reproducible(random_graph):
    g, _, _ = random_graph
    r = g.reverse()
    a = sample_by_distance(r, [0, 3, 7], per_distance=2, seed=5)
    b = sample_by_distance(r, [0, 3, 7], per_distance=2, seed=5)
    assert a.equals(b)


def test_sample_refuses_per_distance_zero(random_graph):
    g, _, _ = random_graph
    with pytest.raises(ValueError):
        sample_by_distance(g.reverse(), [0], per_distance=0)


def test_add_estimates_keeps_row_order(random_graph):
    g, dist, _ = random_graph
    sample = sample_by_distance(g.reverse(), [4, 0, 9], per_distance=5)
    # perfect heuristic: knows every true distance, so h must equal the distance column
    out = add_estimates(sample, lambda nodes, goal: dist[nodes, goal], name="perfect")
    assert out.column_names == ["goal", "article", "distance", "perfect"]
    assert np.array_equal(out["perfect"].to_numpy(), out["distance"].to_numpy())


def hand_made_sample(goal, distance, h) -> pa.Table:
    """A small sample with an estimate column, typed in by hand for exact expected values."""
    return pa.table({"goal": goal, "article": range(len(goal)), "distance": distance, "h": h})


def test_p_nearer_first():
    sample = hand_made_sample(
        goal=[0, 0, 0, 1, 1],
        distance=[1, 2, 2, 1, 2],
        h=[0.1, 0.5, 0.1, 0.9, 0.2],
    )
    # goal 0: 0.1 vs 0.5 right, 0.1 vs 0.1 tie -> (1 + 0.5) / 2 = 0.75
    # goal 1: 0.9 vs 0.2 wrong                 -> 0
    assert p_nearer_first(sample, "h", 1, 2) == pytest.approx((0.75 + 0) / 2)


def test_p_nearer_first_perfect_reversed_and_flat(random_graph):
    g, dist, _ = random_graph
    sample = sample_by_distance(g.reverse(), range(g.num_nodes), per_distance=5)
    sample = add_estimates(sample, lambda nodes, goal: dist[nodes, goal], name="perfect")
    sample = add_estimates(sample, lambda nodes, goal: -dist[nodes, goal], name="reversed")
    sample = add_estimates(sample, lambda nodes, goal: np.zeros(len(nodes)), name="flat")
    assert p_nearer_first(sample, "perfect", 1, 2) == 1.0
    assert p_nearer_first(sample, "reversed", 1, 2) == 0.0
    assert p_nearer_first(sample, "flat", 1, 2) == 0.5


def test_p_nearer_first_refuses_bad_layers():
    sample = hand_made_sample(goal=[0], distance=[1], h=[0.0])
    with pytest.raises(ValueError):
        p_nearer_first(sample, "h", 2, 1)
    with pytest.raises(ValueError):
        p_nearer_first(sample, "h", 1, 2)  # no goal has both layers
