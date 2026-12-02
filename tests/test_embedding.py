"""Article embeddings: saving, loading, and the Embedding heuristic."""

from itertools import pairwise

import numpy as np
import pytest

from wikigraph.graph import Graph
from wikigraph.search import astar
from wikigraph.search.embedding import (
    Embedding,
    load_embeddings,
    normalize,
    save_embeddings,
    title_to_text,
)


def small_graph() -> Graph:
    return Graph.from_edges([3, 7, 9], ["A", "B", "C"], [3, 7], [7, 9])


def test_title_to_text():
    assert title_to_text("Albert_Einstein") == "Albert Einstein"
    assert title_to_text("Mercury_(planet)") == "Mercury (planet)"
    assert title_to_text("Banana") == "Banana"


def test_normalize_gives_length_one():
    vectors = np.random.default_rng(0).normal(size=(10, 8)) * 5
    lengths = np.linalg.norm(normalize(vectors), axis=1)
    assert np.allclose(lengths, 1)


def test_normalize_keeps_zero_rows_zero():
    out = normalize(np.array([[0.0, 0.0], [3.0, 4.0]]))
    assert np.array_equal(out[0], [0, 0])  # not NaN
    assert np.allclose(out[1], [0.6, 0.8])


def test_save_then_load(tmp_path):
    g = small_graph()
    vectors = np.random.default_rng(1).normal(size=(3, 16))
    path = tmp_path / "emb.npz"
    save_embeddings(path, g.page_ids, vectors)

    loaded = load_embeddings(path, g)
    assert loaded.dtype == np.float16
    assert loaded.shape == (3, 16)
    # float16 keeps about 3 decimal digits, so compare with a tolerance
    assert np.allclose(loaded, normalize(vectors), atol=1e-3)


def test_load_refuses_other_graph(tmp_path):
    path = tmp_path / "emb.npz"
    save_embeddings(path, [3, 7, 10], np.ones((3, 4)))  # 10 instead of 9
    with pytest.raises(ValueError, match="different graph"):
        load_embeddings(path, small_graph())


def test_save_refuses_wrong_length(tmp_path):
    with pytest.raises(ValueError):
        save_embeddings(tmp_path / "emb.npz", [1, 2], np.ones((3, 4)))


def unit_vectors(rows) -> np.ndarray:
    """Normalized float16 vectors, the way load_embeddings returns them."""
    return normalize(np.array(rows, dtype=np.float64)).astype(np.float16)


def test_embedding_values():
    # 0 and 1 point the same way, 2 is at a right angle, 3 points the opposite way
    v = unit_vectors([[1, 0], [2, 0], [0, 1], [-1, 0]])
    h = Embedding(v, scale=1)(np.array([0, 1, 2, 3]), 0)
    assert np.allclose(h, [0, 0, 1, 2])
    assert h.dtype == np.float64


def test_embedding_scale_multiplies():
    v = unit_vectors(np.random.default_rng(2).normal(size=(20, 8)))
    nodes = np.array([5, 3, 5, 19])  # repeats and any order allowed
    one = Embedding(v, scale=1)(nodes, 7)
    assert np.allclose(Embedding(v, scale=4)(nodes, 7), 4 * one)
    assert np.all(Embedding(v, scale=0)(nodes, 7) == 0)


def test_embedding_never_negative_and_zero_for_the_same_vector():
    # Every vector twice (rows 2k and 2k + 1), like titles that differ only in case
    # ("AIDS", "Aids"). After float16 rounding, cos(v, v) often comes out a bit above 1.
    base = np.random.default_rng(3).normal(size=(25, 8))
    v = unit_vectors(np.repeat(base, 2, axis=0))
    everyone = np.arange(50)
    for goal in range(50):
        h = Embedding(v, scale=5)(everyone, goal)
        twin = goal + 1 if goal % 2 == 0 else goal - 1
        assert h[goal] == 0  # exactly, set by the heuristic
        assert h[twin] == pytest.approx(0, abs=0.01)  # almost: rounding
        assert np.all(h >= 0)


def test_embedding_refuses_negative_scale():
    with pytest.raises(ValueError):
        Embedding(unit_vectors([[1, 0]]), scale=-1)


def test_astar_with_embedding_finds_valid_paths(random_graph):
    # Random vectors mean nothing, but A* must still return real paths, and find one
    # exactly when there is one: h is never inf, so A* never gives up early.
    g, dist, edges = random_graph
    v = unit_vectors(np.random.default_rng(4).normal(size=(g.num_nodes, 8)))
    h = Embedding(v, scale=5)
    for s in range(g.num_nodes):
        for t in range(g.num_nodes):
            r = astar(g, s, t, h)
            assert r.found == (not np.isinf(dist[s, t]))
            if r.found:
                assert r.path[0] == s and r.path[-1] == t
                assert all((a, b) in edges for a, b in pairwise(r.path))
                assert r.hops >= dist[s, t]  # never shorter than the shortest path


def misleading_graph():
    """A short way 0 -> 1 -> 4 through an article that looks unrelated to the goal 4,
    and a long way 0 -> 2 -> 3 -> 5 -> 4 through articles that look just like it."""
    sources = [0, 1, 0, 2, 3, 5]
    targets = [1, 4, 2, 3, 5, 4]
    g = Graph.from_edges(range(6), [str(i) for i in range(6)], sources, targets)
    goal_like, opposite, neutral = [1, 0], [-1, 0], [0, 1]
    v = unit_vectors([neutral, opposite, goal_like, goal_like, goal_like, goal_like])
    return g, v


def test_large_scale_can_give_a_longer_path():
    # Inadmissible: trusting the meaning too much follows the long, similar-looking way
    g, v = misleading_graph()
    assert astar(g, 0, 4, Embedding(v, scale=10)).path == [0, 2, 3, 5, 4]


def test_small_scale_finds_the_shortest_path():
    # With h at most 2 * 0.1 = 0.2, the 2 extra clicks of the long way weigh more
    g, v = misleading_graph()
    assert astar(g, 0, 4, Embedding(v, scale=0.1)).path == [0, 1, 4]
