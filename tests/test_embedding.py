"""Saving and loading article embeddings."""

import numpy as np
import pytest

from wikigraph.graph import Graph
from wikigraph.search.embedding import (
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
