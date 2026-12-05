"""The learned-distance heuristic: input features, forward pass, saving and loading."""

import numpy as np

from wikigraph.search.learned import (
    LearnedDistance,
    load_distance_model,
    pair_features,
    save_distance_model,
)

DIM = 4


def unit_vectors(n: int, seed: int = 0) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=(n, DIM))
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def test_pair_features_blocks():
    u = np.array([[1.0, -2.0]])
    v = np.array([[3.0, 1.0]])
    # u, v, u * v, |u - v|
    assert pair_features(u, v).tolist() == [[1, -2, 3, 1, 3, -2, 2, 3]]


def test_one_layer_can_read_the_cosine():
    # weight 1 on the u * v block and 0 elsewhere: the output is the dot product = cosine
    vectors = unit_vectors(6)
    w = np.zeros((4 * DIM, 1), dtype=np.float32)
    w[2 * DIM : 3 * DIM] = 1
    h = LearnedDistance(vectors, [(w, np.zeros(1, dtype=np.float32))])
    nodes = np.arange(5)
    cosine = vectors[nodes] @ vectors[5]
    assert np.allclose(h(nodes, 5), np.maximum(cosine, 0), atol=1e-6)


def test_relu_between_layers():
    # Layer 1 outputs u[0] and -u[0], ReLU keeps only the positive one, layer 2 adds both:
    # max(u[0], 0) + max(-u[0], 0) = |u[0]|. Without the ReLU it would be u[0] - u[0] = 0.
    vectors = np.array([[-0.6, 0.8, 0, 0], [0.6, 0.8, 0, 0], [1, 0, 0, 0]], dtype=np.float32)
    w1 = np.zeros((4 * DIM, 2), dtype=np.float32)
    w1[0, 0], w1[0, 1] = 1, -1
    w2 = np.ones((2, 1), dtype=np.float32)
    layers = [(w1, np.zeros(2, dtype=np.float32)), (w2, np.zeros(1, dtype=np.float32))]
    h = LearnedDistance(vectors, layers)
    assert np.allclose(h(np.array([0, 1]), 2), [0.6, 0.6])


def test_never_negative_and_zero_at_goal():
    vectors = unit_vectors(5)
    w = np.zeros((4 * DIM, 1), dtype=np.float32)
    always_minus_one = LearnedDistance(vectors, [(w, np.array([-1.0], dtype=np.float32))])
    assert np.array_equal(always_minus_one(np.arange(5), 2), np.zeros(5))
    always_three = LearnedDistance(vectors, [(w, np.array([3.0], dtype=np.float32))])
    assert always_three(np.arange(5), 2).tolist() == [3, 3, 0, 3, 3]


def test_save_and_load_round_trip(tmp_path):
    rng = np.random.default_rng(1)
    layers = [
        (rng.normal(size=(16, 8)).astype(np.float32), rng.normal(size=8).astype(np.float32)),
        (rng.normal(size=(8, 1)).astype(np.float32), rng.normal(size=1).astype(np.float32)),
    ]
    save_distance_model(tmp_path / "model.npz", layers)
    loaded = load_distance_model(tmp_path / "model.npz")
    assert len(loaded) == 2
    for (w, b), (w2, b2) in zip(layers, loaded, strict=True):
        assert np.array_equal(w, w2)
        assert np.array_equal(b, b2)
