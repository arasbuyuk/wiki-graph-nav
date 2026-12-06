"""Learned distance: a small neural network estimates the clicks from an article to a goal.

The network is trained offline by scripts/train_distance_model.py (PyTorch, in the "embed"
dependency group) on the node2vec vectors of the article and the goal. This file holds only
what search and calibration need: the forward pass, in plain numpy, so the rest of the
project and CI never have to install PyTorch.
"""

from pathlib import Path

import numpy as np

# One layer of the network: weights of shape (inputs, outputs) and a bias of shape (outputs,)
Layer = tuple[np.ndarray, np.ndarray]


def pair_features(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The network's input for (article, goal) pairs, one row per pair.

    u holds the article vectors and v the goal vectors, both of shape (pairs, dim). The
    four blocks give the network both vectors themselves and two ways of comparing them:
    the element-wise product (its sum is the cosine) and the absolute difference. The
    training script builds exactly the same blocks in the same order.
    """
    return np.concatenate([u, v, u * v, np.abs(u - v)], axis=1)


def save_distance_model(path: str | Path, layers: list[Layer]) -> None:
    """Save every layer's weights and bias, in order, as w0, b0, w1, b1, ..."""
    arrays = {}
    for i, (w, b) in enumerate(layers):
        arrays[f"w{i}"] = np.asarray(w, dtype=np.float32)
        arrays[f"b{i}"] = np.asarray(b, dtype=np.float32)
    np.savez(path, **arrays)


def load_distance_model(path: str | Path) -> list[Layer]:
    """Load the layers saved by save_distance_model, in order."""
    with np.load(path) as f:
        return [(f[f"w{i}"], f[f"b{i}"]) for i in range(len(f.files) // 2)]


class LearnedDistance:
    """Inadmissible heuristic: h = the network's predicted number of clicks to the goal.

    The hidden layers use ReLU (max(x, 0)), the last layer gives one number per pair. That
    number is already in clicks, so unlike Embedding there is no scale c to choose.

    Not admissible: the prediction can be larger than the true distance. Never inf either,
    so on unreachable pairs A* searches everything it can reach, like BFS.
    """

    def __init__(self, vectors: np.ndarray, layers: list[Layer]):
        self.vectors = vectors
        self.layers = layers

    def __call__(self, nodes: np.ndarray, goal: int) -> np.ndarray:
        u = self.vectors[nodes].astype(np.float32)
        v = np.broadcast_to(self.vectors[goal].astype(np.float32), u.shape)
        x = pair_features(u, v)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < len(self.layers) - 1:
                x = np.maximum(x, 0.0)  # ReLU after every layer except the last
        h = np.maximum(x[:, 0].astype(np.float64), 0.0)
        h[nodes == goal] = 0.0
        return h
