"""ALT heuristic: A* with Landmarks and the Triangle inequality.

After Goldberg & Harrelson, "Computing the Shortest Path: A* Search Meets Graph Theory"
(2005). Before any search, pick a few articles as landmarks and compute, with full BFS
runs, the distance from every landmark to every article and from every article to every
landmark. During the search, the triangle inequality turns those into lower bounds on
the clicks left to the goal.
"""

import numpy as np

from wikigraph.graph import Graph
from wikigraph.search.distances import UNREACHED, bfs_distances

FAR = 255

_AS_FLOAT = np.arange(256, dtype=np.float64)
_AS_FLOAT[FAR] = np.inf


def select_landmarks(
    graph: Graph, reverse: Graph, count: int, method: str = "random", seed: int = 0
) -> np.ndarray:
    """Choose count distinct articles as landmarks.

    random:   uniformly at random.
    degree:   the articles with the most links (in + out): Wikipedia's hubs.
    farthest: start with a random article, then repeatedly add the article that is
              furthest (in clicks from the landmarks) from all landmarks chosen so far.
    """
    n = graph.num_nodes
    if not 1 <= count <= n:
        raise ValueError(f"count must be between 1 and {n}")
    rng = np.random.default_rng(seed)

    if method == "random":
        return np.sort(rng.choice(n, size=count, replace=False))

    if method == "degree":
        degree = np.diff(graph.offsets) + np.diff(reverse.offsets)
        return np.argsort(-degree, kind="stable")[:count]

    if method == "farthest":
        chosen = [int(rng.integers(n))]
        nearest = _as_float(bfs_distances(graph, chosen[0]))
        while len(chosen) < count:
            candidates = nearest.copy()
            candidates[chosen] = -1
            candidates[np.isinf(candidates)] = -1
            best = candidates.max()
            if best < 0:
                pick = int(rng.choice(np.setdiff1d(np.arange(n), chosen)))
            else:
                pick = int(rng.choice(np.flatnonzero(candidates == best)))
            chosen.append(pick)
            nearest = np.minimum(nearest, _as_float(bfs_distances(graph, pick)))
        return np.array(chosen)

    raise ValueError(f"unknown method {method!r}; use 'random', 'degree' or 'farthest'")


class ALT:
    """Lower bounds on the clicks left from the triangle inequality, via landmarks.

    For a landmark L, an article v and the goal t:
        d(L, t) <= d(L, v) + d(v, t)   so   d(v, t) >= d(L, t) - d(L, v)
        d(v, L) <= d(v, t) + d(t, L)   so   d(v, t) >= d(v, L) - d(t, L)
    h(v) is the largest of these bounds over all landmarks (and at least 0).

    Admissible and consistent. Unreachability falls out of the same formulas: if L
    reaches v but not t, then v can't reach t either, and the bound is inf.

    The distance tables are built in __init__, once per graph and set of landmarks
    (2 full BFS runs per landmark). They are stored as uint8, with one row per article:
    nbytes = 2 * articles * landmarks.
    """

    def __init__(self, graph: Graph, reverse: Graph, landmarks: np.ndarray):
        self.landmarks = np.asarray(landmarks, dtype=np.int64)
        if len(self.landmarks) == 0:
            raise ValueError("need at least one landmark")
        n, k = graph.num_nodes, len(self.landmarks)
        self.d_from = np.empty((n, k), dtype=np.uint8)
        self.d_to = np.empty((n, k), dtype=np.uint8)

        for j, landmark in enumerate(self.landmarks):
            self.d_from[:, j] = _as_uint8(bfs_distances(graph, landmark))
            self.d_to[:, j] = _as_uint8(bfs_distances(reverse, landmark))

    @property
    def nbytes(self) -> int:
        """Memory used by the two distance tables."""
        return self.d_from.nbytes + self.d_to.nbytes

    def __call__(self, nodes: np.ndarray, goal: int) -> np.ndarray:
        from_v = _AS_FLOAT[self.d_from[nodes]]  # d(L, v)
        from_t = _AS_FLOAT[self.d_from[goal]]  # d(L, t)
        to_v = _AS_FLOAT[self.d_to[nodes]]  # d(v, L)
        to_t = _AS_FLOAT[self.d_to[goal]]  # d(t, L)

        with np.errstate(invalid="ignore"):
            bounds = np.concatenate([from_t - from_v, to_v - to_t], axis=1)
        bounds[np.isnan(bounds)] = 0
        return np.maximum(bounds.max(axis=1), 0)


def _as_float(dist: np.ndarray) -> np.ndarray:
    """bfs_distances output as floats, with inf instead of UNREACHED."""
    out = dist.astype(np.float64)
    out[dist == UNREACHED] = np.inf
    return out


def _as_uint8(dist: np.ndarray) -> np.ndarray:
    """bfs_distances output as uint8, with FAR instead of UNREACHED."""
    if dist.max() >= FAR:
        raise ValueError(f"distance {dist.max()} doesn't fit in uint8")
    return np.where(dist == UNREACHED, FAR, dist).astype(np.uint8)
