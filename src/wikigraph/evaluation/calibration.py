"""How well does a heuristic's estimate track the true number of clicks to the goal?

Used to choose the scale of inadmissible heuristics, and to measure how often any
heuristic overestimates, instead of assuming it.
"""

import numpy as np
import pyarrow as pa

from wikigraph.graph import Graph
from wikigraph.search.distances import bfs_distances
from wikigraph.search.heuristics import Heuristic


def sample_by_distance(reverse: Graph, goals, per_distance: int, seed: int = 0) -> pa.Table:
    """For every goal, up to per_distance random articles from each distance layer.

    Distances are clicks *to* the goal, so reverse must be graph.reverse(). The goal
    itself and articles that can't reach it are left out: there is no true distance to
    compare an estimate with.

    Sampled per layer, not uniformly: almost all articles are 4-6 clicks from any goal,
    so a uniform sample would hardly contain the few articles 1-2 clicks away, and
    those are exactly where a wrong estimate sends A* the wrong way.

    The same reverse graph, goals and seed always give the same sample.
    """
    if per_distance < 1:
        raise ValueError("per_distance must be >= 1")

    rng = np.random.default_rng(seed)
    goal_col, article_col, distance_col = [], [], []

    for goal in goals:
        dist = bfs_distances(reverse, int(goal))
        for d in range(1, int(dist.max()) + 1):
            layer = np.flatnonzero(dist == d)  # every article exactly d clicks away
            if len(layer) > per_distance:
                layer = rng.choice(layer, per_distance, replace=False)
            goal_col.append(np.full(len(layer), goal))
            article_col.append(layer)
            distance_col.append(np.full(len(layer), d))

    def column(parts: list) -> pa.Array:
        values = np.concatenate(parts) if parts else np.empty(0)
        return pa.array(values.astype(np.int32))

    return pa.table(
        {
            "goal": column(goal_col),
            "article": column(article_col),
            "distance": column(distance_col),
        }
    )


def add_estimates(sample: pa.Table, heuristic: Heuristic, name: str = "h") -> pa.Table:
    """Add a column with the heuristic's estimate for every row of the sample.

    A heuristic answers for one goal at a time, so the rows are handled goal by goal
    and the estimates written back in the sample's own row order.
    """
    goals = sample["goal"].to_numpy()
    articles = sample["article"].to_numpy()
    estimates = np.empty(len(articles), dtype=np.float64)

    for goal in np.unique(goals):
        rows = np.flatnonzero(goals == goal)
        estimates[rows] = heuristic(articles[rows], int(goal))

    return sample.append_column(name, pa.array(estimates))


def p_nearer_first(sample: pa.Table, column: str, near: int, far: int) -> float:
    """How often the heuristic gives the nearer article the smaller estimate.

    For every goal, every article `near` clicks away is compared with every article
    `far` clicks away; a tie counts as half. 1.0 = always ranks them right, 0.5 = no
    better than a coin flip. Averaged over the goals that have both layers, because A*
    only ever compares articles for the same goal.
    """
    if near >= far:
        raise ValueError("near must be smaller than far")

    goals = sample["goal"].to_numpy()
    distance = sample["distance"].to_numpy()
    h = sample[column].to_numpy()
    per_goal = []

    for goal in np.unique(goals):
        mine = goals == goal
        x = h[mine & (distance == near)]
        y = h[mine & (distance == far)]
        if len(x) == 0 or len(y) == 0:
            continue
        # every x against every y at once: shape (len(x), len(y))
        right = (x[:, None] < y[None, :]).mean()
        ties = (x[:, None] == y[None, :]).mean()
        per_goal.append(right + 0.5 * ties)

    if not per_goal:
        raise ValueError(f"no goal has articles at both distance {near} and {far}")
    return float(np.mean(per_goal))
