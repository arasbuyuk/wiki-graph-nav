"""Heuristics for A*: estimates of how many clicks are left to the goal.

A heuristic is a function heuristic(nodes, goal) -> estimates. It gets an array of
article indices and returns one estimate per article, as an array of floats.
np.inf means "this article can't reach the goal at all".

For A* to find shortest paths, a heuristic must never overestimate (be "admissible").
"""

from collections.abc import Callable

import numpy as np

from wikigraph.graph import Graph
from wikigraph.search.distances import UNREACHED, bfs_distances

Heuristic = Callable[[np.ndarray, int], np.ndarray]


def zero_heuristic(nodes: np.ndarray, goal: int) -> np.ndarray:
    """Always guesses 0 clicks left. Never wrong, but no help: A* then behaves like BFS."""
    return np.zeros(len(nodes))


class Perimeter:
    """Simplified perimeter heuristic, after Dillenburg & Nelson, "Perimeter Search" (1994).

    A BFS from the goal on the reversed graph, stopped after k layers, finds every article
    within k clicks of the goal: the area inside the perimeter. There h is the exact
    number of clicks; everywhere else h = k + 1.

    Admissible: an article outside the perimeter needs at least k + 1 clicks.
    Consistent: one click changes the estimate by at most 1.

    Differences from the paper: outside the perimeter we use the plain bound k + 1, as
    Wikipedia has no base heuristic to combine with; and A* is not stopped when it first
    touches the perimeter (the exact h values lead it straight to the goal anyway).

    The perimeter is built once per goal, on the first call with a new goal.
    backward_visited counts the articles that backward search reached, so its cost can
    be added to A*'s expansions in a fair comparison.
    """

    def __init__(self, reverse: Graph, k: int = 1):
        if k < 0:
            raise ValueError("k must be >= 0")
        self.reverse = reverse
        self.k = k
        self.backward_visited = 0
        self._goal: int | None = None
        self._h = np.empty(0)

    def __call__(self, nodes: np.ndarray, goal: int) -> np.ndarray:
        if goal != self._goal:
            self._build(goal)
        return self._h[nodes]

    def _build(self, goal: int) -> None:
        dist = bfs_distances(self.reverse, goal, max_depth=self.k)
        inside = dist != UNREACHED
        complete = dist.max() < self.k
        outside = np.inf if complete else self.k + 1
        self._h = np.where(inside, dist, outside).astype(np.float64)
        self.backward_visited = int(inside.sum())
        self._goal = goal


class MaxOf:
    """The largest estimate of several heuristics, article by article.

    Admissible if every part is: each part's estimate is at most the true distance, so
    the largest one is too. Consistent if every part is consistent. At least as good as
    the best part, as it never estimates less than any of them.

    backward_visited adds up the per-query cost of the parts that have one (Perimeter),
    so in a fair comparison a combination is charged for everything its parts do.
    """

    def __init__(self, *parts: Heuristic):
        if not parts:
            raise ValueError("need at least one heuristic")
        self.parts = parts

    def __call__(self, nodes: np.ndarray, goal: int) -> np.ndarray:
        estimate = self.parts[0](nodes, goal)
        for part in self.parts[1:]:
            estimate = np.maximum(estimate, part(nodes, goal))
        return estimate

    @property
    def backward_visited(self) -> int:
        return sum(getattr(part, "backward_visited", 0) for part in self.parts)
