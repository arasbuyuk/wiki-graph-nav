"""Heuristics for A*: estimates of how many clicks are left to the goal.

A heuristic is a function heuristic(nodes, goal) -> estimates. It gets an array of
article indices and returns one estimate per article, as an array of floats.
np.inf means "this article can't reach the goal at all".

For A* to find shortest paths, a heuristic must never overestimate (be "admissible").
"""

from collections.abc import Callable

import numpy as np

Heuristic = Callable[[np.ndarray, int], np.ndarray]


def zero_heuristic(nodes: np.ndarray, goal: int) -> np.ndarray:
    """Always guesses 0 clicks left. Never wrong, but no help: A* then behaves like BFS."""
    return np.zeros(len(nodes))
