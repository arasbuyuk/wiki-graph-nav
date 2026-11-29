"""Stage 3: path search between two articles.

Done:
  - BFS baseline (shortest path in clicks, ground truth for evaluation)
  - A* with a pluggable heuristic (so far only the zero heuristic)

TODO:
  - heuristic candidates: landmarks (ALT), embeddings / text similarity, category overlap
"""

from wikigraph.search.astar import astar
from wikigraph.search.bfs import bfs
from wikigraph.search.heuristics import Heuristic, zero_heuristic
from wikigraph.search.result import SearchResult

__all__ = ["Heuristic", "SearchResult", "astar", "bfs", "zero_heuristic"]
