"""Stage 3: path search between two articles.

Done:
  - BFS baseline (shortest path in clicks, ground truth for evaluation)
  - A* with a pluggable heuristic
  - admissible heuristics: perimeter (exact near the goal), ALT (landmarks)
  - bidirectional BFS (the fair baseline for the perimeter heuristic)
  - inadmissible heuristic: title embeddings

TODO:
  - embeddings of the article text (opening_text), category overlap
"""

from wikigraph.search.astar import astar
from wikigraph.search.bfs import bfs
from wikigraph.search.bidirectional import bidirectional_bfs
from wikigraph.search.embedding import Embedding, load_embeddings
from wikigraph.search.heuristics import Heuristic, MaxOf, Perimeter, zero_heuristic
from wikigraph.search.landmarks import ALT, select_landmarks
from wikigraph.search.result import SearchResult

__all__ = [
    "ALT",
    "Heuristic",
    "Perimeter",
    "SearchResult",
    "astar",
    "bfs",
    "select_landmarks",
    "zero_heuristic",
    "MaxOf",
    "bidirectional_bfs",
    "Embedding",
    "load_embeddings",
]
