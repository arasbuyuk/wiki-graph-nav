"""Run A* with the title-embedding heuristic on the test pairs, for several scales c.

The heuristic is inadmissible, so a path may be longer than the shortest one: the runner
records it instead of stopping (exact=False). Like run_evaluation.py, it can be stopped
and started again, as finished methods are skipped.

Needs data/processed/simplewiki/title_embeddings.npz from scripts/embed_titles.py.
"""

import time
from pathlib import Path

from wikigraph.evaluation.pairs import load_pairs
from wikigraph.evaluation.runner import always, astar_search, run_all
from wikigraph.graph import Graph
from wikigraph.search import Embedding, load_embeddings

GRAPH = Path("data/processed/simplewiki")
OUT = Path("results/simplewiki")

# Chosen in notebooks/07 on separate calibration goals; greediest first, as it runs fastest
SCALES = (20, 10, 7, 5, 3, 2)


def main() -> None:
    graph = Graph.from_parquet(GRAPH)
    pairs = load_pairs(graph, GRAPH / "pairs.parquet")

    t0 = time.perf_counter()
    vectors = load_embeddings(GRAPH / "title_embeddings.npz", graph)
    print(graph, f"| {pairs.num_rows:,} pairs | vectors loaded in {time.perf_counter() - t0:.1f} s")

    methods = {
        f"embedding-title-c{c}": astar_search(graph, always(Embedding(vectors, scale=c)))
        for c in SCALES
    }
    run_all(methods, pairs, OUT, exact=False)


if __name__ == "__main__":
    main()
