"""Run A* with the learned-distance heuristics on the test pairs.

Both are inadmissible, so a path may be longer than the shortest one: the runner records it
instead of stopping (exact=False). Like run_evaluation.py, it can be stopped and started
again, as finished methods are skipped.

Needs the node2vec and text vectors and the two models from scripts/train_distance_model.py.
"""

import time
from pathlib import Path

from wikigraph.evaluation.pairs import load_pairs
from wikigraph.evaluation.runner import always, astar_search, run_all
from wikigraph.graph import Graph
from wikigraph.search.embedding import load_embeddings
from wikigraph.search.learned import LearnedDistance, load_distance_model

GRAPH = Path("data/processed/simplewiki")
OUT = Path("results/simplewiki")

# method name -> (vector file, model file). node2vec first: its network is 3x smaller, so it
# finishes sooner.

MODELS = {
    "learned-node2vec": ("node2vec_embeddings.npz", "distance_model.npz"),
    "learned-text": ("text_embeddings.npz", "distance_model_text.npz"),
}


def main() -> None:
    graph = Graph.from_parquet(GRAPH)
    pairs = load_pairs(graph, GRAPH / "pairs.parquet")

    methods = {}
    for name, (vector_file, model_file) in MODELS.items():
        t0 = time.perf_counter()
        vectors = load_embeddings(GRAPH / vector_file, graph)
        heuristic = LearnedDistance(vectors, load_distance_model(GRAPH / model_file))
        methods[name] = astar_search(graph, always(heuristic))
        print(f"{name}: loaded in {time.perf_counter() - t0:.1f} s")

    print(graph, f"| {pairs.num_rows:,} pairs")
    run_all(methods, pairs, OUT, exact=False)


if __name__ == "__main__":
    main()
