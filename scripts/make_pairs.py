"""Draw the fixed test pairs for the evaluation and save them next to the graph."""

import time
from collections import Counter
from pathlib import Path

from wikigraph.evaluation.pairs import sample_pairs, save_pairs
from wikigraph.graph import Graph
from wikigraph.search.distances import UNREACHED

GRAPH = Path("data/processed/simplewiki")
OUT = GRAPH / "pairs.parquet"
N_REACHABLE = 1000
SEED = 42


def main() -> None:
    graph = Graph.from_parquet(GRAPH)
    print(graph)

    t0 = time.perf_counter()
    pairs = sample_pairs(graph, N_REACHABLE, SEED)
    print(f"drew {pairs.num_rows:,} pairs in {time.perf_counter() - t0:.1f} s")

    counts = Counter(pairs.column("distance").to_pylist())
    unreachable = counts.pop(UNREACHED, 0)
    print(f"  unreachable: {unreachable:,} ({unreachable / pairs.num_rows:.1%})")
    for d in sorted(counts):
        print(f"  distance {d}: {counts[d]:>5,}")

    save_pairs(pairs, OUT)
    print(f"  -> wrote {OUT}")


if __name__ == "__main__":
    main()
