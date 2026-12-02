"""Run every admissible method on the test pairs and save the results as CSV.

Takes hours. It can be stopped and started again: finished methods are skipped.
On a Mac, `caffeinate -i uv run python scripts/run_evaluation.py` keeps it from sleeping.
"""

import time
from functools import partial
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv

from wikigraph.evaluation.pairs import load_pairs
from wikigraph.evaluation.runner import (
    always,
    astar_search,
    bfs_search,
    bidirectional_search,
    run_all,
)
from wikigraph.graph import Graph
from wikigraph.search import ALT, MaxOf, Perimeter, select_landmarks, zero_heuristic

GRAPH = Path("data/processed/simplewiki")
OUT = Path("results/simplewiki")


def main() -> None:
    graph = Graph.from_parquet(GRAPH)
    pairs = load_pairs(graph, GRAPH / "pairs.parquet")
    print(graph, f"| {pairs.num_rows:,} pairs")

    # Preprocessing: built once, reused by every query, so measured on its own
    preprocessing = []

    t0 = time.perf_counter()
    reverse = graph.reverse()
    preprocessing.append(
        {
            "what": "reverse graph",
            "seconds": time.perf_counter() - t0,
            "bytes": reverse.offsets.nbytes + reverse.targets.nbytes,
        }
    )

    alts = {}
    for how in ("random", "degree", "farthest"):
        for count in (4, 8, 16, 32):
            name = f"alt-{how}-{count}"
            t0 = time.perf_counter()
            alts[name] = ALT(graph, reverse, select_landmarks(graph, reverse, count, how))
            seconds = time.perf_counter() - t0
            preprocessing.append({"what": name, "seconds": seconds, "bytes": alts[name].nbytes})
            print(f"built {name} in {seconds:.1f} s")

    OUT.mkdir(parents=True, exist_ok=True)
    pacsv.write_csv(pa.Table.from_pylist(preprocessing), OUT / "preprocessing.csv")

    # The methods, cheapest first, so the first results arrive early
    methods = {"bfs": bfs_search(graph), "bidirectional-bfs": bidirectional_search(graph, reverse)}

    for k in (0, 1, 2):
        methods[f"perimeter-k{k}"] = astar_search(graph, partial(Perimeter, reverse, k))

    first_guess = alts["alt-farthest-16"]  # a guess: change it once the ALT results are in
    methods["max-perimeter-k1-alt-farthest-16"] = astar_search(
        graph, lambda: MaxOf(Perimeter(reverse, 1), first_guess)
    )

    best_alt = alts["alt-degree-32"]  # the best ALT variant in the first run
    methods["max-perimeter-k2-alt-degree-32"] = astar_search(
        graph, lambda: MaxOf(Perimeter(reverse, 2), best_alt)
    )

    for name, alt in alts.items():
        methods[name] = astar_search(graph, always(alt))
    methods["astar-zero"] = astar_search(graph, always(zero_heuristic))

    run_all(methods, pairs, OUT)


if __name__ == "__main__":
    main()
