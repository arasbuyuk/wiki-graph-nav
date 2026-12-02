"""Run search methods on the test pairs and record what every single search cost.

A method is a function search(start, goal) -> (SearchResult, backward), where backward
is the work done outside the main search (Perimeter's backward BFS), so that it can be
added to the expansions in a fair comparison.
"""

import time
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv
from tqdm import tqdm

from wikigraph.graph import Graph
from wikigraph.search import SearchResult, astar, bfs, bidirectional_bfs
from wikigraph.search.distances import UNREACHED
from wikigraph.search.heuristics import Heuristic

Search = Callable[[int, int], tuple[SearchResult, int]]


def bfs_search(graph: Graph) -> Search:
    def search(start: int, goal: int) -> tuple[SearchResult, int]:
        return bfs(graph, start, goal), 0

    return search


def bidirectional_search(graph: Graph, reverse: Graph) -> Search:
    def search(start: int, goal: int) -> tuple[SearchResult, int]:
        return bidirectional_bfs(graph, reverse, start, goal), 0

    return search


def astar_search(graph: Graph, make_heuristic: Callable[[], Heuristic]) -> Search:
    """A* with a new heuristic from make_heuristic for every query.

    New per query, so that nothing one query built (a Perimeter for its goal) is reused
    by the next query: every query pays for its own work.
    """

    def search(start: int, goal: int) -> tuple[SearchResult, int]:
        heuristic = make_heuristic()
        result = astar(graph, start, goal, heuristic)
        return result, getattr(heuristic, "backward_visited", 0)

    return search


def always(heuristic: Heuristic) -> Callable[[], Heuristic]:
    """A make_heuristic that hands out the same object every time.

    For heuristics that keep nothing between queries (zero, ALT): building ALT's tables
    once per query would be wasteful, and that cost is measured separately.
    """
    return lambda: heuristic


def run_method(name: str, search: Search, pairs: pa.Table, exact: bool = True) -> pa.Table:
    """Run one method on every pair; one row per pair.

    With exact=True, every result must be a shortest path (or no path where there is
    none), else this fails right away. Use it for BFS and admissible heuristics.
    """
    p = pairs.to_pydict()
    rows = []

    for start, goal, distance in tqdm(
        zip(p["start"], p["goal"], p["distance"], strict=True), total=pairs.num_rows, desc=name
    ):
        t0 = time.perf_counter()
        result, backward = search(start, goal)
        seconds = time.perf_counter() - t0

        hops = result.hops if result.found else UNREACHED
        if exact and hops != distance:
            raise AssertionError(
                f"{name}: {start} -> {goal} took {hops} clicks, shortest is {distance}"
            )

        rows.append(
            {
                "method": name,
                "start": start,
                "goal": goal,
                "distance": distance,
                "hops": hops,
                "expanded": result.expanded,
                "backward": backward,
                "work": result.expanded + backward,
                "seconds": seconds,
            }
        )

    return pa.Table.from_pylist(rows)


def run_all(
    methods: dict[str, Search], pairs: pa.Table, out_dir: str | Path, exact: bool = True
) -> None:
    """Run every method and save one CSV per method, skipping methods already saved.

    So a stopped run can simply be started again. Each CSV is written to a temporary
    name first and renamed when complete, so a run stopped mid-write leaves no file that
    looks finished.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, search in methods.items():
        path = out_dir / f"{name}.csv"
        if path.exists():
            print(f"{name}: already done, skipping")
            continue
        table = run_method(name, search, pairs, exact)
        tmp = path.with_suffix(".tmp")
        pacsv.write_csv(table, tmp)
        tmp.replace(path)
