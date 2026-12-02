"""Test pairs for the evaluation: a fixed, reproducible set of (start, goal) queries.

Every search method is run on the same pairs, so their numbers can be compared. Each
pair stores its true distance (from a full BFS), which is what every path is checked
against later.
"""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from wikigraph.graph import Graph
from wikigraph.search.distances import UNREACHED, bfs_distances


def sample_pairs(graph: Graph, n_reachable: int, seed: int = 0) -> pa.Table:
    """Draw random (start, goal) pairs until n_reachable of them have a path.

    Start and goal are drawn independently and uniformly from all articles, skipping
    start == goal. Pairs without a path are kept too, with distance = UNREACHED. They come
    from the same draws, so their share is the real share of unreachable pairs.

    The same graph and seed always give the same pairs.
    """
    if n_reachable < 1:
        raise ValueError("n_reachable must be >= 1")

    rng = np.random.default_rng(seed)
    max_draws = 100 * n_reachable
    starts, goals, distances = [], [], []
    reachable = 0

    for _ in range(max_draws):
        start, goal = (int(i) for i in rng.integers(graph.num_nodes, size=2))
        if start == goal:
            continue
        d = int(bfs_distances(graph, start)[goal])
        starts.append(start)
        goals.append(goal)
        distances.append(d)
        if d != UNREACHED:
            reachable += 1
            if reachable == n_reachable:
                break

    else:
        raise RuntimeError(f"found only {reachable} reachable pairs in {max_draws} draws")

    return pa.table(
        {
            "start": pa.array(starts, pa.int32()),
            "goal": pa.array(goals, pa.int32()),
            "start_title": [graph.title(i) for i in starts],
            "goal_title": [graph.title(i) for i in goals],
            "distance": pa.array(distances, pa.int32()),
        }
    )


def save_pairs(pairs: pa.Table, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pairs, path)


def load_pairs(graph: Graph, path: str | Path) -> pa.Table:
    """Read pairs saved by save_pairs, checking that they belong to this graph.

    The indices only mean something for the graph they were drawn from. If the graph was
    rebuilt from a different dump, the titles no longer match and this fails loudly
    instead of silently measuring the wrong pairs.
    """
    pairs = pq.read_table(path)
    for index_col, title_col in (("start", "start_title"), ("goal", "goal_title")):
        indices = pairs[index_col].to_pylist()
        titles = pairs[title_col].to_pylist()
        for i, title in zip(indices, titles, strict=True):
            if not 0 <= i < graph.num_nodes or graph.title(i) != title:
                raise ValueError(f"{path} was made for a different graph ({title!r})")
    return pairs
