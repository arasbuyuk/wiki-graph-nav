"""The evaluation runner. random_graph comes from conftest.py."""

from functools import partial

import pyarrow as pa
import pyarrow.csv as pacsv
import pytest

from wikigraph.evaluation.pairs import sample_pairs
from wikigraph.evaluation.runner import (
    always,
    astar_search,
    bfs_search,
    bidirectional_search,
    run_all,
    run_method,
)
from wikigraph.search import Perimeter, SearchResult, zero_heuristic
from wikigraph.search.distances import UNREACHED


def test_one_row_per_pair_with_the_true_distances(random_graph):
    g, _, _ = random_graph
    pairs = sample_pairs(g, 15)
    table = run_method("bfs", bfs_search(g), pairs)
    assert table.num_rows == pairs.num_rows
    assert table["start"].to_pylist() == pairs["start"].to_pylist()
    assert table["hops"].to_pylist() == pairs["distance"].to_pylist()  # exact=True passed
    assert set(table["method"].to_pylist()) == {"bfs"}
    assert min(table["seconds"].to_pylist()) >= 0


def test_bidirectional_search_passes_the_exact_check(random_graph):
    g, _, _ = random_graph
    pairs = sample_pairs(g, 15)
    table = run_method("bidi", bidirectional_search(g, g.reverse()), pairs)
    assert table["hops"].to_pylist() == pairs["distance"].to_pylist()
    assert set(table["backward"].to_pylist()) == {0}  # both sides are counted in expanded


def test_work_is_expanded_plus_backward(random_graph):
    g, _, _ = random_graph
    pairs = sample_pairs(g, 15)
    table = run_method("p1", astar_search(g, partial(Perimeter, g.reverse(), 1)), pairs)
    rows = table.to_pylist()
    assert all(r["work"] == r["expanded"] + r["backward"] for r in rows)
    assert any(r["backward"] > 0 for r in rows)


def test_every_query_pays_for_its_own_perimeter(random_graph):
    g, _, _ = random_graph
    first = sample_pairs(g, 1).slice(0, 1).to_pylist()[0]
    same_goal_twice = pa.Table.from_pylist([first, first])
    table = run_method("p1", astar_search(g, partial(Perimeter, g.reverse(), 1)), same_goal_twice)
    backward = table["backward"].to_pylist()
    assert backward[0] == backward[1] > 0  # the second query did not get it for free


def test_always_hands_out_the_same_object():
    make = always(zero_heuristic)
    assert make() is make() is zero_heuristic


def test_exact_catches_a_wrong_answer(random_graph):
    g, _, _ = random_graph
    pairs = sample_pairs(g, 5)

    def never_finds_anything(start, goal):
        return SearchResult(path=None, expanded=0), 0

    with pytest.raises(AssertionError, match="shortest is"):
        run_method("broken", never_finds_anything, pairs)
    table = run_method("broken", never_finds_anything, pairs, exact=False)
    assert set(table["hops"].to_pylist()) == {UNREACHED}


def test_run_all_writes_one_csv_per_method_and_skips_finished_ones(random_graph, tmp_path):
    g, _, _ = random_graph
    pairs = sample_pairs(g, 10)
    methods = {"bfs": bfs_search(g), "zero": astar_search(g, always(zero_heuristic))}

    (tmp_path / "bfs.csv").write_text("left alone\n")  # as if bfs had finished earlier
    run_all(methods, pairs, tmp_path)

    assert (tmp_path / "bfs.csv").read_text() == "left alone\n"
    zero = pacsv.read_csv(tmp_path / "zero.csv")
    assert zero.num_rows == pairs.num_rows
    assert zero["hops"].to_pylist() == pairs["distance"].to_pylist()
    assert not list(tmp_path.glob("*.tmp"))
