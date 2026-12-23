# wiki-graph-nav: finding paths through Wikipedia with A\*

[![CI](https://github.com/arasbuyuk/wiki-graph-nav/actions/workflows/ci.yml/badge.svg)](https://github.com/arasbuyuk/wiki-graph-nav/actions/workflows/ci.yml)

How do you get from one Wikipedia article to another by clicking only links, in as few clicks as
possible? This project turns the raw Wikipedia dumps into a link graph and compares ways to search
it: plain BFS, A\* with provably correct heuristics, and A\* guided by text embeddings, graph
embeddings and a small neural network.

**In short**

- Data pipeline from Wikipedia's SQL dumps to a compact in-memory graph:
  **286,136 articles and 13 million links** (Simple English Wikipedia).
- **28 search configurations** compared on the same 1,170 article pairs.
- A small neural network trained to predict click distance lets A\* look at **72× fewer articles**
  than BFS (median), and it still finds a shortest path for 94.5% of the pairs.
- When the whole graph is in memory, a classic algorithm wins: bidirectional BFS answers in 0.3 ms.

> **Status:** work in progress, for the practical course *Data Engineering* at the Technical
> University of Munich (winter semester 2026/27). Next: scaling up to the full English Wikipedia.

## Results

Medians over the 1,000 test pairs that have a path, measured on a MacBook Air. *Articles examined*
is how many articles the search had to look at before it found a path.

| Method | Articles examined | Time | Shortest path found |
|---|---:|---:|---:|
| BFS (baseline) | 23,918 | 74.8 ms | 100% |
| Bidirectional BFS | **109** | **0.3 ms** | 100% |
| A\* + Perimeter (k = 2) | 505 | 1.1 ms | 100% |
| A\* + ALT (32 landmarks) | 1,913 | 28.0 ms | 100% |
| A\* + title similarity (c = 5) | 3,833 | 53.7 ms | 86.6% |
| A\* + neural network on text embeddings | 520 | 95.8 ms | 92.3% |
| A\* + neural network on node2vec embeddings | 334 | 35.7 ms | 94.5% |

![Median articles examined by distance between the two articles, for six methods](results/simplewiki/figures/learned_work_by_distance.png)

**What I learned**

1. **The best method depends on what you can see.** With the whole graph in memory, bidirectional
   BFS is the best choice. If you can only follow links forward, as when crawling live pages, it
   cannot be used, and every article examined is a page download. There, the text-based network is
   the best method tested: 46× fewer articles than BFS.
2. **Similar meaning is not the same as few clicks.** Cosine similarity tells near articles from far
   ones only close to the goal. From about 5 clicks away it is no better than a coin flip, for
   titles, text and node2vec alike.
3. **The information was in the embeddings; cosine similarity could not read it.** A small network
   on the same node2vec vectors raises the rank correlation with the true distance from 0.35 to 0.79.
4. **Fewer steps are not always faster.** The networks save many steps, but each step costs more,
   so the time gain over BFS is much smaller than the gain in articles examined.

**Limitations:** all results are for Simple English Wikipedia. The networks were trained on
distances in this same graph (with different goal articles), so how well they work on unseen
articles is not tested yet. On pairs more than 5 clicks apart they lose their lead over ALT.

## How it works

```mermaid
flowchart LR
    A[Wikipedia<br/>SQL dumps] --> B[Ingest<br/>parse, resolve redirects]
    B --> C[(pages.parquet<br/>edges.parquet)]
    C --> D[Graph<br/>CSR arrays]
    D --> E[Search<br/>BFS, A*]
    F[Heuristics<br/>landmarks, embeddings,<br/>neural network] --> E
    E --> G[Evaluation<br/>1,170 fixed pairs]
```

| Stage | Package | What it does |
|---|---|---|
| Ingest | `wikigraph.ingest` | Reads the compressed SQL dumps, resolves redirects and writes clean Parquet files |
| Graph | `wikigraph.graph` | Stores the links as CSR (Compressed Sparse Row): two NumPy arrays instead of millions of Python objects |
| Search | `wikigraph.search` | BFS, bidirectional BFS, and A\* that accepts any heuristic |
| Evaluation | `wikigraph.evaluation` | Draws fixed test pairs, runs every method on them and saves one CSV per method |

A **heuristic** estimates how many clicks are left to the goal, and A\* examines the most promising
article first. If the heuristic never overestimates (it is *admissible*), the path found is
guaranteed to be a shortest one.

| Heuristic | Idea | Shortest path guaranteed? |
|---|---|---|
| Perimeter | Exact distances within k clicks of the goal, a lower bound elsewhere | Yes |
| ALT | Precomputed distances to landmark articles and the triangle inequality | Yes |
| MaxOf | The largest estimate of several heuristics | Yes, if every part is admissible |
| Embedding | Cosine distance between two article vectors, times a scale c | No |
| Learned distance | A small neural network predicts the clicks from two article vectors | No |

To keep the comparison fair, scales and models are chosen on goal articles that are not in the test
set. The rules for which embedding ideas get a full evaluation were fixed before looking at the results.

## Getting started

You need [uv](https://docs.astral.sh/uv/), which also installs the right Python version (3.12).

```bash
git clone https://github.com/arasbuyuk/wiki-graph-nav.git
cd wiki-graph-nav
uv sync            # create the environment and install everything
uv run pytest      # run the tests
```

Download the dumps and build the graph:

```bash
uv run python scripts/download_data.py    # Simple English Wikipedia -> data/raw/
uv run python scripts/build_graph.py      # -> data/processed/simplewiki/
```

Find a path. Save this as `example.py` and run it with `uv run python example.py`:

```python
from wikigraph.graph import Graph
from wikigraph.search import ALT, astar, select_landmarks

graph = Graph.from_parquet("data/processed/simplewiki")
reverse = graph.reverse()

landmarks = select_landmarks(graph, reverse, count=32, method="degree")
heuristic = ALT(graph, reverse, landmarks)

result = astar(graph, graph.index_of("Pizza"), graph.index_of("Albert Einstein"), heuristic)
if result.found:
    print(" -> ".join(graph.title(i) for i in result.path))
    print(f"{result.hops} clicks, {result.expanded} articles examined")
```

Output:

```
Pizza -> Germany -> Albert_Einstein
2 clicks, 39 articles examined
```

ALT never overestimates, so no shorter path exists in this graph.

<details>
<summary><b>Reproduce the evaluation</b></summary>

The results are already in `results/simplewiki/`, and the scripts skip every method that has a CSV
there. To run a method again, delete its CSV first. The full evaluation takes hours. A newer dump
gives a slightly different graph, so the numbers will differ a little.

```bash
# BFS, bidirectional BFS and the admissible heuristics
uv run python scripts/make_pairs.py
uv run python scripts/run_evaluation.py

# Title embeddings
uv run --group embed python scripts/embed_titles.py
uv run python scripts/run_embedding_evaluation.py

# Text embeddings. For the date, pick a folder that contains _SUCCESS from
# https://dumps.wikimedia.org/other/cirrus_search_index/
uv run python scripts/download_data.py --cirrus 20261129
uv run python scripts/build_texts.py
uv run --group embed python scripts/embed_texts.py

# node2vec embeddings
uv run --group embed python scripts/embed_node2vec.py

# Train both networks, then evaluate them
uv run --group embed python scripts/train_distance_model.py
uv run --group embed python scripts/train_distance_model.py --vectors text_embeddings.npz --out distance_model_text.npz
uv run python scripts/run_learned_evaluation.py
```

</details>

## Project structure

```
src/wikigraph/    the package: ingest, graph, search, evaluation
scripts/          command-line steps: download, build, embed, train, evaluate
notebooks/        exploration and analysis, numbered in the order they were made
results/          one CSV per method, and the figures
tests/            pytest suite, run by CI on every pull request
data/             dumps and processed files (local only, not in git)
```

For the full analysis, start with these notebooks:
[06 (exact methods)](notebooks/06-ab-evaluation-results.ipynb),
[12 (training the networks)](notebooks/12-ab-learned-distance-calibration.ipynb) and
[13 (final comparison)](notebooks/13-ab-learned-distance-results.ipynb).
Their outputs are not stored in git; the figures are in `results/simplewiki/figures/`.

## Built with

Python, NumPy, PyArrow, PyTorch, sentence-transformers, gensim, pandas, Matplotlib, pytest, Ruff,
uv, GitHub Actions

## Author

Aras Büyük, B.Sc. Informatics student at the Technical University of Munich
