"""Learn a node2vec vector for every article from random walks on the link graph.

Needs the optional "embed" dependency group (gensim):
  uv run --group embed python scripts/embed_node2vec.py

Random walks (wikigraph.graph.walks) -> a text file with one walk per line -> word2vec
reads the walks like sentences -> one vector per article. The vectors are saved in the same
format as the title and text vectors, so Embedding and the calibration work unchanged.
"""

import argparse
import logging
import os
import time
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec

from wikigraph.graph import Graph
from wikigraph.graph.walks import random_walks
from wikigraph.search.embedding import normalize, save_embeddings

GRAPH = Path("data/processed/simplewiki")
EXAMPLES = ["Munich", "Banana", "Albert_Einstein", "Pizza"]


def write_walks(walks: np.ndarray, path: Path) -> int:
    """Write one walk per line, article indices separated by spaces, without the -1 padding.

    Returns the number of article tokens written.
    """
    tokens = 0
    with open(path, "w") as f:
        for walk in walks:
            walk = walk[walk >= 0]
            f.write(" ".join(map(str, walk.tolist())) + "\n")
            tokens += len(walk)
    return tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--walks", type=int, default=10, help="walk per article")
    parser.add_argument("--length", type=int, default=40, help="articles per walk")
    parser.add_argument("--dim", type=int, default=128, help="numbers per vector")
    parser.add_argument("--window", type=int, default=10, help="context size on each side")
    parser.add_argument("--epochs", type=int, default=1, help="passes over all walks")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=GRAPH / "node2vec_embeddings.npz")
    args = parser.parse_args()

    graph = Graph.from_parquet(GRAPH)
    print(graph)

    # 1. Random walks
    t0 = time.perf_counter()
    walks = random_walks(graph, args.walks, args.length, seed=args.seed)
    steps = (walks >= 0).sum(axis=1)
    print(
        f"{len(walks):,} walks in {time.perf_counter() - t0:.0f} s | "
        f"median {np.median(steps):.0f} articles per walk, "
        f"{np.mean(steps < args.length):.1%} stopped at a dead end"
    )

    # 2. One walk per line, so that gensim can read the file itself (see corpus_file below)
    corpus = GRAPH / "walks.txt"
    t0 = time.perf_counter()
    tokens = write_walks(walks, corpus)
    del walks
    print(f"{tokens:,} tokens -> {corpus} in {time.perf_counter() - t0:.0f} s")

    # 3. word2vec on the walks. gensim reports its progress through logging.
    logging.basicConfig(format="%(asctime)s %(message)s", level=logging.INFO)
    t0 = time.perf_counter()
    model = Word2Vec(
        corpus_file=str(corpus),
        vector_size=args.dim,
        window=args.window,
        sg=1,  # skip-gram: from an article, predict the articles around it
        negative=5,  # per real pair, 5 random articles that should NOT be similar
        min_count=1,  # keep every article, even one that appears only once
        epochs=args.epochs,
        workers=os.cpu_count(),
        seed=args.seed,
    )
    logging.getLogger().setLevel(logging.WARNING)
    print(f"trained in {time.perf_counter() - t0:.0f} s")

    # 4. gensim stores the articles in its own order (most frequent first).
    #    Put them back so that row i = article index i, as save_embeddings expects.
    keys = np.array([int(k) for k in model.wv.index_to_key])
    if len(keys) != graph.num_nodes:
        raise SystemExit(f"{len(keys):,} vectors for {graph.num_nodes:,} articles")
    vectors = np.empty((graph.num_nodes, args.dim), dtype=np.float32)
    vectors[keys] = model.wv.vectors
    if not np.isfinite(vectors).all():
        raise SystemExit("some vectors contain NaN or inf: training went wrong")

    save_embeddings(args.out, graph.page_ids, vectors)
    print(f"saved -> {args.out} ({args.out.stat().st_size / 1e6:.0f} MB)")

    # Sanity check: the nearest articles should be closely linked to the example
    unit = normalize(vectors)
    for title in EXAMPLES:
        try:
            i = graph.index_of(title)
        except KeyError:
            continue
        similarity = unit @ unit[i]
        similarity[i] = -np.inf
        best = similarity.argsort()[::-1][:5]
        near = ", ".join(f"{graph.title(j)} ({similarity[j]:.2f})" for j in best)
        print(f"{title}: {near}")


if __name__ == "__main__":
    main()
