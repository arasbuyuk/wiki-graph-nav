"""Train a small neural network that predicts the clicks from an article to a goal.

Input: the node2vec vectors of the article and the goal (scripts/embed_node2vec.py).
Target: the true number of clicks, from a BFS. Needs the "embed" group (PyTorch):
  uv run --group embed python scripts/train_distance_model.py

The goals it learns from are neither test goals nor the 200 calibration goals of
notebooks 07, 10 and 11, so the calibration grades it on goals it has never seen.
"""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from wikigraph.evaluation.calibration import sample_by_distance
from wikigraph.evaluation.pairs import load_pairs
from wikigraph.graph import Graph
from wikigraph.search.embedding import load_embeddings
from wikigraph.search.learned import LearnedDistance, save_distance_model

GRAPH = Path("data/processed/simplewiki")


def split_goals(graph: Graph, n_train: int, n_val: int, seed: int):
    """Training and validation goals, kept apart from the test and calibration goals."""
    test_goals = load_pairs(graph, GRAPH / "pairs.parquet")["goal"].to_numpy()
    candidates = np.setdiff1d(np.arange(graph.num_nodes), test_goals)
    # exactly as in notebooks 07, 10 and 11, so that we can leave these goals out
    calibration_goals = np.random.default_rng(7).choice(candidates, size=200, replace=False)
    candidates = np.setdiff1d(candidates, calibration_goals)
    goals = np.random.default_rng(seed).choice(candidates, size=n_train + n_val, replace=False)
    return goals[:n_train], goals[n_train:]


class DistanceModel(nn.Module):
    """Pair features -> hidden -> hidden / 2 -> predicted clicks, ReLU between the layers."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        x = torch.cat([u, v, u * v, (u - v).abs()], dim=1)  # same blocks as pair_features
        return self.net(x).squeeze(1)


def as_tensors(sample, device):
    """The article, goal and distance columns of a sample, as tensors on the device."""
    articles = torch.as_tensor(sample["article"].to_numpy().astype(np.int64), device=device)
    goals = torch.as_tensor(sample["goal"].to_numpy().astype(np.int64), device=device)
    distance = torch.as_tensor(sample["distance"].to_numpy().astype(np.float32), device=device)
    return articles, goals, distance


def predict(model, vec, articles, goals, batch_size=65536):
    """The model's predictions for many pairs, in chunks, without training."""
    model.eval()
    with torch.no_grad():
        parts = [
            model(vec[articles[i : i + batch_size]], vec[goals[i : i + batch_size]])
            for i in range(0, len(articles), batch_size)
        ]
    return torch.cat(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vectors", default="node2vec_embeddings.npz")
    parser.add_argument("--train-goals", type=int, default=1000)
    parser.add_argument("--val-goals", type=int, default=100)
    parser.add_argument("--per-distance", type=int, default=300)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="distance_model.npz")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    graph = Graph.from_parquet(GRAPH)
    reverse = graph.reverse()
    vectors = load_embeddings(GRAPH / args.vectors, graph)

    # 1. Training data: BFS distances to goals the calibration never uses
    t0 = time.perf_counter()
    train_goals, val_goals = split_goals(graph, args.train_goals, args.val_goals, args.seed)
    train = sample_by_distance(reverse, train_goals, args.per_distance, seed=args.seed)
    val = sample_by_distance(reverse, val_goals, args.per_distance, seed=args.seed + 1)
    print(
        f"{train.num_rows:,} training rows ({len(train_goals)} goals), "
        f"{val.num_rows:,} validation rows ({len(val_goals)} goals) "
        f"in {time.perf_counter() - t0:.0f} s | device {device}"
    )

    vec = torch.as_tensor(vectors.astype(np.float32), device=device)
    a_train, g_train, d_train = as_tensors(train, device)
    a_val, g_val, d_val = as_tensors(val, device)

    # For comparison: the error of always guessing the average distance
    guess = ((d_val - d_train.mean()) ** 2).mean().item()
    print(f"always guessing the average distance: validation MSE {guess:.3f}")

    # 2. Training
    model = DistanceModel(vectors.shape[1], args.hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()
    best_loss, best_state = float("inf"), None

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        order = torch.randperm(len(a_train)).to(device)  # a new random order every epoch
        for start in range(0, len(order), args.batch_size):
            rows = order[start : start + args.batch_size]
            prediction = model(vec[a_train[rows]], vec[g_train[rows]])
            loss = loss_fn(prediction, d_train[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        val_loss = loss_fn(predict(model, vec, a_val, g_val), d_val)
        note = ""
        if val_loss < best_loss:
            best_loss, best_state, note = val_loss, copy.deepcopy(model.state_dict()), " <- best"
        seconds = time.perf_counter() - t0
        print(f"epoch {epoch:2}: validation MSE {val_loss:.3f} ({seconds:.0f} s){note}")

    model.load_state_dict(best_state)

    # 3. Save as plain numpy: (weights, bias) per layer, weights as (inputs, outputs)
    linear = [m for m in model.net if isinstance(m, nn.Linear)]
    layers = [(m.weight.detach().cpu().numpy().T, m.bias.detach().cpu().numpy()) for m in linear]
    save_distance_model(GRAPH / args.out, layers)
    print(f"saved -> {GRAPH / args.out}")

    # 4. Check: the numpy heuristic gives the same numbers as PyTorch (one validation goal)
    torch_pred = predict(model, vec, a_val, g_val).cpu().numpy()
    articles, goals = a_val.cpu().numpy(), g_val.cpu().numpy()
    rows = goals == goals[0]
    numpy_pred = LearnedDistance(vectors, layers)(articles[rows], int(goals[0]))
    if not np.allclose(numpy_pred, np.maximum(torch_pred[rows], 0), atol=1e-3):
        raise SystemExit("numpy and PyTorch disagree: check pair_features")
    print("numpy forward pass matches PyTorch")

    # 5. A first look: what does it predict for each true distance (validation goals)?
    distance = d_val.cpu().numpy()
    for d in range(1, 9):
        at_d = distance == d
        if at_d.any():
            q25, q50, q75 = np.percentile(torch_pred[at_d], [25, 50, 75])
            print(f"{d} clicks: predicted {q50:.2f} (middle half {q25:.2f}–{q75:.2f})")


if __name__ == "__main__":
    main()
