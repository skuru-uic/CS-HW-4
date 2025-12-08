from typing import Tuple, Dict
import numpy as np


def topk_accuracy(probs: np.ndarray, labels: np.ndarray, k: int = 1) -> float:
    """
    probs: (N, K)
    labels: (N,)
    """
    topk = np.argsort(-probs, axis=1)[:, :k]
    correct = 0
    for i in range(probs.shape[0]):
        if labels[i] in topk[i]:
            correct += 1
    return correct / probs.shape[0]


def top1_top5_accuracy(probs: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    top1 = topk_accuracy(probs, labels, k=1)
    top5 = topk_accuracy(probs, labels, k=5)
    return top1, top5


def size_and_coverage_from_sets(
    sets: "list[np.ndarray]", labels: np.ndarray
) -> Tuple[float, float]:
    """
    Given a list of prediction sets and true labels,
    return (coverage, average set size).
    """
    n = len(sets)
    correct = 0
    total_size = 0.0
    for i in range(n):
        S = sets[i]
        total_size += len(S)
        if labels[i] in S:
            correct += 1
    coverage = correct / n
    avg_size = total_size / n
    return coverage, avg_size


def difficulty_bins_from_probs(
    probs: np.ndarray,
    labels: np.ndarray,
    bin_edges: "list[tuple[int, int]]" = None,
) -> Dict[str, np.ndarray]:
    """
    Compute ranks of the true label for each example,
    and map them into difficulty bins.

    Returns a dict containing:
    {
      "rank": ranks,
      "bin_index": bin_idx
    }
    """
    N, K = probs.shape
    if bin_edges is None:
        bin_edges = [(1, 1), (2, 3), (4, 6), (7, 10), (11, 100), (101, 1000)]

    ranks = np.zeros(N, dtype=int)
    for i in range(N):
        p = probs[i]
        sorted_idx = np.argsort(-p)
        pos = np.where(sorted_idx == labels[i])[0][0]
        ranks[i] = pos + 1  # 1-based rank

    bin_idx = np.full(N, -1, dtype=int)
    for b, (lo, hi) in enumerate(bin_edges):
        mask = (ranks >= lo) & (ranks <= hi)
        bin_idx[mask] = b

    return {"rank": ranks, "bin_index": bin_idx, "bins": bin_edges}
