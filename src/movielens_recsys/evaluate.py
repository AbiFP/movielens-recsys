from collections.abc import Hashable, Iterable
from numbers import Integral

import numpy as np


def recall_at_k(
    recommended: Iterable[Hashable], relevant: Iterable[Hashable], k: int
) -> float:
    """Return the fraction of relevant items found among the unique top-k recommendations."""
    if isinstance(k, bool) or not isinstance(k, Integral) or k <= 0:
        raise ValueError("k must be a positive integer")

    relevant_items = set(relevant)
    if not relevant_items:
        return 0.0

    top_k = list(dict.fromkeys(recommended))[:k]
    return len(set(top_k) & relevant_items) / len(relevant_items)


def recall_at_k_truncated(
    recommended: Iterable[Hashable], relevant: Iterable[Hashable], k: int
) -> float:
    """Return recall normalized by at most k relevant items, removing the recall ceiling."""
    if isinstance(k, bool) or not isinstance(k, Integral) or k <= 0:
        raise ValueError("k must be a positive integer")

    relevant_items = set(relevant)
    denominator = min(k, len(relevant_items))
    if denominator == 0:
        return 0.0

    top_k = list(dict.fromkeys(recommended))[:k]
    return len(set(top_k) & relevant_items) / denominator


def ndcg_at_k(
    recommended: Iterable[Hashable], relevant: Iterable[Hashable], k: int
) -> float:
    """Return binary normalized discounted cumulative gain at k."""
    if isinstance(k, bool) or not isinstance(k, Integral) or k <= 0:
        raise ValueError("k must be a positive integer")

    relevant_items = set(relevant)
    if not relevant_items:
        return 0.0

    top_k = list(dict.fromkeys(recommended))[:k]
    dcg = sum(
        1 / np.log2(rank + 2)
        for rank, item in enumerate(top_k)
        if item in relevant_items
    )
    ideal_dcg = sum(1 / np.log2(rank + 2) for rank in range(min(k, len(relevant_items))))
    return float(dcg / ideal_dcg)


def bootstrap_ci(
    values: Iterable[float], n_boot: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """Return a 95% percentile bootstrap confidence interval for the mean."""
    if isinstance(n_boot, bool) or not isinstance(n_boot, Integral) or n_boot <= 0:
        raise ValueError("n_boot must be a positive integer")

    samples = np.asarray(list(values), dtype=float)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("values must be a non-empty one-dimensional sequence")
    if not np.isfinite(samples).all():
        raise ValueError("values must contain only finite numbers")

    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        user_indices = rng.choice(samples.size, size=samples.size, replace=True)
        bootstrap_means[index] = samples[user_indices].mean()

    lower, upper = np.percentile(bootstrap_means, [2.5, 97.5])
    return float(lower), float(upper)


def paired_bootstrap(
    a: Iterable[float],
    b: Iterable[float],
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """Return a 95% bootstrap confidence interval for the paired mean difference a - b."""
    a_values = np.asarray(list(a), dtype=float)
    b_values = np.asarray(list(b), dtype=float)
    if a_values.ndim != 1 or b_values.ndim != 1 or a_values.size == 0:
        raise ValueError("a and b must be non-empty one-dimensional sequences")
    if a_values.size != b_values.size:
        raise ValueError("a and b must have the same number of values")

    return bootstrap_ci(a_values - b_values, n_boot=n_boot, seed=seed)
