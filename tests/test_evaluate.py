import math

import pytest

from movielens_recsys.evaluate import (
    bootstrap_ci,
    ndcg_at_k,
    paired_bootstrap,
    recall_at_k,
    recall_at_k_truncated,
)


def test_recall_at_k_counts_relevant_items_in_top_k():
    assert recall_at_k(["a", "b", "c"], {"b", "c"}, 2) == 0.5


def test_truncated_recall_removes_the_k_recall_ceiling():
    assert recall_at_k(["a", "b"], {"a", "b", "c", "d"}, 2) == 0.5
    assert recall_at_k_truncated(["a", "b"], {"a", "b", "c", "d"}, 2) == 1.0


def test_ndcg_at_k_discounts_relevant_items_by_rank():
    reciprocal_discount = 1 / math.log2(3)
    expected = reciprocal_discount / (1 + reciprocal_discount)
    assert ndcg_at_k(["a", "b", "c"], {"b", "c"}, 2) == pytest.approx(expected)


def test_bootstrap_ci_is_reproducible_and_contains_sample_mean():
    interval = bootstrap_ci([1, 2, 3], n_boot=1000, seed=7)

    assert interval == bootstrap_ci([1, 2, 3], n_boot=1000, seed=7)
    assert interval[0] < 2 < interval[1]


def test_paired_bootstrap_uses_paired_differences():
    assert paired_bootstrap([2, 2, 2], [1, 1, 1]) == (1.0, 1.0)
