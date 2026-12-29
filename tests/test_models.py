import pandas as pd

from movielens_recsys.models import (
    recommend_item_item,
    recommend_oracle,
    recommend_popular,
    recommend_top_rated,
)


def test_recommend_popular_orders_by_training_rating_count_and_skips_seen():
    train = pd.DataFrame(
        {
            "user_id": [1, 2, 2, 3],
            "movie_id": [10, 10, 20, 30],
            "rating": [5, 4, 3, 5],
            "timestamp": [1, 2, 3, 4],
        }
    )

    recommendations = recommend_popular(train, k=2)

    assert recommendations == {1: [20, 30], 2: [30], 3: [10, 20]}


def test_recommend_top_rated_uses_bayesian_average():
    train = pd.DataFrame(
        {
            "user_id": [2, 3, 4, 1, 5, 6, 7, 8, 9, 10],
            "movie_id": [10, 20, 20, 30, 30, 30, 30, 30, 30, 30],
            "rating": [5, 4, 4, 1, 1, 1, 1, 1, 1, 1],
            "timestamp": list(range(10)),
        }
    )

    recommendations = recommend_top_rated(train, k=3)

    plain_average_order = (
        train.groupby("movie_id")["rating"].mean().sort_values(ascending=False).index.tolist()
    )
    assert plain_average_order[:2] == [10, 20]
    assert recommendations[1][:2] == [20, 10]


def test_recommend_item_item_uses_cosine_similarity_and_skips_seen():
    train = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2],
            "movie_id": [10, 20, 10, 30],
            "rating": [5, 4, 3, 5],
            "timestamp": [1, 2, 3, 4],
        }
    )

    recommendations = recommend_item_item(train, k=1)

    assert recommendations == {1: [30], 2: [20]}


def test_item_item_falls_back_to_popularity_for_zero_scores():
    train = pd.DataFrame(
        {
            "user_id": [1, 2, 2, 3],
            "movie_id": [10, 10, 20, 30],
            "rating": [5, 4, 3, 5],
            "timestamp": [1, 2, 3, 4],
        }
    )

    recommendations = recommend_item_item(train, k=2)

    assert recommendations[3] == [10, 20]


def test_oracle_recommendations_reach_perfect_truncated_recall_and_ndcg():
    from movielens_recsys.evaluate import (
        ndcg_at_k,
        recall_at_k,
        recall_at_k_truncated,
    )

    test = pd.DataFrame(
        {
            "user_id": [1] * 12,
            "movie_id": list(range(12)),
            "rating": [5] * 12,
            "timestamp": list(range(12)),
        }
    )

    recommendations = recommend_oracle(test)[1]
    relevant = set(test["movie_id"])

    assert recall_at_k(recommendations, relevant, 10) < 1.0
    assert recall_at_k_truncated(recommendations, relevant, 10) == 1.0
    assert ndcg_at_k(recommendations, relevant, 10) == 1.0
