import pandas as pd

from models import recommend_item_item, recommend_popular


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
