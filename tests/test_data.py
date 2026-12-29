import pandas as pd

from data import split_by_time


def test_split_by_time_uses_oldest_80_percent_per_user():
    ratings = pd.DataFrame(
        {
            "user_id": [1, 2, 1, 3, 2, 1, 1, 2, 1],
            "movie_id": list(range(9)),
            "rating": [4] * 9,
            "timestamp": [5, 30, 1, 8, 10, 3, 2, 20, 4],
        }
    )

    train, test = split_by_time(ratings)

    assert train.groupby("user_id")["timestamp"].apply(list).to_dict() == {
        1: [1, 2, 3, 4],
        2: [10, 20],
    }
    assert test.groupby("user_id")["timestamp"].apply(list).to_dict() == {
        1: [5],
        2: [30],
        3: [8],
    }


def test_split_by_time_puts_single_rating_in_test_set():
    ratings = pd.DataFrame(
        {
            "user_id": [1],
            "movie_id": [10],
            "rating": [4],
            "timestamp": [100],
        }
    )

    train, test = split_by_time(ratings)

    assert train.empty
    assert test["timestamp"].tolist() == [100]


def test_split_by_time_floors_80_percent_for_odd_rating_count():
    ratings = pd.DataFrame(
        {
            "user_id": [1] * 7,
            "movie_id": list(range(7)),
            "rating": [4] * 7,
            "timestamp": [7, 1, 5, 3, 2, 6, 4],
        }
    )

    train, test = split_by_time(ratings)

    assert train["timestamp"].tolist() == [1, 2, 3, 4, 5]
    assert test["timestamp"].tolist() == [6, 7]
