import pandas as pd
import pytest

from movielens_recsys.data import load_ratings, split_by_time


def test_load_ratings_reads_the_given_path(tmp_path):
    ratings_path = tmp_path / "ratings.dat"
    ratings_path.write_text("1::10::5::100\n2::20::4::200\n", encoding="utf-8")

    ratings = load_ratings(ratings_path)

    assert ratings.columns.tolist() == ["user_id", "movie_id", "rating", "timestamp"]
    assert ratings["movie_id"].tolist() == [10, 20]


def test_load_ratings_rejects_duplicate_user_movie_rows(tmp_path):
    ratings_path = tmp_path / "ratings.dat"
    ratings_path.write_text(
        "1::10::5::100\n1::10::5::100\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate user/movie pairs"):
        load_ratings(ratings_path)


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


def test_split_by_time_accepts_a_custom_test_fraction():
    ratings = pd.DataFrame(
        {
            "user_id": [1] * 5,
            "movie_id": list(range(5)),
            "rating": [4] * 5,
            "timestamp": [5, 1, 4, 2, 3],
        }
    )

    train, test = split_by_time(ratings, test_frac=0.4)

    assert train["timestamp"].tolist() == [1, 2, 3]
    assert test["timestamp"].tolist() == [4, 5]


def test_split_by_time_rounds_fractional_training_count():
    ratings = pd.DataFrame(
        {
            "user_id": [1] * 90,
            "movie_id": list(range(90)),
            "rating": [4] * 90,
            "timestamp": list(range(90)),
        }
    )

    train, test = split_by_time(ratings, test_frac=0.3)

    assert len(train) == 63
    assert len(test) == 27


def test_split_by_time_rejects_an_invalid_test_fraction():
    ratings = pd.DataFrame(
        {
            "user_id": [1],
            "movie_id": [10],
            "rating": [4],
            "timestamp": [100],
        }
    )

    with pytest.raises(ValueError, match="test_frac"):
        split_by_time(ratings, test_frac=1.1)


def test_split_by_time_preserves_input_order_for_tied_timestamps():
    ratings = pd.DataFrame(
        {
            "user_id": [1] * 5,
            "movie_id": [1, 2, 3, 4, 5],
            "rating": [4] * 5,
            "timestamp": [100, 100, 100, 200, 200],
        }
    )

    train, test = split_by_time(ratings)

    assert train["movie_id"].tolist() == [1, 2, 3, 4]
    assert test["movie_id"].tolist() == [5]
