from pathlib import Path

import pandas as pd


def load_ratings(path: str | Path) -> pd.DataFrame:
    """Load MovieLens ratings from a path into a DataFrame."""
    ratings = pd.read_csv(
        path,
        sep="::",
        engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"],
    )
    duplicate_ratings = ratings.duplicated(["user_id", "movie_id"])
    if duplicate_ratings.any():
        raise ValueError(
            f"Ratings file contains duplicate user/movie pairs: "
            f"{int(duplicate_ratings.sum())} duplicate rows"
        )
    return ratings


def split_by_time(
    ratings: pd.DataFrame, test_frac: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each user's ratings chronologically into training and test sets."""
    if not 0 <= test_frac <= 1:
        raise ValueError("test_frac must be between 0 and 1")

    ordered = ratings.sort_values("timestamp", kind="stable")
    grouped = ordered.groupby("user_id", sort=False)
    train_counts = (
        grouped["user_id"].transform("size") * (1 - test_frac)
    ).round(9).astype(int)
    train_mask = (grouped.cumcount() < train_counts).to_numpy()
    return ordered.iloc[train_mask].copy(), ordered.iloc[~train_mask].copy()
