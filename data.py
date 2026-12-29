from pathlib import Path

import pandas as pd


def load_ratings() -> pd.DataFrame:
    """Load MovieLens 1M ratings into a DataFrame."""
    ratings_path = Path(__file__).resolve().parent / "data" / "ml-1m" / "ratings.dat"
    ratings = pd.read_csv(
        ratings_path,
        sep="::",
        engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"],
    )
    return ratings


def split_by_time(ratings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each user's ratings chronologically, with the oldest 80% for training."""
    ordered = ratings.sort_values("timestamp", kind="stable")
    grouped = ordered.groupby("user_id", sort=False)
    train_counts = grouped["user_id"].transform("size").mul(4).floordiv(5)
    train_mask = (grouped.cumcount() < train_counts).to_numpy()
    return ordered.iloc[train_mask].copy(), ordered.iloc[~train_mask].copy()
