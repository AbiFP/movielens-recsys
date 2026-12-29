from numbers import Integral

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def _validate_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, Integral) or k < 0:
        raise ValueError("k must be a non-negative integer")
    return int(k)


def recommend_popular(train: pd.DataFrame, k: int) -> dict[int, list[int]]:
    """Recommend the most-rated unseen movies to each user in the training set."""
    k = _validate_k(k)
    user_ids = train["user_id"].drop_duplicates().tolist()
    if k == 0:
        return {int(user_id): [] for user_id in user_ids}

    popularity = (
        train.groupby("movie_id")
        .size()
        .rename("rating_count")
        .reset_index()
        .sort_values(["rating_count", "movie_id"], ascending=[False, True])
    )["movie_id"].tolist()
    rated_by_user = train.groupby("user_id")["movie_id"].agg(set).to_dict()

    return {
        int(user_id): [
            int(movie_id)
            for movie_id in popularity
            if movie_id not in rated_by_user[user_id]
        ][:k]
        for user_id in user_ids
    }


def recommend_top_rated(train: pd.DataFrame, k: int) -> dict[int, list[int]]:
    """Recommend unseen movies ranked by Bayesian average with mean-count prior strength."""
    k = _validate_k(k)
    user_ids = train["user_id"].drop_duplicates().tolist()
    if k == 0:
        return {int(user_id): [] for user_id in user_ids}

    movie_stats = train.groupby("movie_id")["rating"].agg(["mean", "count"])
    global_mean = float(train["rating"].mean())
    prior_strength = float(movie_stats["count"].mean())
    movie_stats["bayesian_rating"] = (
        movie_stats["count"] * movie_stats["mean"]
        + prior_strength * global_mean
    ) / (movie_stats["count"] + prior_strength)
    ranked_movies = (
        movie_stats.reset_index()
        .sort_values(
            ["bayesian_rating", "count", "movie_id"],
            ascending=[False, False, True],
        )["movie_id"]
        .tolist()
    )
    rated_by_user = train.groupby("user_id")["movie_id"].agg(set).to_dict()

    return {
        int(user_id): [
            int(movie_id)
            for movie_id in ranked_movies
            if movie_id not in rated_by_user[user_id]
        ][:k]
        for user_id in user_ids
    }


def recommend_item_item(train: pd.DataFrame, k: int) -> dict[int, list[int]]:
    """Recommend unseen movies using cosine similarity between training-set movie vectors."""
    k = _validate_k(k)
    interactions = train[["user_id", "movie_id"]].drop_duplicates()
    user_ids = pd.Index(sorted(interactions["user_id"].unique()))
    movie_ids = pd.Index(sorted(interactions["movie_id"].unique()))
    recommendations = {int(user_id): [] for user_id in user_ids}
    if k == 0 or len(user_ids) == 0 or len(movie_ids) == 0:
        return recommendations

    row_indices = user_ids.get_indexer(interactions["user_id"])
    column_indices = movie_ids.get_indexer(interactions["movie_id"])
    user_item = csr_matrix(
        (
            np.ones(len(interactions), dtype=np.float32),
            (row_indices, column_indices),
        ),
        shape=(len(user_ids), len(movie_ids)),
        dtype=np.float32,
    )

    column_norms = np.sqrt(np.asarray(user_item.power(2).sum(axis=0)).ravel())
    inverse_norms = np.zeros_like(column_norms, dtype=np.float32)
    np.divide(1.0, column_norms, out=inverse_norms, where=column_norms > 0)
    normalized = user_item.multiply(inverse_norms).tocsr().astype(np.float32)
    similarities = (normalized.T @ normalized).tocsr()
    scores_by_user = user_item @ similarities
    candidate_count = min(k, len(movie_ids))
    popularity_order = (
        train.groupby("movie_id")
        .size()
        .reset_index(name="rating_count")
        .sort_values(["rating_count", "movie_id"], ascending=[False, True])[
            "movie_id"
        ]
        .tolist()
    )

    for user_index, user_id in enumerate(user_ids):
        scores = scores_by_user.getrow(user_index).toarray().ravel()
        rated_indices = user_item.getrow(user_index).indices
        scores[rated_indices] = -np.inf
        if np.all(scores[np.isfinite(scores)] == 0):
            rated_movies = set(interactions.loc[interactions["user_id"] == user_id, "movie_id"])
            recommendations[int(user_id)] = [
                int(movie_id) for movie_id in popularity_order if movie_id not in rated_movies
            ][:k]
            continue

        candidate_indices = np.argpartition(scores, -candidate_count)[-candidate_count:]
        candidate_indices = sorted(
            candidate_indices,
            key=lambda index: (-scores[index], movie_ids[index]),
        )
        recommendations[int(user_id)] = [
            int(movie_ids[index])
            for index in candidate_indices
            if np.isfinite(scores[index])
        ]

    return recommendations


def recommend_oracle(test: pd.DataFrame) -> dict[int, list[int]]:
    """Return each user's actual test movies as an intentionally perfect recommendation."""
    return {
        int(user_id): user_ratings["movie_id"].drop_duplicates().tolist()
        for user_id, user_ratings in test.groupby("user_id", sort=False)
    }
