from pathlib import Path

import numpy as np

from movielens_recsys.data import load_ratings, split_by_time
from movielens_recsys.evaluate import (
    bootstrap_ci,
    ndcg_at_k,
    paired_bootstrap,
    recall_at_k,
    recall_at_k_truncated,
)
from movielens_recsys.models import (
    recommend_item_item,
    recommend_oracle,
    recommend_popular,
    recommend_top_rated,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _format_interval(mean: float, interval: tuple[float, float]) -> str:
    return f"{mean:.4f} [{interval[0]:.4f}, {interval[1]:.4f}]"


def main() -> None:
    ratings_path = PROJECT_ROOT / "data" / "ml-1m" / "ratings.dat"
    ratings = load_ratings(ratings_path)
    train, test = split_by_time(ratings)

    recommendations = {
        "Popularity": recommend_popular(train, k=20),
        "Top-rated": recommend_top_rated(train, k=20),
        "Item-item": recommend_item_item(train, k=20),
        "Oracle": recommend_oracle(test),
    }
    relevant_by_user = {
        user_id: set(user_ratings["movie_id"])
        for user_id, user_ratings in test.groupby("user_id", sort=False)
    }
    users = sorted(relevant_by_user)
    if not users:
        raise ValueError("The test split contains no users to evaluate")

    metric_values: dict[str, dict[str, np.ndarray]] = {}
    for model_name, user_recommendations in recommendations.items():
        metric_values[model_name] = {
            "Recall@10": np.asarray(
                [
                    recall_at_k(
                        user_recommendations.get(user_id, []),
                        relevant_by_user[user_id],
                        10,
                    )
                    for user_id in users
                ]
            ),
            "Recall@20": np.asarray(
                [
                    recall_at_k(
                        user_recommendations.get(user_id, []),
                        relevant_by_user[user_id],
                        20,
                    )
                    for user_id in users
                ]
            ),
            "Truncated Recall@10": np.asarray(
                [
                    recall_at_k_truncated(
                        user_recommendations.get(user_id, []),
                        relevant_by_user[user_id],
                        10,
                    )
                    for user_id in users
                ]
            ),
            "Truncated Recall@20": np.asarray(
                [
                    recall_at_k_truncated(
                        user_recommendations.get(user_id, []),
                        relevant_by_user[user_id],
                        20,
                    )
                    for user_id in users
                ]
            ),
            "NDCG@10": np.asarray(
                [
                    ndcg_at_k(
                        user_recommendations.get(user_id, []),
                        relevant_by_user[user_id],
                        10,
                    )
                    for user_id in users
                ]
            ),
        }

    metric_names = [
        "Recall@10",
        "Recall@20",
        "Truncated Recall@10",
        "Truncated Recall@20",
        "NDCG@10",
    ]
    table_rows = [
        "| Model | Recall@10 | Recall@20 | Truncated Recall@10 | Truncated Recall@20 | NDCG@10 |",
        "|:--|--:|--:|--:|--:|--:|",
    ]
    for model_name in ["Popularity", "Top-rated", "Item-item", "Oracle"]:
        cells = [model_name]
        for metric_name in metric_names:
            values = metric_values[model_name][metric_name]
            cells.append(_format_interval(float(values.mean()), bootstrap_ci(values)))
        table_rows.append(f"| {' | '.join(cells)} |")

    for model_name in ["Top-rated", "Item-item"]:
        difference_cells = [f"{model_name} - Popularity (paired difference)"]
        for metric_name in metric_names:
            model_values = metric_values[model_name][metric_name]
            popularity_values = metric_values["Popularity"][metric_name]
            difference = model_values - popularity_values
            interval = paired_bootstrap(model_values, popularity_values)
            difference_cells.append(
                _format_interval(float(difference.mean()), interval)
            )
        table_rows.append(f"| {' | '.join(difference_cells)} |")

    table = "\n".join(table_rows)
    results_path = PROJECT_ROOT / "results" / "baselines.md"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(f"# Baseline evaluation\n\n{table}\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
