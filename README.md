# MovieLens Recommendation Utilities

Utilities for loading MovieLens ratings, splitting them chronologically per user, and evaluating recommendations.

```python
from pathlib import Path

from movielens_recsys.data import load_ratings, split_by_time

ratings = load_ratings(Path("data") / "ml-1m" / "ratings.dat")
train, test = split_by_time(ratings, test_frac=0.2)
```

The ratings table uses `user_id`, `movie_id`, `rating`, and `timestamp` columns. The `movie_id` name is used consistently for movie identifiers.
`load_ratings` rejects files with more than one row for a user/movie pair.

`split_by_time` sorts ratings by timestamp and assigns each user's oldest `1 - test_frac` fraction to training; the rest go to test. When a user has multiple ratings with the same timestamp (MovieLens timestamps have one-second resolution), the stable sort preserves their input order. If the split boundary falls within a group of tied timestamps, that group can be divided between training and test.

## Baseline evaluation

Run `uv run python scripts/evaluate_baseline.py` from the repository root to compare popularity, top-rated, item-item, and oracle recommendations. The script prints the metric table and saves it to `results/baselines.md`.

The top-rated baseline ranks movies by a weighted Bayesian average:
`(movie rating count * movie mean + prior strength * global mean) / (movie rating count + prior strength)`.
The prior strength is the average number of training ratings per movie, which pulls sparsely-rated movies toward the overall training-set mean. Popularity uses rating counts alone, so it favors movies with many ratings regardless of their average score.

The oracle is an intentionally impossible upper bound that recommends each user's actual test movies. Standard recall is capped at `k / number of relevant movies` when a user has more than `k` test movies; truncated recall divides by `min(k, number of relevant movies)`, removing that ceiling. Thus the oracle has truncated recall and NDCG@10 of 1, while standard Recall@10 shows the achievable ceiling.