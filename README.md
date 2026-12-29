# MovieLens Recommendation Utilities

Utilities for loading MovieLens ratings, splitting them chronologically per user, and evaluating recommendations.

```python
from pathlib import Path

from movielens_recsys.data import load_ratings, split_by_time

ratings = load_ratings(Path("data") / "ml-1m" / "ratings.dat")
train, test = split_by_time(ratings, test_frac=0.2)
```

The ratings table uses `user_id`, `movie_id`, `rating`, and `timestamp` columns. The `movie_id` name is used consistently for movie identifiers.

`split_by_time` sorts ratings by timestamp and assigns each user's oldest `1 - test_frac` fraction to training; the rest go to test. When a user has multiple ratings with the same timestamp (MovieLens timestamps have one-second resolution), the stable sort preserves their input order. If the split boundary falls within a group of tied timestamps, that group can be divided between training and test.

## Baseline evaluation

Run `python scripts/evaluate_baseline.py` from the repository root to compare popularity and item-item recommendations. The script prints the metric table and saves it to `results/baselines.md`.