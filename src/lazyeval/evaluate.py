"""Small, tested building blocks for the notebook.

A leaderboard from one train/test split is one draw from a distribution. These helpers draw
it many times, summarise the spread, and check the two things that most often make a
leaderboard look better than the models are: a tiny test set and rows shared between the
training and the test data.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Given X_train, X_test, y_train and y_test, return one row per model, best first, with the
# model name as the index. LazyClassifier.fit and LazyRegressor.fit return exactly that.
Leaderboard = Callable[[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series], pd.DataFrame]


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Confidence interval of a proportion (Wilson score), e.g. of an accuracy on a test set.

    Unlike the textbook "p ± 1.96·sqrt(p(1-p)/n)", it stays inside [0, 1] and does not
    collapse to a single point at 0% or 100%, which is exactly where small test sets end up.
    """
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("need 0 <= successes <= trials and trials > 0")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = successes / trials
    centre = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    half = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / (1 + z * z / trials)
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def leaked_rows(train: pd.DataFrame, test: pd.DataFrame) -> int:
    """How many test rows have an identical copy among the training rows.

    A model that remembers its training data gets those rows right without having learnt
    anything, and the test score no longer measures generalisation.
    """
    if list(train.columns) != list(test.columns):
        raise ValueError("train and test must have the same columns")
    seen = set(map(tuple, train.to_numpy().tolist()))
    return sum(row in seen for row in map(tuple, test.to_numpy().tolist()))


def repeated_leaderboards(
    leaderboard: Leaderboard,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    metric: str,
    seeds: Iterable[int],
    test_size: float = 0.2,
    stratify: bool = False,
) -> pd.DataFrame:
    """Build the same leaderboard on one random split per seed and stack the results.

    Returns one row per model and seed: the score in ``metric`` and the model's rank in
    that split (1 = best).
    """
    boards = []
    for seed in seeds:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y if stratify else None
        )
        board = leaderboard(X_train, X_test, y_train, y_test)
        scores = board[metric].astype(float)
        boards.append(
            pd.DataFrame(
                {
                    "model": board.index,
                    "score": scores.to_numpy(),
                    "rank": scores.rank(ascending=False, method="min").astype(int).to_numpy(),
                    "seed": seed,
                }
            )
        )
    return pd.concat(boards, ignore_index=True)


def summarise(boards: pd.DataFrame) -> pd.DataFrame:
    """Per model: mean, spread and range of the score, best and worst rank, number of wins."""
    grouped = boards.groupby("model")
    summary = grouped["score"].agg(["mean", "std", "min", "max"])
    summary["best_rank"] = grouped["rank"].min()
    summary["worst_rank"] = grouped["rank"].max()
    summary["wins"] = grouped["rank"].apply(lambda ranks: int((ranks == 1).sum()))
    return summary.sort_values(["mean", "wins"], ascending=False)
