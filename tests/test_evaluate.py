from __future__ import annotations

import pandas as pd
import pytest

from lazyeval import leaked_rows, repeated_leaderboards, summarise, wilson_interval


def test_a_perfect_score_on_forty_rows_is_compatible_with_ninety_one_percent() -> None:
    low, high = wilson_interval(40, 40)

    assert low == pytest.approx(0.9124, abs=1e-4)
    assert high == pytest.approx(1.0)


def test_the_interval_is_symmetric_around_one_half_and_narrows_with_more_data() -> None:
    low, high = wilson_interval(50, 100)
    wide_low, wide_high = wilson_interval(5, 10)

    assert low + high == pytest.approx(1.0)
    assert high - low < wide_high - wide_low


@pytest.mark.parametrize(("successes", "trials"), [(1, 0), (-1, 10), (11, 10)])
def test_an_impossible_proportion_is_rejected(successes: int, trials: int) -> None:
    with pytest.raises(ValueError):
        wilson_interval(successes, trials)


def test_leaked_rows_counts_test_rows_that_also_appear_in_training() -> None:
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", "y", "z"]}, index=[10, 11, 12])
    test = pd.DataFrame({"a": [2.0, 2.0, 4.0], "b": ["y", "y", "z"]}, index=[0, 1, 2])

    assert leaked_rows(train, test) == 2  # the index does not matter, the values do


def test_leaked_rows_refuses_frames_with_different_columns() -> None:
    with pytest.raises(ValueError, match="same columns"):
        leaked_rows(pd.DataFrame({"a": [1]}), pd.DataFrame({"b": [1]}))


def fake_leaderboard(X_train, X_test, y_train, y_test):  # type: ignore[no-untyped-def]
    """Model A wins when the first test row is even, model B otherwise; C always ties with B."""
    even = int(X_test.iloc[0, 0]) % 2 == 0
    scores = {"A": 0.9 if even else 0.5, "B": 0.6, "C": 0.6}
    return pd.DataFrame({"R-Squared": scores}).sort_values("R-Squared", ascending=False)


def test_repeated_leaderboards_rank_every_model_in_every_split() -> None:
    X = pd.DataFrame({"x": range(20)})
    y = pd.Series(range(20))

    boards = repeated_leaderboards(fake_leaderboard, X, y, metric="R-Squared", seeds=range(6))

    assert len(boards) == 6 * 3
    assert sorted(boards["seed"].unique()) == list(range(6))
    for _, board in boards.groupby("seed"):
        assert board["rank"].min() == 1
    tied = boards[boards["model"].isin(["B", "C"])].groupby("seed")["rank"].nunique()
    assert (tied == 1).all()  # equal scores share a rank


def test_summarise_reports_spread_ranks_and_wins() -> None:
    boards = pd.DataFrame(
        {
            "model": ["A", "B", "A", "B", "A", "B"],
            "score": [0.9, 0.5, 0.4, 0.6, 0.8, 0.7],
            "rank": [1, 2, 2, 1, 1, 2],
            "seed": [0, 0, 1, 1, 2, 2],
        }
    )

    summary = summarise(boards)

    assert list(summary.index) == ["A", "B"]
    assert summary.loc["A", "wins"] == 2
    assert summary.loc["B", "wins"] == 1
    assert summary.loc["A", "worst_rank"] == 2
    assert summary.loc["A", "min"] == pytest.approx(0.4)
