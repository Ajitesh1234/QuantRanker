import pandas as pd
import pytest

from quantranker.cv import PurgedWalkForward


def _dates(n=1500):
    return pd.bdate_range("2015-01-01", periods=n)


def test_train_labels_never_reach_into_test_window():
    dates, purge = _dates(), 11
    pos = {d: i for i, d in enumerate(dates)}
    folds = PurgedWalkForward(6, 500, purge).split(dates)
    for f in folds:
        last_train, first_test = pos[f.train_dates[-1]], pos[f.test_dates[0]]
        # the label of the last training date ends at last_train + purge; it must end before test
        assert last_train + purge < first_test


def test_walk_forward_is_chronological_expanding_and_disjoint():
    dates = _dates()
    folds = PurgedWalkForward(5, 400, 11).split(dates)
    assert len(folds) == 5
    for a, b in zip(folds, folds[1:]):
        assert a.test_dates[-1] < b.test_dates[0]
        assert len(b.train_dates) > len(a.train_dates)
        assert a.train_dates[0] == b.train_dates[0]  # expanding window
    all_test = pd.DatetimeIndex([d for f in folds for d in f.test_dates])
    assert all_test.is_unique and all_test.is_monotonic_increasing
    for f in folds:
        assert f.train_dates.max() < f.test_dates.min()
        assert len(f.train_dates) >= 400


def test_test_blocks_cover_every_date_after_the_first_train_window():
    dates = _dates()
    folds = PurgedWalkForward(4, 300, 11).split(dates)
    covered = sorted(d for f in folds for d in f.test_dates)
    assert covered == list(dates[300 + 11 :])


def test_raises_when_history_is_too_short():
    with pytest.raises(ValueError, match="Not enough dates"):
        PurgedWalkForward(8, 756, 11).split(_dates(800))
