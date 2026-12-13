"""Purged expanding-window walk-forward cross-validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    index: int
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex


class PurgedWalkForward:
    """Expanding-window walk-forward splitter that purges overlapping label windows.

    A label dated ``t`` is built from returns realised up to ``t + purge_days`` (purge_days =
    lag + horizon). If a training date sat within ``purge_days`` of the first test date, its
    label would contain returns earned *inside the test window*: a leak. So the last
    ``purge_days`` dates before every test block are removed from training.

    There is deliberately **no embargo after the test block**: in forward-only walk-forward
    no training row ever follows a test row, so there is nothing to embargo. (An embargo only
    matters for symmetric k-fold schemes where training data lies on both sides of the test
    block.)
    """

    def __init__(self, n_splits: int, min_train_days: int, purge_days: int) -> None:
        if n_splits < 1 or min_train_days < 1 or purge_days < 0:
            raise ValueError("invalid splitter arguments")
        self.n_splits, self.min_train_days, self.purge_days = n_splits, min_train_days, purge_days

    def split(self, dates: pd.DatetimeIndex) -> list[Fold]:
        dates = pd.DatetimeIndex(sorted(set(dates)))
        first_test = self.min_train_days + self.purge_days
        n_test = len(dates) - first_test
        if n_test < self.n_splits * 5:
            raise ValueError(
                f"Not enough dates ({len(dates)}) for {self.n_splits} splits with "
                f"min_train_days={self.min_train_days}. Use a longer history or fewer splits."
            )
        blocks = np.array_split(np.arange(first_test, len(dates)), self.n_splits)
        folds = []
        for i, block in enumerate(blocks):
            start = int(block[0])
            train = dates[: start - self.purge_days]
            folds.append(Fold(i, train, dates[block]))
        return folds
