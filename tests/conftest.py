import pytest

from quantranker.config import Config
from quantranker.data import synthetic_market


@pytest.fixture(scope="session")
def market():
    return synthetic_market(n_tickers=40, n_days=900, signal=2.0, seed=7)


@pytest.fixture()
def small_cfg():
    cfg = Config()
    cfg.cv.n_splits = 4
    cfg.cv.min_train_days = 600
    cfg.model.n_estimators = 60
    return cfg
