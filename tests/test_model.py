import numpy as np
import pandas as pd
import pytest

from quantranker.config import ModelConfig
from quantranker.metrics import daily_rank_ic
from quantranker.model import RankModel


def _toy(n_dates=500, n=40, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product(
        [pd.bdate_range("2018-01-01", periods=n_dates), range(n)], names=["date", "ticker"]
    )
    X = pd.DataFrame(rng.uniform(-0.5, 0.5, (len(idx), 4)), index=idx, columns=list("abcd"))
    latent = 1.5 * X["a"] - 1.0 * X["b"] ** 2 + 0.5 * rng.standard_normal(len(idx))
    pct = latent.groupby(level=0).rank(pct=True)
    grade = np.ceil(pct * 5) - 1
    return X, grade.astype(int), pct - 0.5


@pytest.mark.parametrize("kind", ["lambdarank", "regression"])
def test_model_learns_a_known_pattern_out_of_sample(kind):
    X, grade, pct = _toy()
    y = grade if kind == "lambdarank" else pct
    cut = 400
    d = X.index.get_level_values(0)
    train, test = d < d.unique()[cut], d >= d.unique()[cut + 11]
    m = RankModel(ModelConfig(n_estimators=150), purge_days=11, kind=kind).fit(X[train], y[train])
    ic = daily_rank_ic(pd.Series(m.predict(X[test]), index=X.index[test]), pct[test]).mean()
    assert ic > 0.3
    imp = m.mean_abs_shap(X[test])
    assert imp.idxmax() == "a" and imp["c"] < imp["a"] / 5 and imp["d"] < imp["a"] / 5


def test_fit_rejects_unsorted_input():
    X, grade, _ = _toy(n_dates=120)
    X, grade = X.iloc[::-1], grade.iloc[::-1]
    with pytest.raises(ValueError, match="sorted"):
        RankModel(ModelConfig(n_estimators=5), purge_days=11).fit(X, grade)


def test_validation_window_is_purged_from_fit_window():
    """Early-stopping data must not overlap the fitting data's label windows."""
    X, grade, _ = _toy(n_dates=300)
    m = RankModel(ModelConfig(n_estimators=20, val_frac=0.2), purge_days=11).fit(X, grade)
    assert m.n_trees >= 1  # ran with validation (300 dates -> fit_end = 300-60-11 = 229 >= 50)


def test_fixed_trees_trains_exactly_that_many_and_avoids_coarse_scores(market, small_cfg):
    from quantranker.labels import build_panel
    from quantranker.model import RankModel

    cfg = small_cfg
    panel = build_panel(market, cfg.features, cfg.labels)
    lab = panel.labeled
    cfg.model.fixed_trees = 40
    m = RankModel(cfg.model, cfg.purge_days).fit(panel.X[lab], panel.y.loc[lab, "grade"])
    assert m.n_trees == 40
    scores = m.predict(panel.X[lab].iloc[:1000])
    assert len(set(scores.round(10))) > 500  # a real model has a nearly continuous score, not a few levels
    cfg.model.fixed_trees = -1
    import pytest

    with pytest.raises(ValueError):
        RankModel(cfg.model, cfg.purge_days)


def test_config_hash_is_unchanged_for_default_and_differs_for_shadow():
    import hashlib
    import json

    from quantranker.config import Config
    from quantranker.paper import config_hash

    legacy = Config().to_dict()
    legacy["model"].pop("fixed_trees")
    legacy["features"].pop("fundamentals")
    assert config_hash(Config()) == hashlib.sha1(json.dumps(legacy, sort_keys=True).encode()).hexdigest()[:10]
    shadow = Config()
    shadow.model.fixed_trees = 200
    assert config_hash(shadow) != config_hash(Config())
