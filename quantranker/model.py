"""LightGBM LambdaRank model (plus a regression twin for ablations)."""

from __future__ import annotations

import inspect

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import ModelConfig


def _eval_kwargs(estimator: lgb.LGBMModel, Xv: np.ndarray, yv: np.ndarray) -> dict:
    """``eval_set`` was deprecated in LightGBM 4.7 in favour of ``eval_X``/``eval_y``."""
    if "eval_X" in inspect.signature(estimator.fit).parameters:
        return {"eval_X": Xv, "eval_y": yv}
    return {"eval_set": [(Xv, yv)]}


class RankModel:
    """Cross-sectional ranker. Each trading date is one query group.

    ``kind="lambdarank"`` optimises NDCG on integer relevance grades.
    ``kind="regression"`` fits the cross-sectional rank percentile with L2 loss; it exists so
    the README can show whether the ranking objective actually adds anything.

    Early stopping uses the *last* ``val_frac`` of the training dates as validation, separated
    from the fitting dates by ``purge_days`` so validation labels cannot leak into fitting.
    """

    def __init__(self, cfg: ModelConfig, purge_days: int, kind: str = "lambdarank") -> None:
        if kind not in {"lambdarank", "regression"}:
            raise ValueError(f"unknown kind {kind!r}")
        if cfg.fixed_trees < 0:
            raise ValueError("model.fixed_trees must be >= 0")
        self.cfg, self.purge_days, self.kind = cfg, purge_days, kind
        self.model_: lgb.LGBMModel | None = None
        self.feature_names_: list[str] = []

    # ------------------------------------------------------------------
    def _params(self) -> dict:
        c = self.cfg
        return dict(
            n_estimators=c.fixed_trees if c.fixed_trees > 0 else c.n_estimators,
            learning_rate=c.learning_rate,
            num_leaves=c.num_leaves,
            min_child_samples=c.min_child_samples,
            subsample=c.subsample,
            subsample_freq=1,
            colsample_bytree=c.colsample_bytree,
            reg_lambda=c.reg_lambda,
            random_state=c.seed,
            n_jobs=c.n_jobs,
            verbosity=-1,
        )

    @staticmethod
    def _groups(dates: np.ndarray) -> np.ndarray:
        return np.unique(dates, return_counts=True)[1]

    def fit(self, X: pd.DataFrame, y: pd.Series) -> RankModel:
        """``X``/``y`` are indexed by (date, ticker) and sorted by date."""
        dates = X.index.get_level_values(0)
        if not dates.is_monotonic_increasing:
            raise ValueError("X must be sorted by date")
        self.feature_names_ = list(X.columns)
        udates = dates.unique()
        n_val = max(1, int(len(udates) * self.cfg.val_frac))
        fit_end = len(udates) - n_val - self.purge_days
        use_val = fit_end >= 50 and self.cfg.fixed_trees <= 0
        if use_val:
            fit_mask = np.asarray(dates < udates[fit_end])
            val_mask = np.asarray(dates >= udates[len(udates) - n_val])
        else:  # tiny training set: fit on everything, no early stopping
            fit_mask = np.ones(len(X), dtype=bool)
            val_mask = None

        Xf, yf = X.to_numpy(float)[fit_mask], y.to_numpy()[fit_mask]
        if self.kind == "lambdarank":
            yf = yf.astype(int)
            n_grades = int(max(y.max(), 1)) + 1
            model = lgb.LGBMRanker(
                objective="lambdarank", label_gain=list(range(n_grades)), **self._params()
            )
            fit_kw: dict = {"group": self._groups(np.asarray(dates[fit_mask]))}
            if use_val:
                gv = self._groups(np.asarray(dates[val_mask]))
                k = int(max(5, gv.mean() * 0.2))
                Xv, yv = X.to_numpy(float)[val_mask], y.to_numpy()[val_mask].astype(int)
                fit_kw.update(_eval_kwargs(model, Xv, yv), eval_group=[gv], eval_at=[k])
        else:
            model = lgb.LGBMRegressor(objective="regression", **self._params())
            fit_kw = {}
            if use_val:
                Xv, yv = X.to_numpy(float)[val_mask], y.to_numpy()[val_mask]
                fit_kw.update(_eval_kwargs(model, Xv, yv))
        if use_val:
            fit_kw["callbacks"] = [
                lgb.early_stopping(self.cfg.early_stopping_rounds, verbose=False)
            ]
        model.fit(Xf, yf, **fit_kw)
        self.model_ = model
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model_ is not None, "fit first"
        return self.model_.predict(X[self.feature_names_].to_numpy(float))

    def mean_abs_shap(self, X: pd.DataFrame, max_rows: int = 5000, seed: int = 0) -> pd.Series:
        """Mean |SHAP| per feature (LightGBM's exact TreeSHAP via ``pred_contrib``)."""
        assert self.model_ is not None, "fit first"
        if len(X) > max_rows:
            X = X.sample(max_rows, random_state=seed)
        contrib = self.model_.booster_.predict(
            X[self.feature_names_].to_numpy(float), pred_contrib=True
        )[:, :-1]
        return pd.Series(np.abs(contrib).mean(axis=0), index=self.feature_names_)

    @property
    def n_trees(self) -> int:
        assert self.model_ is not None
        return int(self.model_.booster_.current_iteration())
