"""Typed configuration. Every knob lives here and in ``config.yaml``."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    universe: str = "bundled"  # "bundled" | "sp500" | path to a ticker,sector CSV
    start: str = "2010-01-01"
    end: str | None = None
    benchmark: str = "SPY"
    min_history_days: int = 1000  # drop tickers with fewer valid price days
    cache_dir: str = "data/cache"


@dataclass
class FeatureConfig:
    sector_neutral: bool = True  # demean each feature within sector before ranking
    exclude: list[str] = field(default_factory=list)  # feature names to drop (ablations)
    residual_momentum: bool = False  # add beta-adjusted 12-1M / 6-1M momentum (opt-in)
    min_names_per_date: int = 30  # a date needs this many valid names to be usable
    fundamentals: bool = False  # add nine SEC-EDGAR accounting features (opt-in; needs SEC_USER_AGENT)


@dataclass
class LabelConfig:
    horizon: int = 10  # trading days held
    lag: int = 1  # signal at close t, trade at close t+lag (no same-bar execution)
    n_grades: int = 5  # relevance grades handed to LambdaRank
    beta_neutral: bool = True  # target = fwd return - beta * market fwd return
    sector_neutral: bool = True  # target is demeaned within sector


@dataclass
class CVConfig:
    n_splits: int = 8
    min_train_days: int = 756


@dataclass
class ModelConfig:
    n_estimators: int = 400
    learning_rate: float = 0.03
    num_leaves: int = 15
    min_child_samples: int = 300
    subsample: float = 0.7
    colsample_bytree: float = 0.7
    reg_lambda: float = 10.0
    early_stopping_rounds: int = 50
    fixed_trees: int = 0  # 0 = early stopping (default); > 0 = train exactly this many trees on all rows
    val_frac: float = 0.15
    seed: int = 42
    n_jobs: int = 4


@dataclass
class BacktestConfig:
    quantile: float = 0.10  # fraction of names on each side
    weighting: str = "equal"  # "equal" | "inv_vol"
    sector_neutral: bool = True  # pick top/bottom names inside each sector
    beta_neutral: bool = True  # scale the heavier-beta leg so portfolio beta ~ 0
    cost_bps: float = 10.0  # one-way, per unit of traded notional
    borrow_bps_annual: float = 50.0  # charged on the short leg
    gross_per_side: float = 0.5  # long book = +0.5, short book = -0.5 (gross 1.0)
    rank_buffer: float = 0.0  # hysteresis: a held name stays until it leaves the top (q + buffer)


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> Config:
        raw = raw or {}
        sections = {
            "data": DataConfig,
            "features": FeatureConfig,
            "labels": LabelConfig,
            "cv": CVConfig,
            "model": ModelConfig,
            "backtest": BacktestConfig,
        }
        unknown = set(raw) - set(sections)
        if unknown:
            raise ValueError(f"Unknown config section(s): {sorted(unknown)}")
        kwargs: dict[str, Any] = {}
        for name, sub_cls in sections.items():
            values = raw.get(name) or {}
            bad = set(values) - {f.name for f in fields(sub_cls)}
            if bad:
                raise ValueError(f"Unknown key(s) in '{name}': {sorted(bad)}")
            kwargs[name] = sub_cls(**values)
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: str | Path | None) -> Config:
        if path is None or not Path(path).exists():
            return cls()
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def purge_days(self) -> int:
        """Days to purge between train and test so no label window straddles the boundary."""
        return self.labels.lag + self.labels.horizon
