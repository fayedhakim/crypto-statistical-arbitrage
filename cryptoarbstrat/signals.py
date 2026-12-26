"""Stateful entry and exit rules for OU s-scores."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import StrategyConfig


class ThresholdSignalEngine:
    """Translate scores into persistent directions in ``{-1, 0, 1}``."""

    def __init__(
        self,
        config: StrategyConfig | None = None,
        positions: pd.Series | None = None,
    ) -> None:
        self.config = config or StrategyConfig()
        self.positions = (
            positions.astype(int).copy() if positions is not None else pd.Series(dtype=int)
        )

    def update(self, scores: pd.Series) -> pd.Series:
        assets = self.positions.index.union(scores.index, sort=False)
        prior = self.positions.reindex(assets, fill_value=0).astype(int)
        current_scores = scores.reindex(assets)
        target = prior.copy()

        invalid = ~np.isfinite(current_scores)
        target.loc[invalid] = 0
        flat = prior == 0
        target.loc[flat & (current_scores < self.config.open_long)] = 1
        target.loc[flat & (current_scores > self.config.open_short)] = -1
        target.loc[(prior == 1) & (current_scores > self.config.close_long)] = 0
        target.loc[(prior == -1) & (current_scores < self.config.close_short)] = 0
        self.positions = target.astype(int)
        return self.positions.copy()
