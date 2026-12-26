"""Rolling PCA factor model and Ornstein--Uhlenbeck score estimation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import StrategyConfig


@dataclass(frozen=True)
class StrategySnapshot:
    """Immutable result of one model fit."""

    timestamp: pd.Timestamp
    scores: pd.Series
    half_lives: pd.Series
    ar_coefficients: pd.Series
    factor_loadings: pd.DataFrame
    factor_weights: pd.DataFrame
    eigenvalues: pd.Series
    explained_variance_ratio: pd.Series
    eligible_assets: tuple[str, ...]


class PCAMeanReversionModel:
    """Implement the model described in Avellaneda--Lee and the project chat.

    Prices are converted to simple returns. Each return column is standardized,
    PCA is performed on the correlation matrix, and eigenvectors are divided by
    asset volatility to produce factor portfolios in raw-return space. Asset
    returns are then regressed on those factors. An AR(1) model fitted to each
    cumulative residual path supplies the discrete OU parameters and s-score.
    """

    def __init__(self, config: StrategyConfig | None = None) -> None:
        self.config = config or StrategyConfig()
        self._previous_loadings: pd.DataFrame | None = None

    def _prepare_returns(self, prices: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(prices.index, pd.DatetimeIndex):
            raise TypeError("prices must use a DatetimeIndex")
        if prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
            raise ValueError("price timestamps must be unique and sorted")

        numeric = prices.apply(pd.to_numeric, errors="coerce").where(lambda x: x > 0)
        needed_prices = self.config.lookback + 1
        if len(numeric) < needed_prices:
            raise ValueError(f"need at least {needed_prices} price observations")
        numeric = numeric.iloc[-needed_prices:]

        coverage = numeric.notna().mean()
        eligible = coverage[coverage >= self.config.min_coverage].index
        filled = numeric.loc[:, eligible].ffill()
        returns = filled.div(filled.shift(1)).sub(1).iloc[1:]
        returns = returns.dropna(axis=1)
        volatility = returns.std(ddof=1)
        returns = returns.loc[:, volatility[(volatility > 0) & np.isfinite(volatility)].index]
        if returns.shape[1] < 2:
            raise ValueError("at least two complete, non-constant assets are required")
        if len(returns) != self.config.lookback:
            raise ValueError("price data do not produce a complete return window")
        return returns

    def _component_count(self, eigenvalues_desc: np.ndarray, asset_count: int) -> int:
        ceiling = min(self.config.max_components, asset_count - 1, self.config.lookback - 1)
        if ceiling < 1:
            raise ValueError("not enough observations for PCA")
        if self.config.variance_threshold is None:
            return min(self.config.n_components, ceiling)
        cumulative = np.cumsum(eigenvalues_desc) / eigenvalues_desc.sum()
        required = int(np.searchsorted(cumulative, self.config.variance_threshold) + 1)
        return min(max(required, 1), ceiling)

    def _align_signs(self, loadings: pd.DataFrame) -> pd.DataFrame:
        aligned = loadings.copy()
        for component in aligned.index:
            current = aligned.loc[component]
            if self._previous_loadings is not None and component in self._previous_loadings.index:
                common = current.index.intersection(self._previous_loadings.columns)
                if len(common) and current.loc[common].dot(
                    self._previous_loadings.loc[component, common]
                ) < 0:
                    aligned.loc[component] *= -1
            elif current.sum() < 0:
                aligned.loc[component] *= -1
        self._previous_loadings = aligned.copy()
        return aligned

    def fit(self, prices: pd.DataFrame) -> StrategySnapshot:
        returns = self._prepare_returns(prices)
        assets = returns.columns
        volatility = returns.std(ddof=1)
        standardized = (returns - returns.mean()) / volatility
        correlation = standardized.corr().to_numpy()

        eigenvalues, eigenvectors = np.linalg.eigh(correlation)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.maximum(eigenvalues[order], 0.0)
        eigenvectors = eigenvectors[:, order]
        k = self._component_count(eigenvalues, len(assets))
        component_names = [f"PC{i}" for i in range(1, k + 1)]
        loadings = pd.DataFrame(
            eigenvectors[:, :k].T,
            index=component_names,
            columns=assets,
        )
        loadings = self._align_signs(loadings)
        factor_weights = loadings.divide(volatility, axis="columns")
        factor_returns = returns.to_numpy() @ factor_weights.to_numpy().T

        design = np.column_stack([np.ones(len(returns)), factor_returns])
        coefficients = np.linalg.lstsq(design, returns.to_numpy(), rcond=None)[0]
        residuals = returns.to_numpy() - design @ coefficients
        paths = np.cumsum(residuals, axis=0)

        x = paths[:-1]
        y = paths[1:]
        x_mean = x.mean(axis=0)
        y_mean = y.mean(axis=0)
        denominator = ((x - x_mean) ** 2).sum(axis=0)
        b = np.divide(
            ((x - x_mean) * (y - y_mean)).sum(axis=0),
            denominator,
            out=np.full(len(assets), np.nan),
            where=denominator > 0,
        )
        a = y_mean - b * x_mean
        innovations = y - (a + b * x)
        innovation_variance = np.var(innovations, axis=0, ddof=1)
        valid = (b > 0) & (b < 1) & np.isfinite(innovation_variance)
        equilibrium_sd = np.full(len(assets), np.nan)
        equilibrium_sd[valid] = np.sqrt(
            innovation_variance[valid] / (1 - b[valid] ** 2)
        )
        equilibrium_mean = np.full(len(assets), np.nan)
        equilibrium_mean[valid] = a[valid] / (1 - b[valid])
        scores = np.divide(
            paths[-1] - equilibrium_mean,
            equilibrium_sd,
            out=np.full(len(assets), np.nan),
            where=equilibrium_sd > 0,
        )
        half_lives = np.full(len(assets), np.nan)
        half_lives[valid] = -np.log(2.0) / np.log(b[valid])

        if self.config.min_half_life is not None:
            scores[half_lives < self.config.min_half_life] = np.nan
        if self.config.max_half_life is not None:
            scores[half_lives > self.config.max_half_life] = np.nan

        timestamp = pd.Timestamp(prices.index[-1])
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        else:
            timestamp = timestamp.tz_convert("UTC")
        ratios = eigenvalues[:k] / eigenvalues.sum()
        return StrategySnapshot(
            timestamp=timestamp,
            scores=pd.Series(scores, index=assets, name="s_score"),
            half_lives=pd.Series(half_lives, index=assets, name="half_life"),
            ar_coefficients=pd.Series(b, index=assets, name="ar_coefficient"),
            factor_loadings=loadings,
            factor_weights=factor_weights,
            eigenvalues=pd.Series(eigenvalues[:k], index=component_names, name="eigenvalue"),
            explained_variance_ratio=pd.Series(
                ratios, index=component_names, name="explained_variance_ratio"
            ),
            eligible_assets=tuple(assets),
        )
