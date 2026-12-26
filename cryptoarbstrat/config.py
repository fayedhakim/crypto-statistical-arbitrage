"""Configuration objects shared by research and paper-trading components."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StrategyConfig:
    """Parameters for the rolling PCA/OU model.

    ``variance_threshold=None`` reproduces the original fixed-component model.
    Set it (for example to 0.75) to choose the smallest number of components
    explaining that share of in-sample standardized-return variance.
    """

    lookback: int = 240
    n_components: int = 2
    variance_threshold: float | None = None
    max_components: int = 10
    min_coverage: float = 0.80
    min_half_life: float | None = None
    max_half_life: float | None = 48.0
    open_long: float = -1.25
    close_long: float = -0.50
    open_short: float = 1.25
    close_short: float = 0.75

    def __post_init__(self) -> None:
        if self.lookback < 3:
            raise ValueError("lookback must be at least 3")
        if self.n_components < 1 or self.max_components < 1:
            raise ValueError("component counts must be positive")
        if self.variance_threshold is not None and not 0 < self.variance_threshold <= 1:
            raise ValueError("variance_threshold must be in (0, 1]")
        if not 0 < self.min_coverage <= 1:
            raise ValueError("min_coverage must be in (0, 1]")
        if self.open_long >= self.close_long:
            raise ValueError("open_long must be below close_long")
        if self.open_short <= self.close_short:
            raise ValueError("open_short must be above close_short")


@dataclass(frozen=True)
class ExecutionConfig:
    """Paper-execution assumptions; no real orders are ever submitted."""

    initial_cash: float = 100_000.0
    position_notional: float = 2_500.0
    fee_bps: float = 5.0
    slippage_bps: float = 0.0

    def __post_init__(self) -> None:
        if self.initial_cash <= 0 or self.position_notional <= 0:
            raise ValueError("cash and position_notional must be positive")
        if self.fee_bps < 0 or self.slippage_bps < 0:
            raise ValueError("cost assumptions cannot be negative")
