"""Live-data cryptocurrency statistical-arbitrage research package."""

from .config import ExecutionConfig, StrategyConfig
from .model import PCAMeanReversionModel, StrategySnapshot

__all__ = [
    "ExecutionConfig",
    "PCAMeanReversionModel",
    "StrategyConfig",
    "StrategySnapshot",
]
