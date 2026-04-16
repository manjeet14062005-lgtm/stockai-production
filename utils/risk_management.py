"""
utils/risk_management.py - Position sizing, stop-loss, risk scoring.
"""

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd

from utils.logger import get_run_logger
from utils.config import get_config

logger = get_run_logger("risk")


class RiskManager:
    """
    Portfolio risk management utilities.

    Provides:
      - Kelly Criterion position sizing
      - Stop-loss / take-profit levels
      - Portfolio-level risk metrics
      - Signal filtering by risk
    """

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.cfg = get_config(config_path)
        self.risk_cfg = self.cfg["risk"]
        self.portfolio_value = self.cfg["backtesting"]["initial_capital"]

    def kelly_position_size(
        self,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        max_pct: Optional[float] = None,
    ) -> float:
        """
        Kelly Criterion fraction (half-Kelly for safety).

        Args:
            win_rate: Historical win rate [0,1]
            avg_win: Average winning return [0,1]
            avg_loss: Average losing return [0,1] (positive number)
            max_pct: Cap position size at this fraction

        Returns:
            Fraction of capital to invest [0, max_pct]
        """
        if avg_loss == 0:
            return 0.0
        b = avg_win / avg_loss  # win/loss ratio
        q = 1 - win_rate
        kelly = (b * win_rate - q) / (b + 1e-9)
        half_kelly = kelly / 2  # half-Kelly for conservatism
        cap = max_pct or self.risk_cfg["max_position_size"]
        return float(np.clip(half_kelly, 0.0, cap))

    def get_stop_levels(
        self,
        entry_price: float,
        atr: Optional[float] = None,
        direction: str = "long",
    ) -> Tuple[float, float]:
        """
        Compute stop-loss and take-profit price levels.

        Args:
            entry_price: Trade entry price
            atr: Average True Range (if provided, use ATR-based stops)
            direction: 'long' or 'short'

        Returns:
            (stop_loss_price, take_profit_price)
        """
        if atr is not None:
            # ATR-based: 2×ATR stop, 4×ATR target
            sl_dist = 2 * atr
            tp_dist = 4 * atr
        else:
            sl_dist = entry_price * self.risk_cfg["stop_loss_pct"]
            tp_dist = entry_price * self.risk_cfg["take_profit_pct"]

        if direction == "long":
            stop_loss = entry_price - sl_dist
            take_profit = entry_price + tp_dist
        else:
            stop_loss = entry_price + sl_dist
            take_profit = entry_price - tp_dist

        return round(stop_loss, 4), round(take_profit, 4)

    def portfolio_risk_check(
        self,
        current_drawdown: float,
        open_positions: int,
        portfolio_var: float,
    ) -> Dict:
        """
        Check if portfolio-level risk limits are breached.

        Returns:
            {'safe': bool, 'warnings': list, 'action': str}
        """
        warnings_list = []
        safe = True

        max_dd = abs(self.risk_cfg["max_drawdown_limit"])
        if abs(current_drawdown) > max_dd:
            warnings_list.append(f"Max drawdown exceeded: {current_drawdown:.1%} > {max_dd:.1%}")
            safe = False

        if open_positions > 10:
            warnings_list.append(f"Too many open positions: {open_positions}")

        if portfolio_var > 0.05:  # 5% daily VaR
            warnings_list.append(f"High portfolio VaR: {portfolio_var:.1%}")
            safe = False

        action = "HALT_TRADING" if not safe else ("REDUCE_SIZE" if warnings_list else "NORMAL")

        return {
            "safe": safe,
            "warnings": warnings_list,
            "action": action,
            "current_drawdown": round(current_drawdown, 4),
        }

    def compute_var(
        self,
        returns: np.ndarray,
        confidence: float = 0.95,
    ) -> float:
        """Value at Risk at given confidence level."""
        return float(np.percentile(returns, (1 - confidence) * 100))

    def compute_cvar(
        self,
        returns: np.ndarray,
        confidence: float = 0.95,
    ) -> float:
        """Conditional Value at Risk (Expected Shortfall)."""
        var = self.compute_var(returns, confidence)
        return float(returns[returns <= var].mean())
