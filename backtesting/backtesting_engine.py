"""
backtesting/backtesting_engine.py
Simulate trading strategy with transaction costs, slippage, and benchmark comparison.
"""

from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from utils.logger import get_run_logger
from utils.config import get_config

logger = get_run_logger("backtesting")


class BacktestEngine:
    """
    Event-driven backtesting simulator.

    Features:
      - Transaction cost + slippage
      - Stop-loss / take-profit
      - Position sizing
      - Benchmark comparison (Buy & Hold)
      - Full trade log
      - Sharpe ratio, max drawdown, win rate
    """

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.cfg = get_config(config_path)
        bt_cfg = self.cfg["backtesting"]
        risk_cfg = self.cfg["risk"]

        self.initial_capital = bt_cfg["initial_capital"]
        self.transaction_cost = bt_cfg["transaction_cost"]
        self.slippage = bt_cfg["slippage"]
        self.stop_loss_pct = risk_cfg["stop_loss_pct"]
        self.take_profit_pct = risk_cfg["take_profit_pct"]
        self.max_position_size = risk_cfg["max_position_size"]
        self.risk_free_rate = risk_cfg["risk_free_rate"]

    # ================================================================== #

    def run(
        self,
        prices: pd.Series,
        signals: pd.Series,  # 'BUY', 'SELL', 'HOLD'
        confidence: Optional[pd.Series] = None,
    ) -> Dict:
        """
        Run backtest.

        Args:
            prices: Daily close prices (pd.Series with DatetimeIndex)
            signals: Trading signals aligned with prices
            confidence: Optional confidence scores for position sizing

        Returns:
            dict with equity_curve, trade_log, metrics
        """
        assert len(prices) == len(signals), "prices and signals must be same length"

        capital = self.initial_capital
        position = 0.0      # shares held
        entry_price = 0.0
        equity_curve = []
        trade_log = []
        returns = []

        prices_arr = prices.values
        signals_arr = signals.values
        conf_arr = confidence.values if confidence is not None else np.ones(len(prices))
        dates = prices.index

        for i in range(len(prices_arr)):
            price = float(prices_arr[i])
            sig = signals_arr[i]
            conf = float(conf_arr[i])

            # Mark-to-market portfolio value
            portfolio_value = capital + position * price

            # --- Stop-loss / Take-profit checks -------------------------
            if position > 0:
                pnl_pct = (price - entry_price) / (entry_price + 1e-9)
                if pnl_pct <= -self.stop_loss_pct:
                    # Stop loss triggered
                    proceeds = position * price * (1 - self.transaction_cost - self.slippage)
                    capital += proceeds
                    trade_log.append({
                        "date": str(dates[i]),
                        "action": "STOP_LOSS",
                        "price": round(price, 4),
                        "shares": round(position, 4),
                        "pnl_pct": round(pnl_pct * 100, 2),
                    })
                    position = 0.0
                    entry_price = 0.0

                elif pnl_pct >= self.take_profit_pct:
                    # Take profit triggered
                    proceeds = position * price * (1 - self.transaction_cost - self.slippage)
                    capital += proceeds
                    trade_log.append({
                        "date": str(dates[i]),
                        "action": "TAKE_PROFIT",
                        "price": round(price, 4),
                        "shares": round(position, 4),
                        "pnl_pct": round(pnl_pct * 100, 2),
                    })
                    position = 0.0
                    entry_price = 0.0

            # --- Signal execution ---------------------------------------
            if sig == "BUY" and position == 0:
                # Position sizing: confidence * max_position_size
                invest_pct = min(conf * self.max_position_size, self.max_position_size)
                invest_amount = capital * invest_pct
                exec_price = price * (1 + self.slippage)  # slippage on entry
                shares = invest_amount / (exec_price * (1 + self.transaction_cost))
                cost = shares * exec_price * (1 + self.transaction_cost)
                if cost <= capital:
                    capital -= cost
                    position = shares
                    entry_price = exec_price
                    trade_log.append({
                        "date": str(dates[i]),
                        "action": "BUY",
                        "price": round(exec_price, 4),
                        "shares": round(shares, 4),
                        "invest_pct": round(invest_pct * 100, 2),
                    })

            elif sig == "SELL" and position > 0:
                exec_price = price * (1 - self.slippage)
                proceeds = position * exec_price * (1 - self.transaction_cost)
                pnl_pct = (exec_price - entry_price) / (entry_price + 1e-9)
                capital += proceeds
                trade_log.append({
                    "date": str(dates[i]),
                    "action": "SELL",
                    "price": round(exec_price, 4),
                    "shares": round(position, 4),
                    "pnl_pct": round(pnl_pct * 100, 2),
                })
                position = 0.0
                entry_price = 0.0

            # Record equity
            portfolio_value = capital + position * price
            equity_curve.append(portfolio_value)
            if i > 0:
                prev = equity_curve[i - 1]
                returns.append((portfolio_value - prev) / (prev + 1e-9))

        # Close any open position at end
        if position > 0:
            final_price = float(prices_arr[-1])
            capital += position * final_price * (1 - self.transaction_cost)
            equity_curve[-1] = capital

        equity = pd.Series(equity_curve, index=dates, name="equity")
        trade_df = pd.DataFrame(trade_log)
        metrics = self._compute_metrics(equity, returns, trade_log, prices)

        logger.info(
            f"Backtest complete | Return={metrics['total_return_pct']:.2f}% "
            f"| Sharpe={metrics['sharpe_ratio']:.3f} "
            f"| MaxDD={metrics['max_drawdown_pct']:.2f}%"
        )

        return {
            "equity_curve": equity,
            "trade_log": trade_df,
            "metrics": metrics,
        }

    # ------------------------------------------------------------------ #

    def _compute_metrics(
        self,
        equity: pd.Series,
        returns: List[float],
        trade_log: List[Dict],
        prices: pd.Series,
    ) -> Dict:
        """Compute comprehensive performance metrics."""
        returns_arr = np.array(returns)

        # Total return
        total_return = (equity.iloc[-1] - self.initial_capital) / self.initial_capital
        n_days = len(equity)
        annual_return = (1 + total_return) ** (252 / max(n_days, 1)) - 1

        # Sharpe ratio (annualised)
        daily_rf = self.risk_free_rate / 252
        excess = returns_arr - daily_rf
        sharpe = (
            float(np.mean(excess) / (np.std(excess) + 1e-9) * np.sqrt(252))
            if len(excess) > 1
            else 0.0
        )

        # Max drawdown
        roll_max = equity.cummax()
        drawdown = (equity - roll_max) / (roll_max + 1e-9)
        max_dd = float(drawdown.min())

        # Win rate
        trades = [t for t in trade_log if t["action"] in ("SELL", "TAKE_PROFIT", "STOP_LOSS")]
        wins = [t for t in trades if t.get("pnl_pct", 0) > 0]
        win_rate = len(wins) / max(len(trades), 1)

        # Benchmark (Buy & Hold)
        bh_return = (prices.iloc[-1] - prices.iloc[0]) / prices.iloc[0]

        # Volatility
        annual_vol = float(np.std(returns_arr) * np.sqrt(252))

        # Calmar ratio
        calmar = annual_return / (abs(max_dd) + 1e-9)

        return {
            "initial_capital": self.initial_capital,
            "final_equity": round(float(equity.iloc[-1]), 2),
            "total_return_pct": round(total_return * 100, 2),
            "annual_return_pct": round(annual_return * 100, 2),
            "annual_volatility_pct": round(annual_vol * 100, 2),
            "sharpe_ratio": round(sharpe, 4),
            "max_drawdown_pct": round(max_dd * 100, 2),
            "calmar_ratio": round(calmar, 4),
            "win_rate": round(win_rate, 4),
            "n_trades": len(trades),
            "benchmark_return_pct": round(float(bh_return * 100), 2),
            "alpha_pct": round((total_return - float(bh_return)) * 100, 2),
        }
