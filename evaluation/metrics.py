"""Trading performance metrics calculator (RO3).

Computes standard financial metrics from an equity curve:
  - CR%   — Cumulative Return
  - MRR%  — Mean Rolling Return (daily)
  - Sharpe Ratio (annualised)
  - Sortino Ratio (annualised)
  - MDD%  — Maximum Drawdown
  - MDDD  — Maximum Drawdown Duration (trading days)
  - PF    — Profit Factor
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass
class MetricsResult:
    """Container for all computed trading metrics."""
    cumulative_return_pct: float       # CR%
    mean_daily_return_pct: float       # MRR% (daily)
    sharpe_ratio: float                # Annualised
    sortino_ratio: float               # Annualised
    max_drawdown_pct: float            # MDD%
    max_drawdown_duration_days: int    # MDDD (trading days)
    profit_factor: float               # PF
    total_trades: int                  # Number of round-trip trades
    win_rate_pct: float                # % of winning trades

    def to_dict(self) -> dict:
        return {
            "CR%": round(self.cumulative_return_pct, 4),
            "MRR%": round(self.mean_daily_return_pct, 6),
            "Sharpe": round(self.sharpe_ratio, 4),
            "Sortino": round(self.sortino_ratio, 4),
            "MDD%": round(self.max_drawdown_pct, 4),
            "MDDD": self.max_drawdown_duration_days,
            "PF": round(self.profit_factor, 4),
            "Trades": self.total_trades,
            "Win%": round(self.win_rate_pct, 2),
        }

    def __str__(self) -> str:
        d = self.to_dict()
        return " | ".join(f"{k}: {v}" for k, v in d.items())


def compute_trading_metrics(
    equity_series: pd.Series,
    trade_pnls: Optional[List[float]] = None,
    risk_free_rate: float = 0.0,
    annualisation_factor: int = 252,
) -> MetricsResult:
    """Compute trading performance metrics from an equity curve.

    Args:
        equity_series: Pandas Series of daily portfolio equity values,
                       indexed by date (or sequential integers).
        trade_pnls: Optional list of per-trade PnL values (for profit factor
                    and win rate). If None, these are estimated from equity changes.
        risk_free_rate: Daily risk-free rate (default 0).
        annualisation_factor: Trading days per year (default 252).

    Returns:
        MetricsResult dataclass with all metrics.
    """
    equity = equity_series.values.astype(float)
    n = len(equity)

    if n < 2:
        return MetricsResult(
            cumulative_return_pct=0.0,
            mean_daily_return_pct=0.0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            max_drawdown_pct=0.0,
            max_drawdown_duration_days=0,
            profit_factor=0.0,
            total_trades=0,
            win_rate_pct=0.0,
        )

    # Daily returns
    daily_returns = np.diff(equity) / equity[:-1]

    # CR% — Cumulative Return
    cr_pct = (equity[-1] - equity[0]) / equity[0] * 100

    # MRR% — Mean Daily Return
    mrr_pct = np.mean(daily_returns) * 100

    # Sharpe Ratio (annualised)
    excess_returns = daily_returns - risk_free_rate
    std = np.std(excess_returns, ddof=1) if len(excess_returns) > 1 else 1e-10
    sharpe = (np.mean(excess_returns) / max(std, 1e-10)) * np.sqrt(annualisation_factor)

    # Sortino Ratio (annualised) — uses downside deviation
    downside = excess_returns[excess_returns < 0]
    if len(downside) > 1:
        downside_std = np.std(downside, ddof=1)
    else:
        downside_std = 1e-10
    sortino = (np.mean(excess_returns) / max(downside_std, 1e-10)) * np.sqrt(annualisation_factor)

    # MDD% — Maximum Drawdown
    cummax = np.maximum.accumulate(equity)
    drawdowns = (equity - cummax) / cummax
    mdd_pct = abs(np.min(drawdowns)) * 100

    # MDDD — Maximum Drawdown Duration (trading days)
    peak_idx = 0
    max_dd_duration = 0
    current_dd_duration = 0
    for i in range(1, n):
        if equity[i] >= cummax[i]:
            # New peak reached
            current_dd_duration = 0
        else:
            current_dd_duration += 1
            max_dd_duration = max(max_dd_duration, current_dd_duration)

    # Trade-level metrics
    if trade_pnls is not None and len(trade_pnls) > 0:
        pnls = np.array(trade_pnls, dtype=float)
    else:
        # Estimate from equity changes (each non-zero change is a "trade")
        changes = np.diff(equity)
        pnls = changes[changes != 0]

    total_trades = len(pnls)
    if total_trades > 0:
        wins = pnls[pnls > 0]
        losses = pnls[pnls < 0]
        gross_profit = np.sum(wins) if len(wins) > 0 else 0.0
        gross_loss = abs(np.sum(losses)) if len(losses) > 0 else 0.0
        profit_factor = gross_profit / max(gross_loss, 1e-10)
        win_rate = len(wins) / total_trades * 100
    else:
        profit_factor = 0.0
        win_rate = 0.0

    return MetricsResult(
        cumulative_return_pct=cr_pct,
        mean_daily_return_pct=mrr_pct,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown_pct=mdd_pct,
        max_drawdown_duration_days=max_dd_duration,
        profit_factor=profit_factor,
        total_trades=total_trades,
        win_rate_pct=win_rate,
    )


def compute_metrics_from_csv(filepath: str, equity_column: str = "equity") -> MetricsResult:
    """Convenience: load a CSV and compute metrics.

    Expects the CSV to have at least an equity column with daily values.
    Optionally a 'realized_pnl' column for per-trade PnL.
    """
    df = pd.read_csv(filepath)
    equity = df[equity_column]

    trade_pnls = None
    if "realized_pnl" in df.columns:
        pnls = df["realized_pnl"].dropna()
        trade_pnls = pnls[pnls != 0].tolist()

    return compute_trading_metrics(equity, trade_pnls=trade_pnls)
