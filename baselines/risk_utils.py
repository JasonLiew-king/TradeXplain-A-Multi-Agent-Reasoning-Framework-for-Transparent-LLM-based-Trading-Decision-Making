from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
from typing import Optional

import pandas as pd

# Ensure project root is on sys.path when run via scripts.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tradingagents.default_config import DEFAULT_CONFIG


RISK_DEFAULTS = {
    "RISK_PCT_LONG": 0.01,
    "RISK_PCT_SHORT": 0.005,
    "MAX_NOTIONAL_PCT": 0.50,
    "STOP_ATR_MULT": 1.5,
    "TP_R_MULT": 2.0,
    "TRAIL_START_R": 1.0,
    "TRAIL_ATR_MULT": 1.0,
    "MAX_DAILY_LOSS_PCT": 0.03,
    "MAX_OPEN_POSITIONS": 5,
    "ATR_PERIOD": 14,
    # If ATR is unavailable, skip the trade to avoid undefined risk.
    "SKIP_TRADE_IF_NO_ATR": True,
}


def risk_settings(config: Optional[dict] = None) -> dict:
    settings = RISK_DEFAULTS.copy()
    cfg = config or DEFAULT_CONFIG
    settings.update(cfg.get("risk_management", {}))
    return settings


def compute_atr(data: pd.DataFrame, period: int) -> pd.Series:
    high = data["High"]
    low = data["Low"]
    close = data["Close"] if "Close" in data.columns else data["Adj Close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def size_position(
    equity: float,
    entry_price: float,
    stop_price: float,
    risk_pct: float,
    max_notional_pct: float,
) -> int:
    per_share_risk = abs(entry_price - stop_price)
    if per_share_risk <= 0 or entry_price <= 0:
        return 0

    dollar_risk_allowed = equity * risk_pct
    raw_qty = int(dollar_risk_allowed // per_share_risk)
    if raw_qty <= 0:
        return 0

    max_notional = equity * max_notional_pct
    max_qty_by_notional = int(max_notional // entry_price)
    qty = min(raw_qty, max_qty_by_notional)
    return max(qty, 0)


def update_trailing_stop(
    side: str,
    price: float,
    atr: float,
    current_stop: float,
    trail_atr_mult: float,
) -> float:
    if atr <= 0:
        return current_stop
    if side == "long":
        return max(current_stop, price - trail_atr_mult * atr)
    if side == "short":
        return min(current_stop, price + trail_atr_mult * atr)
    return current_stop


def daily_loss_limit_hit(day_realized_pnl: float, day_start_equity: float, max_daily_loss_pct: float) -> bool:
    if day_start_equity <= 0:
        return False
    return day_realized_pnl <= -max_daily_loss_pct * day_start_equity


def day_string(dt: pd.Timestamp) -> str:
    if isinstance(dt, pd.Timestamp):
        return dt.strftime("%Y-%m-%d")
    return datetime.fromisoformat(str(dt)).strftime("%Y-%m-%d")
