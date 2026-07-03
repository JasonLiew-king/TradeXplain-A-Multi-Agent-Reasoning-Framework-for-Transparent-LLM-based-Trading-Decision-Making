from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backtests.daily_trade_xplain import _compute_atr, _daily_loss_limit_hit, _size_position


def run_checks() -> None:
    # Sizing respects risk and notional caps.
    qty = _size_position(
        equity=10_000,
        entry_price=100,
        stop_price=98.5,  # per-share risk = 1.5
        risk_pct=0.01,  # $100 risk
        max_notional_pct=0.50,  # $5,000 max notional
    )
    assert qty == 50, f"Expected 50 shares by notional cap, got {qty}"

    # Daily loss blocks new entries.
    hit = _daily_loss_limit_hit(
        day_realized_pnl=-310,
        day_start_equity=10_000,
        max_daily_loss_pct=0.03,
    )
    assert hit, "Daily loss limit should trigger at -3.1%."

    # ATR computes sane positive values.
    df = pd.DataFrame(
        {
            "High": [10, 11, 12, 11, 13],
            "Low": [9, 9.5, 10.5, 10, 11.5],
            "Close": [9.5, 10.5, 11.5, 10.5, 12.5],
        },
        index=pd.date_range("2025-01-01", periods=5, freq="D"),
    )
    atr = _compute_atr(df, period=3)
    assert float(atr.iloc[-1]) > 0, "ATR should be positive."

    print("Risk sanity checks passed.")


if __name__ == "__main__":
    run_checks()
