from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.risk_utils import compute_atr, daily_loss_limit_hit, size_position, update_trailing_stop


def run_checks() -> None:
    # Sizing respects notional cap.
    qty = size_position(
        equity=10_000,
        entry_price=100,
        stop_price=98.5,  # per-share risk = 1.5
        risk_pct=0.01,  # $100 risk
        max_notional_pct=0.50,  # $5,000 max notional
    )
    assert qty == 50, f"Expected 50 shares by notional cap, got {qty}"

    # Daily loss blocks entries.
    assert daily_loss_limit_hit(-301, 10_000, 0.03)

    # ATR is positive on sane data.
    df = pd.DataFrame(
        {
            "High": [10, 11, 12, 11, 13],
            "Low": [9, 9.5, 10.5, 10, 11.5],
            "Close": [9.5, 10.5, 11.5, 10.5, 12.5],
        },
        index=pd.date_range("2025-01-01", periods=5, freq="D"),
    )
    atr = compute_atr(df, period=3)
    assert float(atr.iloc[-1]) > 0

    # Trailing stop only tightens.
    stop_long = update_trailing_stop("long", price=105, atr=2, current_stop=100, trail_atr_mult=1.0)
    assert stop_long >= 100
    stop_short = update_trailing_stop("short", price=95, atr=2, current_stop=100, trail_atr_mult=1.0)
    assert stop_short <= 100

    print("Baseline risk sanity checks passed.")


if __name__ == "__main__":
    run_checks()

