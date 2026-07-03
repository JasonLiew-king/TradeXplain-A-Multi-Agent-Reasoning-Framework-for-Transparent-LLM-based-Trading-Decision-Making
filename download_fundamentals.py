"""
download_fundamentals.py
------------------------
One-time script to pre-download Alpha Vantage fundamental data (balance sheet,
cash flow, income statement, company overview) and store it locally.

During backtests the pipeline reads these local files instead of hitting the
AV API — zero AV calls at runtime, and proper curr_date filtering so a 2022
backtest gets 2022 data, not 2025 data.

Costs: 3 AV calls (balance sheet + cashflow + income statement) or 4 if
       --include-overview is passed. Well within the 25/day free limit.

Storage paths (under default_config.py → data_dir):
    results/data/av_fundamentals/{TICKER}/balance_sheet.json
    results/data/av_fundamentals/{TICKER}/cashflow.json
    results/data/av_fundamentals/{TICKER}/income_statement.json
    results/data/av_fundamentals/{TICKER}/overview.json  (optional)

JSON structure for balance_sheet / cashflow / income_statement:
    {
        "_meta": {
            "ticker": "NVDA",
            "downloaded_at": "2026-04-15T10:00:00",
            "source": "alpha_vantage"
        },
        "annualReports": {
            "2024-01-28": { "fiscalDateEnding": "2024-01-28", "totalAssets": "...", ... },
            "2023-01-29": { ... },
            ...
        },
        "quarterlyReports": {
            "2024-10-27": { "fiscalDateEnding": "2024-10-27", ... },
            "2024-07-28": { ... },
            ...
        }
    }

The local reader in local.py filters quarterlyReports by:
    fiscalDateEnding + 45 days <= curr_date
This accounts for the typical ~30-45 day SEC filing delay, ensuring no
look-ahead bias when backtesting past dates.

Usage:
    python download_fundamentals.py --ticker NVDA
    python download_fundamentals.py --ticker NVDA --include-overview

Requires:
    ALPHA_VANTAGE_API_KEY in .env (or environment)
    pip install requests python-dateutil
"""

import os
import sys
import json
import time
import argparse
import requests
from datetime import datetime
from pathlib import Path

# Load .env from same directory
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass

# ── Config ─────────────────────────────────────────────────────────────────────

DATA_DIR = r"C:\Users\User\Desktop\tradeExperiment\tradeXplain\results\data"
AV_BASE_URL = "https://www.alphavantage.co/query"

# AV free tier: 5 calls/minute → sleep 13s between calls
SLEEP_BETWEEN_CALLS = 13.0

# ── Helpers ────────────────────────────────────────────────────────────────────

def get_av_key() -> str:
    key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if not key:
        print("ERROR: ALPHA_VANTAGE_API_KEY not set. Add it to tradeXplain/.env")
        sys.exit(1)
    return key


def output_dir(ticker: str) -> str:
    return os.path.join(DATA_DIR, "av_fundamentals", ticker.upper())


def fetch_av_endpoint(function_name: str, ticker: str, api_key: str) -> str:
    """
    Call one AV endpoint and return the raw response text.
    Raises SystemExit on rate limit so the user knows to wait and retry.
    """
    params = {
        "function": function_name,
        "symbol":   ticker.upper(),
        "apikey":   api_key,
    }
    try:
        resp = requests.get(AV_BASE_URL, params=params, timeout=30)
        resp.raise_for_status()

        # Check for rate limit response (comes back as 200 with JSON message)
        try:
            data = resp.json()
            if "Information" in data:
                msg = data["Information"]
                if "rate limit" in msg.lower() or "api key" in msg.lower():
                    print(f"\n  AV rate limit hit: {msg}")
                    print("  You have used your 25 free calls for today.")
                    print("  Wait until midnight UTC and re-run this script.\n")
                    sys.exit(1)
        except (ValueError, KeyError):
            pass  # response is not JSON (CSV data) — fine

        return resp.text

    except requests.exceptions.HTTPError as e:
        print(f"  HTTP error calling {function_name}: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"  Unexpected error calling {function_name}: {e}")
        sys.exit(1)


def index_reports_by_fiscal_date(raw_json: str, ticker: str, endpoint: str) -> dict:
    """
    Parse AV JSON response and re-index the reports lists into dicts keyed
    by fiscalDateEnding for O(1) lookup during backtests.

    Input AV format:
        {"annualReports": [...], "quarterlyReports": [...]}

    Output format:
        {
            "_meta": {...},
            "annualReports":    {"2024-01-28": {record}, ...},
            "quarterlyReports": {"2024-10-27": {record}, ...}
        }
    """
    try:
        data = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError) as e:
        print(f"  Failed to parse {endpoint} response: {e}")
        return {}

    result = {
        "_meta": {
            "ticker":        ticker.upper(),
            "endpoint":      endpoint,
            "downloaded_at": datetime.now().isoformat(timespec="seconds"),
            "source":        "alpha_vantage",
        },
        "annualReports":    {},
        "quarterlyReports": {},
    }

    for key in ("annualReports", "quarterlyReports"):
        reports = data.get(key, [])
        if not isinstance(reports, list):
            continue
        for report in reports:
            fiscal_date = report.get("fiscalDateEnding", "").strip()
            if fiscal_date:
                result[key][fiscal_date] = report

    return result


def save_json(path: str, data: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"  Saved → {path}")


def print_summary(data: dict, label: str):
    annual_count    = len(data.get("annualReports",    {}))
    quarterly_count = len(data.get("quarterlyReports", {}))

    annual_dates    = sorted(data.get("annualReports",    {}).keys())
    quarterly_dates = sorted(data.get("quarterlyReports", {}).keys())

    oldest_q = quarterly_dates[0]  if quarterly_dates else "n/a"
    newest_q = quarterly_dates[-1] if quarterly_dates else "n/a"

    print(f"    {label}: {annual_count} annual + {quarterly_count} quarterly reports")
    print(f"    Quarterly range: {oldest_q} → {newest_q}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Pre-download AV fundamental data with historical quarterly records."
    )
    parser.add_argument("--ticker", required=True, help="Stock ticker, e.g. NVDA")
    parser.add_argument(
        "--include-overview",
        action="store_true",
        help="Also download company OVERVIEW (current snapshot — not historically accurate).",
    )
    args = parser.parse_args()

    ticker  = args.ticker.upper()
    api_key = get_av_key()
    out_dir = output_dir(ticker)

    endpoints = [
        ("BALANCE_SHEET",    "balance_sheet"),
        ("CASH_FLOW",        "cashflow"),
        ("INCOME_STATEMENT", "income_statement"),
    ]
    if args.include_overview:
        endpoints.append(("OVERVIEW", "overview"))

    total_calls = len(endpoints)

    print(f"\n{'='*60}")
    print(f"  Ticker   : {ticker}")
    print(f"  Output   : {out_dir}")
    print(f"  AV calls : {total_calls}  (of your 25/day free limit)")
    print(f"{'='*60}\n")

    for i, (av_function, filename) in enumerate(endpoints, 1):
        print(f"  [{i}/{total_calls}] Fetching {av_function} ...", end=" ", flush=True)
        raw = fetch_av_endpoint(av_function, ticker, api_key)

        if av_function == "OVERVIEW":
            # OVERVIEW returns a flat dict, not reports arrays
            try:
                overview_data = json.loads(raw)
            except json.JSONDecodeError:
                print("parse error — skipping overview")
                continue

            result = {
                "_meta": {
                    "ticker":        ticker,
                    "endpoint":      "OVERVIEW",
                    "downloaded_at": datetime.now().isoformat(timespec="seconds"),
                    "source":        "alpha_vantage",
                    "warning": (
                        "OVERVIEW is a current-day snapshot, NOT historical. "
                        "P/E, market cap, EPS etc. reflect today's values, not "
                        "the backtest date. Use as background context only."
                    ),
                },
                "data": overview_data,
            }
            path = os.path.join(out_dir, f"{filename}.json")
            print(f"{len(overview_data)} fields")
            save_json(path, result)

        else:
            indexed = index_reports_by_fiscal_date(raw, ticker, av_function)
            if not indexed:
                print("no data returned — skipping")
                continue

            path = os.path.join(out_dir, f"{filename}.json")
            print("done")
            print_summary(indexed, av_function)
            save_json(path, indexed)

        if i < total_calls:
            print(f"  (waiting {SLEEP_BETWEEN_CALLS:.0f}s before next AV call...)\n")
            time.sleep(SLEEP_BETWEEN_CALLS)

    print(f"\n{'='*60}")
    print(f"  All done. Files saved to: {out_dir}")
    print()
    print("  During backtests the pipeline will read these files and")
    print("  filter quarterly reports to only show data available on")
    print("  the backtest date (fiscalDateEnding + 45 days <= curr_date).")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
