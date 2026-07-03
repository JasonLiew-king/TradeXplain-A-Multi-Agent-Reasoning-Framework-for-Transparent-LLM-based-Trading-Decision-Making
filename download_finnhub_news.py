"""
download_finnhub_news.py
------------------------
One-time script to pre-download Finnhub company news AND Alpha Vantage news
sentiment, storing everything in the format tradeXplain's local data vendor
already expects.

Finnhub provides reliable historical headlines going back years.
Alpha Vantage NEWS_SENTIMENT enriches those articles with pre-computed
sentiment scores (Bullish/Bearish labels + numeric scores). The two sources
are merged into a single local file — the backtest pipeline never hits either
API at runtime.

Two modes:

MODE 1 — Company news (--ticker):
    Downloads Finnhub headlines + AV sentiment for a specific ticker.
    Output: results/data/finnhub_data/news_data/{TICKER}_data_formatted.json

MODE 2 — Global market news (--global-market):
    Downloads AV NEWS_SENTIMENT with topics=financial_markets (no ticker filter).
    Captures macro/economic headlines: Fed, inflation, markets, earnings season.
    Output: results/data/finnhub_data/news_data/GLOBAL_MARKET_data_formatted.json
    This is what the global_news agent reads for historical backtests.

Expected JSON structure (both modes):
    {
        "2024-01-02": [
            {"headline": "...", "summary": "... [AV Sentiment: Bullish (0.42)]"},
            ...
        ],
        "2024-01-03": [...],
        ...
    }

AV coverage note:
    AV free tier news typically goes back ~2 years. For older dates AV will
    return 0 articles — the script prints this clearly per chunk so you know
    exactly where AV sentiment coverage ends.

Usage:
    # Company news + sentiment:
    python download_finnhub_news.py --ticker NVDA --start 2024-01-01 --end 2024-03-31
    python download_finnhub_news.py --ticker NVDA --start 2022-01-01 --end 2022-06-30

    # Global market news (used by get_global_news agent):
    python download_finnhub_news.py --global-market --start 2024-01-01 --end 2024-03-31

Requires:
    FINNHUB_API_KEY and ALPHA_VANTAGE_API_KEY in .env (or environment)
    pip install requests python-dateutil
"""

import os
import sys
import json
import time
import argparse
import requests
from datetime import datetime, timedelta
from collections import defaultdict
from pathlib import Path

# Load .env from the same directory as this script (tradeXplain/.env)
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass  # dotenv not installed — fall back to manually set env vars

# ── Config ─────────────────────────────────────────────────────────────────────

# Must match default_config.py → "data_dir"
DATA_DIR = r"C:\Users\User\Desktop\tradeExperiment\tradeXplain\results\data"

FINNHUB_NEWS_URL = "https://finnhub.io/api/v1/company-news"
AV_NEWS_URL      = "https://www.alphavantage.co/query"

# Finnhub free tier: 60 calls/minute → 1.1s sleep is safe
FINNHUB_SLEEP = 1.1

# AV free tier: 5 calls/minute → 12s sleep between AV calls
AV_SLEEP = 12.0

# Fetch in 30-day windows to keep response sizes manageable
CHUNK_DAYS = 30

# ── API key helpers ────────────────────────────────────────────────────────────

def get_finnhub_key() -> str:
    key = os.getenv("FINNHUB_API_KEY")
    if not key:
        print("ERROR: FINNHUB_API_KEY not set. Add it to tradeXplain/.env")
        sys.exit(1)
    return key


def get_av_key() -> str | None:
    """Returns AV key or None — AV enrichment is optional, not fatal if missing."""
    return os.getenv("ALPHA_VANTAGE_API_KEY")


# ── Date chunking ──────────────────────────────────────────────────────────────

def date_chunks(start: str, end: str, chunk_days: int):
    """Yield (chunk_start, chunk_end) pairs covering [start, end]."""
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt   = datetime.strptime(end,   "%Y-%m-%d")
    cursor   = start_dt
    while cursor <= end_dt:
        chunk_end = min(cursor + timedelta(days=chunk_days - 1), end_dt)
        yield cursor.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")
        cursor = chunk_end + timedelta(days=1)


# ── Finnhub fetch ──────────────────────────────────────────────────────────────

def fetch_finnhub_chunk(ticker: str, start: str, end: str, api_key: str) -> list[dict]:
    params = {
        "symbol": ticker.upper(),
        "from":   start,
        "to":     end,
        "token":  api_key,
    }
    try:
        resp = requests.get(FINNHUB_NEWS_URL, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and "error" in data:
            print(f"    Finnhub error: {data['error']}")
            return []
        return data if isinstance(data, list) else []
    except requests.exceptions.HTTPError as e:
        if resp.status_code == 429:
            print("    Finnhub rate limit — waiting 60s...")
            time.sleep(60)
            return fetch_finnhub_chunk(ticker, start, end, api_key)
        print(f"    Finnhub HTTP error: {e}")
        return []
    except Exception as e:
        print(f"    Finnhub error: {e}")
        return []


def finnhub_articles_to_daily(articles: list[dict]) -> dict[str, list[dict]]:
    """Convert Finnhub article list → {date: [{headline, summary}, ...]}."""
    daily: dict[str, list] = defaultdict(list)
    for article in articles:
        ts = article.get("datetime")
        if not ts:
            continue
        try:
            date_str = datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")
        except (OSError, OverflowError, ValueError):
            continue
        headline = article.get("headline", "").strip()
        summary  = article.get("summary",  "").strip()
        if not headline:
            continue
        daily[date_str].append({"headline": headline, "summary": summary})
    return dict(daily)


# ── Alpha Vantage sentiment fetch ──────────────────────────────────────────────

def fetch_av_chunk(ticker: str, start: str, end: str, av_key: str) -> list[dict]:
    """
    Fetch AV NEWS_SENTIMENT for a date window.
    Returns list of feed items, or [] if nothing returned / error.
    """
    # AV date format: YYYYMMDDTHHMM
    time_from = datetime.strptime(start, "%Y-%m-%d").strftime("%Y%m%dT0000")
    time_to   = datetime.strptime(end,   "%Y-%m-%d").strftime("%Y%m%dT2359")

    params = {
        "function":  "NEWS_SENTIMENT",
        "tickers":   ticker.upper(),
        "time_from": time_from,
        "time_to":   time_to,
        "sort":      "LATEST",
        "limit":     "1000",
        "apikey":    av_key,
    }
    try:
        resp = requests.get(AV_NEWS_URL, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()

        # AV rate limit message comes back as JSON with "Information" key
        if "Information" in data:
            msg = data["Information"]
            if "rate limit" in msg.lower() or "api key" in msg.lower():
                print(f"    AV rate limit hit: {msg}")
                return []

        feed = data.get("feed", [])
        return feed if isinstance(feed, list) else []

    except Exception as e:
        print(f"    AV fetch error: {e}")
        return []


def av_articles_to_daily(feed: list[dict], ticker: str) -> dict[str, list[dict]]:
    """
    Convert AV feed items → {date: [{headline, summary}, ...]}
    Summary includes sentiment tag: "[AV Sentiment: Bullish (0.42); NVDA: Bullish (0.51)]"
    """
    daily: dict[str, list] = defaultdict(list)
    ticker_upper = ticker.upper()

    for item in feed:
        # AV date format: "20240103T143000"
        pub_str = item.get("time_published", "")
        if not pub_str or len(pub_str) < 8:
            continue
        try:
            date_str = datetime.strptime(pub_str[:8], "%Y%m%d").strftime("%Y-%m-%d")
        except ValueError:
            continue

        headline = item.get("title", "").strip()
        if not headline:
            continue

        base_summary = item.get("summary", "").strip()

        # Build sentiment tag from overall + per-ticker scores
        overall_label = item.get("overall_sentiment_label", "")
        overall_score = item.get("overall_sentiment_score", "")

        ticker_label = ""
        ticker_score = ""
        for ts in item.get("ticker_sentiment", []):
            if ts.get("ticker", "").upper() == ticker_upper:
                ticker_label = ts.get("ticker_sentiment_label", "")
                ticker_score = ts.get("ticker_sentiment_score", "")
                break

        sentiment_tag = ""
        if overall_label:
            score_str = f" ({float(overall_score):.3f})" if overall_score != "" else ""
            sentiment_tag = f"[AV Sentiment: {overall_label}{score_str}"
            if ticker_label:
                t_score_str = f" ({float(ticker_score):.3f})" if ticker_score != "" else ""
                sentiment_tag += f"; {ticker_upper}: {ticker_label}{t_score_str}"
            sentiment_tag += "]"

        summary = f"{base_summary} {sentiment_tag}".strip() if sentiment_tag else base_summary

        daily[date_str].append({"headline": headline, "summary": summary})

    return dict(daily)


# ── Merge helpers ──────────────────────────────────────────────────────────────

def merge_dicts(existing: dict, new: dict) -> dict:
    """Merge new articles into existing dict; deduplicate by headline per day."""
    merged = dict(existing)
    for date_str, articles in new.items():
        if date_str not in merged:
            merged[date_str] = articles
        else:
            existing_headlines = {a["headline"] for a in merged[date_str]}
            for article in articles:
                if article["headline"] not in existing_headlines:
                    merged[date_str].append(article)
                    existing_headlines.add(article["headline"])
    return merged


def load_existing(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                print("  Warning: existing file is corrupt, starting fresh.")
    return {}


def save(path: str, data: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ── Global market news (AV topics=financial_markets, no ticker) ────────────────

def fetch_av_global_market_chunk(start: str, end: str, av_key: str) -> list[dict]:
    """
    Fetch AV NEWS_SENTIMENT for macro/market topics (no ticker filter).
    topics=financial_markets covers Fed, inflation, earnings season, markets.
    Returns list of feed items, or [] on error / empty.
    """
    time_from = datetime.strptime(start, "%Y-%m-%d").strftime("%Y%m%dT0000")
    time_to   = datetime.strptime(end,   "%Y-%m-%d").strftime("%Y%m%dT2359")

    params = {
        "function":  "NEWS_SENTIMENT",
        "topics":    "financial_markets",
        "time_from": time_from,
        "time_to":   time_to,
        "sort":      "LATEST",
        "limit":     "1000",
        "apikey":    av_key,
    }
    try:
        resp = requests.get(AV_NEWS_URL, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        if "Information" in data:
            msg = data["Information"]
            if "rate limit" in msg.lower() or "api key" in msg.lower():
                print(f"    AV rate limit hit: {msg}")
                return []
        feed = data.get("feed", [])
        return feed if isinstance(feed, list) else []
    except Exception as e:
        print(f"    AV global market fetch error: {e}")
        return []


def av_global_articles_to_daily(feed: list[dict]) -> dict[str, list[dict]]:
    """
    Convert AV global market feed → {date: [{headline, summary}, ...]}
    Summary tag: "[AV Sentiment: Bullish (0.42)]" (no per-ticker breakdown)
    """
    daily: dict[str, list] = defaultdict(list)
    for item in feed:
        pub_str = item.get("time_published", "")
        if not pub_str or len(pub_str) < 8:
            continue
        try:
            date_str = datetime.strptime(pub_str[:8], "%Y%m%d").strftime("%Y-%m-%d")
        except ValueError:
            continue
        headline = item.get("title", "").strip()
        if not headline:
            continue
        base_summary  = item.get("summary", "").strip()
        overall_label = item.get("overall_sentiment_label", "")
        overall_score = item.get("overall_sentiment_score", "")

        sentiment_tag = ""
        if overall_label:
            score_str = f" ({float(overall_score):.3f})" if overall_score != "" else ""
            sentiment_tag = f"[AV Sentiment: {overall_label}{score_str}]"

        summary = f"{base_summary} {sentiment_tag}".strip() if sentiment_tag else base_summary
        daily[date_str].append({"headline": headline, "summary": summary})

    return dict(daily)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Pre-download Finnhub/AV news into tradeXplain local format."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ticker",        help="Company ticker, e.g. NVDA (company news mode)")
    mode.add_argument("--global-market", action="store_true",
                      help="Download AV global market news (topics=financial_markets)")
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end",   required=True, help="End date YYYY-MM-DD")
    args = parser.parse_args()

    av_key = get_av_key()
    chunks = list(date_chunks(args.start, args.end, CHUNK_DAYS))

    # ── MODE 2: Global market news ─────────────────────────────────────────────
    if args.global_market:
        if not av_key:
            print("ERROR: ALPHA_VANTAGE_API_KEY not set. Global market news requires AV.")
            sys.exit(1)

        output_path = os.path.join(
            DATA_DIR, "finnhub_data", "news_data", "GLOBAL_MARKET_data_formatted.json"
        )
        print(f"\n{'='*60}")
        print(f"  Mode       : Global market news (topics=financial_markets)")
        print(f"  Date range : {args.start} → {args.end}")
        print(f"  Output     : {output_path}")
        print(f"  AV calls   : {len(chunks)}  (1 per 30-day chunk, ~{len(chunks)*AV_SLEEP:.0f}s total)")
        print(f"{'='*60}\n")

        existing_data = load_existing(output_path)
        all_av: dict[str, list] = {}
        av_total = 0
        av_empty_chunks = 0

        for i, (chunk_start, chunk_end) in enumerate(chunks, 1):
            print(f"  [{i}/{len(chunks)}] AV global {chunk_start} → {chunk_end} ...", end=" ", flush=True)
            feed  = fetch_av_global_market_chunk(chunk_start, chunk_end, av_key)
            daily = av_global_articles_to_daily(feed)
            count = sum(len(v) for v in daily.values())
            av_total += count

            if count == 0:
                av_empty_chunks += 1
                print("0 articles  ← AV free tier coverage ends here")
            else:
                print(f"{count} articles across {len(daily)} days")

            all_av.update(daily)
            if i < len(chunks):
                time.sleep(AV_SLEEP)

        merged = merge_dicts(existing_data, all_av)
        save(output_path, merged)

        print(f"\n{'='*60}")
        print(f"  Done.")
        print(f"  AV global articles: {av_total}")
        if av_empty_chunks:
            print(f"  Note: {av_empty_chunks} chunk(s) had no AV coverage (historical limit).")
        print(f"  Total days in file: {len(merged)}  (includes prior downloads)")
        print(f"  Saved to          : {output_path}")
        print(f"{'='*60}\n")
        return

    # ── MODE 1: Company news ───────────────────────────────────────────────────
    ticker      = args.ticker.upper()
    finnhub_key = get_finnhub_key()

    output_path = os.path.join(
        DATA_DIR, "finnhub_data", "news_data", f"{ticker}_data_formatted.json"
    )

    print(f"\n{'='*60}")
    print(f"  Ticker     : {ticker}")
    print(f"  Date range : {args.start} → {args.end}")
    print(f"  Output     : {output_path}")
    print(f"  AV key     : {'found ✓' if av_key else 'not set — skipping AV sentiment'}")
    print(f"{'='*60}\n")

    existing_data = load_existing(output_path)

    # ── Pass 1: Finnhub headlines ──────────────────────────────────────────────
    print("[ Pass 1 / 2 ] Finnhub headlines")
    all_finnhub: dict[str, list] = {}
    finnhub_total = 0

    for i, (chunk_start, chunk_end) in enumerate(chunks, 1):
        print(f"  [{i}/{len(chunks)}] {chunk_start} → {chunk_end} ...", end=" ", flush=True)
        articles = fetch_finnhub_chunk(ticker, chunk_start, chunk_end, finnhub_key)
        daily    = finnhub_articles_to_daily(articles)
        count    = sum(len(v) for v in daily.values())
        finnhub_total += count
        print(f"{count} articles across {len(daily)} days")
        all_finnhub.update(daily)
        if i < len(chunks):
            time.sleep(FINNHUB_SLEEP)

    print(f"\n  Finnhub total: {finnhub_total} articles\n")

    # ── Pass 2: AV sentiment enrichment ───────────────────────────────────────
    all_av: dict[str, list] = {}
    av_total = 0
    av_empty_chunks = 0

    if av_key:
        print("[ Pass 2 / 2 ] Alpha Vantage sentiment enrichment")
        print(f"  (sleeping {AV_SLEEP}s between calls — AV free tier limit)\n")

        for i, (chunk_start, chunk_end) in enumerate(chunks, 1):
            print(f"  [{i}/{len(chunks)}] AV {chunk_start} → {chunk_end} ...", end=" ", flush=True)
            feed  = fetch_av_chunk(ticker, chunk_start, chunk_end, av_key)
            daily = av_articles_to_daily(feed, ticker)
            count = sum(len(v) for v in daily.values())
            av_total += count

            if count == 0:
                av_empty_chunks += 1
                print("0 articles  ← AV free tier coverage ends here")
            else:
                print(f"{count} articles across {len(daily)} days")

            all_av.update(daily)
            if i < len(chunks):
                time.sleep(AV_SLEEP)

        print(f"\n  AV total: {av_total} sentiment-enriched articles")
        if av_empty_chunks:
            print(f"  Note: {av_empty_chunks} chunk(s) had no AV coverage — Finnhub headlines still stored for those dates.")
        print()
    else:
        print("[ Pass 2 / 2 ] Skipping AV sentiment (no ALPHA_VANTAGE_API_KEY found)\n")

    # ── Merge: existing → Finnhub → AV → save ─────────────────────────────────
    merged = merge_dicts(existing_data, all_finnhub)
    merged = merge_dicts(merged, all_av)
    save(output_path, merged)

    total_days = len(merged)
    print(f"{'='*60}")
    print(f"  Done.")
    print(f"  Finnhub articles  : {finnhub_total}")
    print(f"  AV articles       : {av_total}")
    print(f"  Total days in file: {total_days}  (includes prior downloads)")
    print(f"  Saved to          : {output_path}")
    print(f"{'='*60}\n")

    if finnhub_total == 0 and av_total == 0:
        print("  WARNING: No articles at all were returned.")
        print("  Check: FINNHUB_API_KEY valid? Ticker correct? Network OK?\n")


if __name__ == "__main__":
    main()
