from typing import Annotated
from datetime import datetime
from dateutil.relativedelta import relativedelta
import yfinance as yf
import os
from .stockstats_utils import StockstatsUtils
import pandas as pd

def get_YFin_data_online(
    symbol: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
):

    datetime.strptime(start_date, "%Y-%m-%d")
    datetime.strptime(end_date, "%Y-%m-%d")

    # Create ticker object
    ticker = yf.Ticker(symbol.upper())

    # Fetch historical data for the specified date range
    data = ticker.history(start=start_date, end=end_date)

    # Check if data is empty
    if data.empty:
        return (
            f"No data found for symbol '{symbol}' between {start_date} and {end_date}"
        )

    # Remove timezone info from index for cleaner output
    if data.index.tz is not None:
        data.index = data.index.tz_localize(None)

    # Round numerical values to 2 decimal places for cleaner display
    numeric_columns = ["Open", "High", "Low", "Close", "Adj Close"]
    for col in numeric_columns:
        if col in data.columns:
            data[col] = data[col].round(2)

    # Convert DataFrame to CSV string
    csv_string = data.to_csv()

    # Add header information
    header = f"# Stock data for {symbol.upper()} from {start_date} to {end_date}\n"
    header += f"# Total records: {len(data)}\n"
    header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

    return header + csv_string


def get_yfinance_news(
    symbol: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """Fetch company news from yfinance and filter by date range."""
    datetime.strptime(start_date, "%Y-%m-%d")
    datetime.strptime(end_date, "%Y-%m-%d")

    ticker = yf.Ticker(symbol.upper())
    news_items = ticker.news or []
    if not news_items:
        return ""

    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)

    filtered = []
    for item in news_items:
        content = item.get("content", {}) if isinstance(item, dict) else {}
        pub_date = content.get("pubDate")
        title = content.get("title", "")
        summary = content.get("summary", "")
        url = (
            content.get("canonicalUrl", {}) or {}
        ).get("url", "")

        if not pub_date:
            continue
        try:
            pub_dt = pd.to_datetime(pub_date).tz_localize(None)
        except Exception:
            continue

        if pub_dt < start_dt or pub_dt > end_dt + pd.Timedelta(days=1):
            continue

        filtered.append(
            {
                "date": pub_dt.strftime("%Y-%m-%d"),
                "title": title,
                "summary": summary,
                "url": url,
            }
        )

    if not filtered:
        return ""

    news_str = ""
    for news in filtered:
        url_part = f"\nSource: {news['url']}" if news["url"] else ""
        news_str += f"### {news['date']} - {news['title']}\n\n{news['summary']}{url_part}\n\n"

    return f"## {symbol.upper()} yfinance News, from {start_date} to {end_date}:\n\n{news_str}"

def get_stock_stats_indicators_window(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "technical indicator to get the analysis and report of"],
    curr_date: Annotated[
        str, "The current trading date you are trading on, YYYY-mm-dd"
    ],
    look_back_days: Annotated[int, "how many days to look back"],
) -> str:

    best_ind_params = {
        # Moving Averages
        "close_50_sma": (
            "50 SMA: A medium-term trend indicator. "
            "Usage: Identify trend direction and serve as dynamic support/resistance. "
            "Tips: It lags price; combine with faster indicators for timely signals."
        ),
        "close_200_sma": (
            "200 SMA: A long-term trend benchmark. "
            "Usage: Confirm overall market trend and identify golden/death cross setups. "
            "Tips: It reacts slowly; best for strategic trend confirmation rather than frequent trading entries."
        ),
        "close_10_ema": (
            "10 EMA: A responsive short-term average. "
            "Usage: Capture quick shifts in momentum and potential entry points. "
            "Tips: Prone to noise in choppy markets; use alongside longer averages for filtering false signals."
        ),
        # MACD Related
        "macd": (
            "MACD: Computes momentum via differences of EMAs. "
            "Usage: Look for crossovers and divergence as signals of trend changes. "
            "Tips: Confirm with other indicators in low-volatility or sideways markets."
        ),
        "macds": (
            "MACD Signal: An EMA smoothing of the MACD line. "
            "Usage: Use crossovers with the MACD line to trigger trades. "
            "Tips: Should be part of a broader strategy to avoid false positives."
        ),
        "macdh": (
            "MACD Histogram: Shows the gap between the MACD line and its signal. "
            "Usage: Visualize momentum strength and spot divergence early. "
            "Tips: Can be volatile; complement with additional filters in fast-moving markets."
        ),
        # Momentum Indicators
        "rsi": (
            "RSI: Measures momentum to flag overbought/oversold conditions. "
            "Usage: Apply 70/30 thresholds and watch for divergence to signal reversals. "
            "Tips: In strong trends, RSI may remain extreme; always cross-check with trend analysis."
        ),
        # Volatility Indicators
        "boll": (
            "Bollinger Middle: A 20 SMA serving as the basis for Bollinger Bands. "
            "Usage: Acts as a dynamic benchmark for price movement. "
            "Tips: Combine with the upper and lower bands to effectively spot breakouts or reversals."
        ),
        "boll_ub": (
            "Bollinger Upper Band: Typically 2 standard deviations above the middle line. "
            "Usage: Signals potential overbought conditions and breakout zones. "
            "Tips: Confirm signals with other tools; prices may ride the band in strong trends."
        ),
        "boll_lb": (
            "Bollinger Lower Band: Typically 2 standard deviations below the middle line. "
            "Usage: Indicates potential oversold conditions. "
            "Tips: Use additional analysis to avoid false reversal signals."
        ),
        "atr": (
            "ATR: Averages true range to measure volatility. "
            "Usage: Set stop-loss levels and adjust position sizes based on current market volatility. "
            "Tips: It's a reactive measure, so use it as part of a broader risk management strategy."
        ),
        # Volume-Based Indicators
        "vwma": (
            "VWMA: A moving average weighted by volume. "
            "Usage: Confirm trends by integrating price action with volume data. "
            "Tips: Watch for skewed results from volume spikes; use in combination with other volume analyses."
        ),
        "mfi": (
            "MFI: The Money Flow Index is a momentum indicator that uses both price and volume to measure buying and selling pressure. "
            "Usage: Identify overbought (>80) or oversold (<20) conditions and confirm the strength of trends or reversals. "
            "Tips: Use alongside RSI or MACD to confirm signals; divergence between price and MFI can indicate potential reversals."
        ),
    }

    if indicator not in best_ind_params:
        supported = list(best_ind_params.keys())
        return (
            f"Indicator '{indicator}' is not supported. "
            f"Please call get_indicators again using one of the supported indicator names: {supported}"
        )

    end_date = curr_date
    curr_date_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    before = curr_date_dt - relativedelta(days=look_back_days)

    # Optimized: Get stock data once and calculate indicators for all dates
    try:
        indicator_data = _get_stock_stats_bulk(symbol, indicator, curr_date)
        
        # Generate the date range we need
        current_dt = curr_date_dt
        date_values = []
        
        while current_dt >= before:
            date_str = current_dt.strftime('%Y-%m-%d')
            
            # Look up the indicator value for this date
            if date_str in indicator_data:
                indicator_value = indicator_data[date_str]
            else:
                indicator_value = "N/A: Not a trading day (weekend or holiday)"
            
            date_values.append((date_str, indicator_value))
            current_dt = current_dt - relativedelta(days=1)
        
        # Build the result string
        ind_string = ""
        for date_str, value in date_values:
            ind_string += f"{date_str}: {value}\n"
        
    except Exception as e:
        print(f"Error getting bulk stockstats data: {e}")
        # Fallback to original implementation if bulk method fails
        ind_string = ""
        curr_date_dt = datetime.strptime(curr_date, "%Y-%m-%d")
        while curr_date_dt >= before:
            indicator_value = get_stockstats_indicator(
                symbol, indicator, curr_date_dt.strftime("%Y-%m-%d")
            )
            ind_string += f"{curr_date_dt.strftime('%Y-%m-%d')}: {indicator_value}\n"
            curr_date_dt = curr_date_dt - relativedelta(days=1)

    result_str = (
        f"## {indicator} values from {before.strftime('%Y-%m-%d')} to {end_date}:\n\n"
        + ind_string
        + "\n\n"
        + best_ind_params.get(indicator, "No description available.")
    )

    return result_str


def _get_stock_stats_bulk(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "technical indicator to calculate"],
    curr_date: Annotated[str, "current date for reference"]
) -> dict:
    """
    Optimized bulk calculation of stock stats indicators.
    Fetches data once and calculates indicator for all available dates.
    Returns dict mapping date strings to indicator values.
    """
    from .config import get_config
    import pandas as pd
    from stockstats import wrap
    import os
    
    config = get_config()
    online = config["data_vendors"]["technical_indicators"] != "local"
    
    if not online:
        # Local data path
        try:
            data = pd.read_csv(
                os.path.join(
                    config.get("data_cache_dir", "data"),
                    f"{symbol}-YFin-data-2015-01-01-2025-03-25.csv",
                )
            )
            df = wrap(data)
        except FileNotFoundError:
            raise Exception("Stockstats fail: Yahoo Finance data not fetched yet!")
    else:
        # Online data fetching with caching
        today_date = pd.Timestamp.today()
        curr_date_dt = pd.to_datetime(curr_date)
        
        end_date = today_date
        start_date = today_date - pd.DateOffset(years=15)
        start_date_str = start_date.strftime("%Y-%m-%d")
        end_date_str = end_date.strftime("%Y-%m-%d")
        
        os.makedirs(config["data_cache_dir"], exist_ok=True)
        
        data_file = os.path.join(
            config["data_cache_dir"],
            f"{symbol}-YFin-data-{start_date_str}-{end_date_str}.csv",
        )
        
        if os.path.exists(data_file):
            data = pd.read_csv(data_file)
            data["Date"] = pd.to_datetime(data["Date"])
        else:
            data = yf.download(
                symbol,
                start=start_date_str,
                end=end_date_str,
                multi_level_index=False,
                progress=False,
                auto_adjust=True,
            )
            data = data.reset_index()
            data.to_csv(data_file, index=False)
        
        df = wrap(data)
        df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
    
    # Calculate the indicator for all rows at once
    df[indicator]  # This triggers stockstats to calculate the indicator
    
    # Create a dictionary mapping date strings to indicator values
    result_dict = {}
    for _, row in df.iterrows():
        date_str = row["Date"]
        indicator_value = row[indicator]
        
        # Handle NaN/None values
        if pd.isna(indicator_value):
            result_dict[date_str] = "N/A"
        else:
            result_dict[date_str] = str(indicator_value)
    
    return result_dict


def get_stockstats_indicator(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "technical indicator to get the analysis and report of"],
    curr_date: Annotated[
        str, "The current trading date you are trading on, YYYY-mm-dd"
    ],
) -> str:

    curr_date_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    curr_date = curr_date_dt.strftime("%Y-%m-%d")

    try:
        indicator_value = StockstatsUtils.get_stock_stats(
            symbol,
            indicator,
            curr_date,
        )
    except Exception as e:
        print(
            f"Error getting stockstats indicator data for indicator {indicator} on {curr_date}: {e}"
        )
        return ""

    return str(indicator_value)


def get_balance_sheet(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency of data: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date (not used for yfinance)"] = None
):
    """Get balance sheet data from yfinance."""
    try:
        ticker_obj = yf.Ticker(ticker.upper())
        
        if freq.lower() == "quarterly":
            data = ticker_obj.quarterly_balance_sheet
        else:
            data = ticker_obj.balance_sheet

        if data.empty:
            return f"No balance sheet data found for symbol '{ticker}'"

        data = data.iloc[:, :4]  # keep 4 most recent periods
        csv_string = data.to_csv()
        
        # Add header information
        header = f"# Balance Sheet data for {ticker.upper()} ({freq})\n"
        header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        return header + csv_string
        
    except Exception as e:
        return f"Error retrieving balance sheet for {ticker}: {str(e)}"


def get_cashflow(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency of data: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date (not used for yfinance)"] = None
):
    """Get cash flow data from yfinance."""
    try:
        ticker_obj = yf.Ticker(ticker.upper())
        
        if freq.lower() == "quarterly":
            data = ticker_obj.quarterly_cashflow
        else:
            data = ticker_obj.cashflow

        if data.empty:
            return f"No cash flow data found for symbol '{ticker}'"

        data = data.iloc[:, :4]  # keep 4 most recent periods
        csv_string = data.to_csv()
        
        # Add header information
        header = f"# Cash Flow data for {ticker.upper()} ({freq})\n"
        header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        return header + csv_string
        
    except Exception as e:
        return f"Error retrieving cash flow for {ticker}: {str(e)}"


def get_income_statement(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency of data: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date (not used for yfinance)"] = None
):
    """Get income statement data from yfinance."""
    try:
        ticker_obj = yf.Ticker(ticker.upper())
        
        if freq.lower() == "quarterly":
            data = ticker_obj.quarterly_income_stmt
        else:
            data = ticker_obj.income_stmt

        if data.empty:
            return f"No income statement data found for symbol '{ticker}'"

        data = data.iloc[:, :4]  # keep 4 most recent periods
        csv_string = data.to_csv()
        
        # Add header information
        header = f"# Income Statement data for {ticker.upper()} ({freq})\n"
        header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        return header + csv_string
        
    except Exception as e:
        return f"Error retrieving income statement for {ticker}: {str(e)}"


def get_fundamentals_yfinance(
    ticker: Annotated[str, "ticker symbol of the company"],
    curr_date: Annotated[str, "current date (not used for yfinance)"] = None,
) -> str:
    """Get company fundamentals summary from yfinance .info (~80 fields)."""
    try:
        ticker_obj = yf.Ticker(ticker.upper())
        info = ticker_obj.info
        if not info or len(info) < 3:
            return f"No fundamentals data found for symbol '{ticker}'"

        fields = {
            "Company Name": info.get("longName"),
            "Sector": info.get("sector"),
            "Industry": info.get("industry"),
            "Description": info.get("longBusinessSummary"),
            "Market Cap": info.get("marketCap"),
            "Enterprise Value": info.get("enterpriseValue"),
            "P/E Ratio (TTM)": info.get("trailingPE"),
            "Forward P/E": info.get("forwardPE"),
            "PEG Ratio": info.get("pegRatio"),
            "Price/Book": info.get("priceToBook"),
            "EPS (TTM)": info.get("trailingEps"),
            "Forward EPS": info.get("forwardEps"),
            "Revenue (TTM)": info.get("totalRevenue"),
            "Revenue Growth": info.get("revenueGrowth"),
            "Gross Margins": info.get("grossMargins"),
            "Operating Margins": info.get("operatingMargins"),
            "Profit Margins": info.get("profitMargins"),
            "Return on Equity": info.get("returnOnEquity"),
            "Return on Assets": info.get("returnOnAssets"),
            "Total Cash": info.get("totalCash"),
            "Total Debt": info.get("totalDebt"),
            "Debt/Equity": info.get("debtToEquity"),
            "Current Ratio": info.get("currentRatio"),
            "Quick Ratio": info.get("quickRatio"),
            "Beta": info.get("beta"),
            "52-Week High": info.get("fiftyTwoWeekHigh"),
            "52-Week Low": info.get("fiftyTwoWeekLow"),
            "Analyst Target Price": info.get("targetMeanPrice"),
            "Analyst Recommendation": info.get("recommendationKey"),
            "Number of Analysts": info.get("numberOfAnalystOpinions"),
        }

        result = f"## Company Fundamentals for {ticker.upper()} (via yfinance)\n\n"
        for key, value in fields.items():
            if value is not None and value != "N/A":
                result += f"- **{key}**: {value}\n"

        return result

    except Exception as e:
        return f"Error retrieving fundamentals for {ticker}: {str(e)}"


def get_insider_sentiment_yfinance(
    ticker: Annotated[str, "ticker symbol of the company"],
    curr_date: Annotated[str, "current date (not used for yfinance)"] = None,
) -> str:
    """Derive insider sentiment from recent insider transactions via yfinance."""
    try:
        ticker_obj = yf.Ticker(ticker.upper())
        transactions = ticker_obj.insider_transactions

        if transactions is None or (hasattr(transactions, "empty") and transactions.empty):
            return f"No insider transaction data available for {ticker}"

        transactions = transactions.copy()

        buy_keywords = ["purchase", "buy", "acquisition"]
        sell_keywords = ["sale", "sell", "disposition"]

        # Transaction type may be in "Transaction", "Text", or similar columns
        search_col = None
        for col in ["Transaction", "transaction", "Text", "text", "Type", "type"]:
            if col in transactions.columns:
                col_vals = transactions[col].dropna().astype(str)
                if col_vals.str.lower().str.contains("|".join(buy_keywords + sell_keywords), na=False).any():
                    search_col = col
                    break

        if search_col:
            tx_lower = transactions[search_col].astype(str).str.lower().fillna("")
            buys = transactions[tx_lower.str.contains("|".join(buy_keywords), na=False)]
            sells = transactions[tx_lower.str.contains("|".join(sell_keywords), na=False)]
        else:
            buys = transactions.iloc[0:0]
            sells = transactions.iloc[0:0]

        val_col = next((c for c in ["Value", "value", "Shares", "shares"] if c in transactions.columns), None)
        buy_value = buys[val_col].sum() if val_col and not buys.empty else 0
        sell_value = sells[val_col].sum() if val_col and not sells.empty else 0

        if buy_value > sell_value:
            sentiment = "BULLISH"
        elif sell_value > buy_value:
            sentiment = "BEARISH"
        else:
            sentiment = "NEUTRAL"

        result = f"## Insider Sentiment for {ticker.upper()} (via yfinance)\n\n"
        result += f"- **Overall Sentiment:** {sentiment}\n"
        result += f"- **Recent Buy Transactions:** {len(buys)}"
        if val_col:
            result += f" (Total Value: ${buy_value:,.0f})"
        result += "\n"
        result += f"- **Recent Sell Transactions:** {len(sells)}"
        if val_col:
            result += f" (Total Value: ${sell_value:,.0f})"
        result += "\n\n"
        result += "### Recent Insider Transactions (last 10):\n"
        result += transactions.head(10).to_string()

        return result

    except Exception as e:
        return f"Error retrieving insider sentiment for {ticker}: {str(e)}"


def get_global_news_yfinance(
    curr_date: str,
    look_back_days: int = 7,
    limit: int = 10,
) -> str:
    """
    Retrieve global/macro market news using yfinance keyword search.

    Searches for broad macro topics (Fed, inflation, markets) and filters
    out any articles published AFTER curr_date to prevent look-ahead bias.

    For historical backtest dates (e.g. Jan 2024): yfinance Search only
    returns current articles, so the look-ahead filter removes them all and
    the function returns an empty section. The news analyst prompt handles
    this gracefully — it falls back to extracting macro context from
    company-specific articles. This is honest; OpenAI would hallucinate.

    For recent/current dates: returns real market headlines.
    """
    search_queries = [
        "stock market economy",
        "Federal Reserve interest rates",
        "inflation economic outlook",
        "global markets trading",
    ]

    all_news = []
    seen_titles = set()

    try:
        curr_dt = datetime.strptime(curr_date, "%Y-%m-%d")

        for query in search_queries:
            try:
                search = yf.Search(query=query, news_count=limit, enable_fuzzy_query=True)
                articles = search.news if hasattr(search, "news") and search.news else []
            except Exception:
                continue

            for article in articles:
                # Handle both flat and nested yfinance structures
                if "content" in article:
                    content = article["content"]
                    title     = content.get("title", "")
                    summary   = content.get("summary", "")
                    publisher = (content.get("provider") or {}).get("displayName", "Unknown")
                    url_obj   = content.get("canonicalUrl") or content.get("clickThroughUrl") or {}
                    link      = url_obj.get("url", "")
                    pub_str   = content.get("pubDate", "")
                    pub_date  = None
                    if pub_str:
                        try:
                            pub_date = datetime.fromisoformat(pub_str.replace("Z", "+00:00")).replace(tzinfo=None)
                        except (ValueError, AttributeError):
                            pass
                else:
                    title     = article.get("title", "")
                    summary   = ""
                    publisher = article.get("publisher", "Unknown")
                    link      = article.get("link", "")
                    pub_date  = None

                if not title or title in seen_titles:
                    continue

                # Look-ahead guard: skip articles published after curr_date
                if pub_date and pub_date > curr_dt + relativedelta(days=1):
                    continue

                seen_titles.add(title)
                all_news.append({
                    "title":     title,
                    "summary":   summary,
                    "publisher": publisher,
                    "link":      link,
                })

            if len(all_news) >= limit:
                break

        start_dt   = curr_dt - relativedelta(days=look_back_days)
        start_date = start_dt.strftime("%Y-%m-%d")

        if not all_news:
            # Honest empty response — news analyst will use company news for macro context
            return f"## Global Market News, from {start_date} to {curr_date}:\n\n(No global news available for this date range.)\n"

        news_str = ""
        for item in all_news[:limit]:
            news_str += f"### {item['title']} (source: {item['publisher']})\n"
            if item["summary"]:
                news_str += f"{item['summary']}\n"
            if item["link"]:
                news_str += f"Link: {item['link']}\n"
            news_str += "\n"

        return f"## Global Market News, from {start_date} to {curr_date}:\n\n{news_str}"

    except Exception as e:
        return f"Error fetching global news: {str(e)}"


def get_insider_transactions(
    ticker: Annotated[str, "ticker symbol of the company"],
    curr_date: Annotated[str, "current date (not used for yfinance)"] = None,
):
    """Get insider transactions data from yfinance."""
    try:
        ticker_obj = yf.Ticker(ticker.upper())
        data = ticker_obj.insider_transactions
        
        if data is None or data.empty:
            return f"No insider transactions data found for symbol '{ticker}'"
            
        # Convert to CSV string for consistency with other functions
        csv_string = data.to_csv()
        
        # Add header information
        header = f"# Insider Transactions data for {ticker.upper()}\n"
        header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        return header + csv_string
        
    except Exception as e:
        return f"Error retrieving insider transactions for {ticker}: {str(e)}"
