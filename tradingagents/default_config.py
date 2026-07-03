import os

DEFAULT_CONFIG = {
    # Project + results directories (keep same structure)
    "project_dir": os.path.abspath(os.path.join(os.path.dirname(__file__), ".")),
    "results_dir": os.getenv("TRADINGAGENTS_RESULTS_DIR", "./results"),

    # -------------------
    # DATA DIRECTORY SETUP
    # -------------------
    # Resolved relative to this file (tradingagents/default_config.py) so the
    # paths work on any machine regardless of OS or absolute location.
    "data_dir":       os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "data")),
    "data_cache_dir": os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "data_cache")),

    # -------------------
    # LLM SETTINGS
    # -------------------
    # You have OpenAI API key → we keep this
    "llm_provider": "openai",

    # Safe, supported OpenAI models
    "deep_think_llm": "gpt-4o",
    "quick_think_llm": "gpt-4o-mini",

    # OpenAI endpoint
    "backend_url": "https://api.openai.com/v1",

    # --- OPTIONAL OPENROUTER ---
    # If you later want OpenRouter, uncomment these:
    # "llm_provider": "openrouter",
    # "backend_url": "https://openrouter.ai/api/v1",

    # -------------------
    # OUTPUT MODE
    # -------------------
    # When True, agents emit structured JSON (Pydantic schemas) — the TradeXplain
    # "Structured Multi-Agent" variant (RO1 system c).
    # When False, agents emit free-form prose — the "Naive Multi-Agent" variant
    # (RO1 system b).
    "structured_output": True,

    # -------------------
    # DEBATE SETTINGS
    # -------------------
    "max_debate_rounds": 1,
    "max_risk_discuss_rounds": 1,
    "max_recur_limit": 100,

    # -------------------
    # EXECUTION MODE
    # -------------------
    # "ideal"    — zero friction: no stops, no position sizing, full capital per trade
    # "realistic" — ATR stops + fees + slippage + latency
    "execution_mode": "realistic",

    # -------------------
    # RISK MANAGEMENT SETTINGS
    # -------------------
    "risk_management": {
        "RISK_PCT_LONG": 0.01,
        "RISK_PCT_SHORT": 0.005,
        "MAX_NOTIONAL_PCT": 0.50,
        "STOP_ATR_MULT": 2.5,
        "TP_R_MULT": 3.0,
        "TRAIL_START_R": 1.0,
        "TRAIL_ATR_MULT": 1.0,
        "MAX_DAILY_LOSS_PCT": 0.03,
        "MAX_OPEN_POSITIONS": 5,
        "ATR_PERIOD": 14,
        # If ATR is unavailable, skip the trade to avoid undefined risk.
        "SKIP_TRADE_IF_NO_ATR": True,
        # Realistic-mode only: transaction costs
        "FEE_PCT": 0.001,          # 0.1% per trade (commission)
        "SLIPPAGE_BPS": 5,         # 5 basis points slippage per trade
        "USE_NEXT_BAR_OPEN": True, # Simulate latency by executing at next bar's open
    },

    # -------------------
    # DATA VENDORS
    # -------------------
    # You have yfinance + Alpha Vantage → this setup is correct
    "data_vendors": {
        "core_stock_apis": "yfinance",
        "technical_indicators": "yfinance",

        # Fundamentals: read pre-downloaded AV files first, yfinance fallback
        # Run download_fundamentals.py --ticker NVDA once to populate local files
        "fundamental_data": "local",
        "news_data": "local,openai",
    },

    # -------------------
    # TOOL LEVEL OVERRIDES
    # -------------------
    # Explicit fallback chains for fundamentals tools — ensures the order is
    # local → yfinance and never hits AV at runtime (preserving the 25/day budget)
    # Single-vendor = exclusive fallback (stops on first success, then auto-falls
    # back through VENDOR_METHODS declaration order if local files are missing).
    # Multi-vendor (comma-separated) = CONCATENATES results from all sources —
    # only use that for news where multiple sources enrich the data.
    "tool_vendors": {
        "get_fundamentals":      "local",
        "get_balance_sheet":     "local",
        "get_cashflow":          "local",
        "get_income_statement":  "local",
        "get_news":              "local",       # single-vendor: local first, auto-falls to yfinance/openai only if file missing
        "get_global_news":       "local",       # pre-downloaded AV; auto-falls to yfinance then openai if file missing
    },
}


# How to Verify the Config Works
#python -c "import tradingagents.default_config as c; print(c.DEFAULT_CONFIG)"
