from dotenv import load_dotenv

from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG


def main() -> None:
    load_dotenv()  # Load .env at the start

    config = DEFAULT_CONFIG.copy()
    config["deep_think_llm"] = "gpt-4o"
    config["quick_think_llm"] = "gpt-4o-mini"
    config["max_debate_rounds"] = 1
    config["data_vendors"] = {
        "core_stock_apis": "yfinance",
        "technical_indicators": "yfinance",
        "fundamental_data": "alpha_vantage",
        "news_data": "alpha_vantage",
    }

    ta = TradingAgentsGraph(
        selected_analysts=["market", "social", "news", "fundamentals"],
        debug=True,
        config=config,
    )

    final_state, decision = ta.propagate("NVDA", "2024-02-20")

    print("\n==============================")
    print(" FINAL TRADING DECISION ")
    print("==============================")
    print(decision)


if __name__ == "__main__":
    main()
