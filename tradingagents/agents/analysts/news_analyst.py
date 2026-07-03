from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import time
import json
from tradingagents.agents.utils.agent_utils import get_news, get_global_news
from tradingagents.agents.utils.schemas import AnalystReport
from tradingagents.dataflows.config import get_config


def create_news_analyst(llm, config=None):
    config = config or {}
    structured = config.get("structured_output", False)

    def news_analyst_node(state):
        current_date = state["trade_date"]
        ticker = state["company_of_interest"]

        tools = [
            get_news,
            get_global_news,
        ]

        system_message = (
            "You are a news researcher tasked with analyzing recent news and trends over the past week. Please write a comprehensive report of the current state of the world that is relevant for trading and macroeconomics. Use the available tools: get_news(query, start_date, end_date) for company-specific or targeted news searches, and get_global_news(curr_date, look_back_days, limit) for broader macroeconomic news. "
            "Important: If get_global_news is unavailable or returns no results, do not treat this as a failure — instead focus entirely on get_news and extract broader macro context from the company-specific articles (e.g. sector trends, interest rate mentions, competitor news, regulatory references). Use get_news with multiple queries (e.g. sector ETF, competitor names, macro keywords like 'Fed', 'inflation', 'earnings') to compensate for missing global news. "
            "Do not simply state the trends are mixed, provide detailed and finegrained analysis and insights that may help traders make decisions."
            + """ Make sure to append a Markdown table at the end of the report to organize key points in the report, organized and easy to read."""
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful AI assistant, collaborating with other assistants."
                    " Use the provided tools to progress towards answering the question."
                    " If you are unable to fully answer, that's OK; another assistant with different tools"
                    " will help where you left off. Execute what you can to make progress."
                    " If you or any other assistant has the FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL** or deliverable,"
                    " prefix your response with FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL** so the team knows to stop."
                    " You have access to the following tools: {tool_names}.\n{system_message}"
                    "For your reference, the current date is {current_date}. We are looking at the company {ticker}",
                ),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(tool_names=", ".join([tool.name for tool in tools]))
        prompt = prompt.partial(current_date=current_date)
        prompt = prompt.partial(ticker=ticker)

        chain = prompt | llm.bind_tools(tools)
        result = chain.invoke(state["messages"])

        report = ""

        if len(result.tool_calls) == 0:
            if structured:
                structured_llm = llm.with_structured_output(AnalystReport)
                structured_report = structured_llm.invoke(
                    f"Based on the following news analysis for {ticker} on {current_date}, "
                    f"produce a structured analyst report:\n\n{result.content}"
                )
                report = structured_report.model_dump_json()
            else:
                report = result.content

        return {
            "messages": [result],
            "news_report": report,
        }

    return news_analyst_node
