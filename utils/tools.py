"""
Shared tool definitions used across multiple agents.

Tools are defined using the @tool decorator from LangChain.
Each tool is a plain Python function — LangGraph/LangChain handles
schema generation, serialization, and execution automatically.
"""

import os
import math
import datetime
from langchain_core.tools import tool


@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the result.

    Args:
        expression: A Python math expression string, e.g. "2 ** 10" or "math.sqrt(144)".

    Returns:
        The result as a string, or an error message.
    """
    try:
        # Only allow safe math operations — no arbitrary code execution
        allowed_names = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
        result = eval(expression, {"__builtins__": {}}, allowed_names)  # noqa: S307
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"


@tool
def get_current_datetime() -> str:
    """
    Return the current date and time in ISO 8601 format.

    Useful when the agent needs to know today's date for context.
    """
    return datetime.datetime.now().isoformat()


def get_web_search_tool():
    """
    Return a Tavily web search tool if TAVILY_API_KEY is set, else None.

    Tavily is a search API designed for LLM agents — it returns clean,
    LLM-friendly summaries rather than raw HTML.
    """
    if not os.getenv("TAVILY_API_KEY"):
        return None

    from langchain_community.tools.tavily_search import TavilySearchResults
    return TavilySearchResults(max_results=3)


def build_tool_list(include_search: bool = True) -> list:
    """
    Build a list of tools for an agent.

    Args:
        include_search: Whether to include the Tavily web search tool.
                        Falls back gracefully if TAVILY_API_KEY is not set.

    Returns:
        List of LangChain tool objects.
    """
    tools = [calculator, get_current_datetime]

    if include_search:
        search = get_web_search_tool()
        if search:
            tools.append(search)
        else:
            print("[tools] TAVILY_API_KEY not set — web search disabled.")

    return tools
