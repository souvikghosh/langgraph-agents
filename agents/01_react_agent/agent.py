"""
Agent 01: ReAct Agent
=====================
The ReAct (Reasoning + Acting) pattern is the foundation of most LLM agents.
The agent thinks step-by-step, decides which tool to use, observes the result,
then thinks again — looping until it has a final answer.

LangGraph provides `create_react_agent` as a prebuilt implementation.
Under the hood it builds a StateGraph with two nodes:
  - `agent` (LLM decides: answer or call a tool)
  - `tools` (executes the chosen tool, returns result)

The loop continues until the agent produces a final message with no tool call.

Usage:
    python agent.py "What is 2 to the power of 32?"
    python agent.py "What is today's date?"
    python agent.py "Search for the latest news on LangGraph"  # requires TAVILY_API_KEY
"""

import sys
import os

# Allow imports from the project root (utils/)
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

from utils.llm import get_llm
from utils.tools import build_tool_list


def build_agent():
    """
    Build and return a compiled ReAct agent graph.

    MemorySaver enables conversation memory — the agent remembers prior
    turns within the same thread_id. Pass a new thread_id to start fresh.
    """
    llm = get_llm(temperature=0.0)
    tools = build_tool_list(include_search=True)
    memory = MemorySaver()

    # create_react_agent compiles the graph automatically.
    # The `state_modifier` arg (optional) lets you inject a system prompt.
    agent = create_react_agent(
        model=llm,
        tools=tools,
        checkpointer=memory,
        state_modifier=(
            "You are a helpful assistant with access to tools. "
            "Think step by step. Use tools when you need to look something up "
            "or perform a calculation. Be concise in your final answer."
        ),
    )
    return agent


def run(query: str, thread_id: str = "default") -> str:
    """
    Run the agent on a single query and return the final response text.

    Args:
        query: The user's question or task.
        thread_id: Conversation thread ID. Same thread = shared memory across calls.

    Returns:
        The agent's final text response.
    """
    agent = build_agent()

    # LangGraph config: thread_id scopes the checkpointer memory
    config = {"configurable": {"thread_id": thread_id}}

    print(f"\n[ReAct Agent] Query: {query}")
    print("-" * 50)

    # Stream events so we can see intermediate reasoning steps
    for event in agent.stream(
        {"messages": [HumanMessage(content=query)]},
        config=config,
        stream_mode="values",
    ):
        # Each event is a state snapshot — we only print new messages
        last_message = event["messages"][-1]
        last_message.pretty_print()

    # Return the final AI message content
    return event["messages"][-1].content


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "What is the square root of 1764?"
    result = run(query)
    print(f"\n[Final Answer]\n{result}")
