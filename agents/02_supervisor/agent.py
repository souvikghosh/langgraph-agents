"""
Agent 02: Multi-Agent Supervisor
=================================
The supervisor pattern coordinates multiple specialized sub-agents.
A central "supervisor" LLM sees the conversation and decides which
specialist to delegate to next, or when the task is complete.

Graph structure:
                    ┌──────────────┐
                    │  SUPERVISOR  │ ◄──────────────────┐
                    └──────┬───────┘                    │
               ┌───────────┼───────────┐                │
               ▼           ▼           ▼                │
         [researcher]  [analyst]   [writer]              │
               └───────────┴───────────┘                │
                           │  (returns result)           │
                           └────────────────────────────►┘
                                                         │
                                                       FINISH

Each sub-agent is a ReAct agent with its own specialized prompt.
After each sub-agent completes, control returns to the supervisor.
The supervisor decides: delegate further or FINISH.

Usage:
    python agent.py "Research transformer architecture and write a 3-bullet summary"
"""

import sys
import os
from typing import Annotated, Literal, TypedDict

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent

from utils.llm import get_llm
from utils.tools import build_tool_list, calculator, get_current_datetime


# ---------------------------------------------------------------------------
# Custom state
# ---------------------------------------------------------------------------

class SupervisorState(TypedDict):
    """
    State for the supervisor graph.

    Uses a custom TypedDict instead of MessagesState so we can store the
    supervisor's routing decision (`next_worker`) alongside the messages.

    The `add_messages` reducer appends new messages rather than overwriting,
    which is the correct behaviour for a conversation-style graph.
    """
    messages: Annotated[list, add_messages]
    next_worker: str  # set by supervisor_node, read by route_after_supervisor


# ---------------------------------------------------------------------------
# Sub-agent definitions
# ---------------------------------------------------------------------------

def make_researcher_agent():
    """Researcher: gathers information using web search and retrieval tools."""
    tools = build_tool_list(include_search=True)
    return create_react_agent(
        model=get_llm(),
        tools=tools,
        state_modifier=(
            "You are a research specialist. Your job is to gather accurate, "
            "up-to-date information on the topic given to you. Be thorough. "
            "Cite key facts. Do NOT write summaries or opinions — just facts."
        ),
    )


def make_analyst_agent():
    """Analyst: interprets data, runs calculations, identifies patterns."""
    tools = [calculator, get_current_datetime]
    return create_react_agent(
        model=get_llm(),
        tools=tools,
        state_modifier=(
            "You are a data analyst. Your job is to analyze the information "
            "provided and produce structured insights, comparisons, or calculations. "
            "Be precise. Use numbers when available."
        ),
    )


def make_writer_agent():
    """Writer: takes research/analysis and produces clean, readable output."""
    return create_react_agent(
        model=get_llm(),
        tools=[],  # writer doesn't need tools — just synthesizes
        state_modifier=(
            "You are a technical writer. Your job is to take raw research and "
            "analysis and produce a clear, well-structured final response. "
            "Be concise. Use bullet points or sections where appropriate."
        ),
    )


# ---------------------------------------------------------------------------
# Supervisor logic
# ---------------------------------------------------------------------------

WORKERS = ["researcher", "analyst", "writer"]
FINISH = "FINISH"

SUPERVISOR_SYSTEM_PROMPT = f"""You are a supervisor coordinating a team of specialists:
- researcher: Gathers facts and information using web search
- analyst: Performs calculations and data analysis
- writer: Synthesizes information into a clear final response

Given the conversation so far, decide who should act next.
If the task is fully complete and the user has a good final answer, respond with FINISH.

Respond with ONLY one of: {", ".join(WORKERS + [FINISH])}
"""


def supervisor_node(state: SupervisorState) -> dict:
    """
    Supervisor decides which worker to route to next, or ends the conversation.
    Stores the decision in `next_worker` — a proper field on SupervisorState.
    """
    llm = get_llm(temperature=0.0)

    messages = [
        SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT),
        *state["messages"],
        HumanMessage(content="Who should act next? Reply with one word only."),
    ]

    response = llm.invoke(messages)
    next_worker = response.content.strip()

    # Guard: if the LLM returns something unexpected, default to FINISH
    if next_worker not in WORKERS + [FINISH]:
        next_worker = FINISH

    print(f"\n[Supervisor] → routing to: {next_worker}")

    # Only update next_worker — don't re-emit the full message list
    return {"next_worker": next_worker}


def route_after_supervisor(
    state: SupervisorState,
) -> Literal["researcher", "analyst", "writer", "__end__"]:
    """
    Conditional edge: reads next_worker from state and returns the node name.
    """
    next_worker = state.get("next_worker", FINISH)
    if next_worker == FINISH:
        return END
    return next_worker


def make_worker_node(agent, name: str):
    """
    Wrap a sub-agent so it can be used as a LangGraph node.
    The sub-agent receives the full message history and appends its response.
    """
    def worker_node(state: SupervisorState) -> dict:
        print(f"\n[{name.capitalize()}] Working...")
        # Pass only the messages field — that's all sub-agents need
        result = agent.invoke({"messages": state["messages"]})
        # Tag the last message with the worker's name for traceability
        last_msg = result["messages"][-1]
        last_msg.name = name
        return {"messages": result["messages"]}

    worker_node.__name__ = name
    return worker_node


# ---------------------------------------------------------------------------
# Build the supervisor graph
# ---------------------------------------------------------------------------

def build_supervisor_graph():
    """Assemble the supervisor + worker nodes into a LangGraph StateGraph."""
    researcher = make_researcher_agent()
    analyst = make_analyst_agent()
    writer = make_writer_agent()

    builder = StateGraph(SupervisorState)

    builder.add_node("supervisor", supervisor_node)
    builder.add_node("researcher", make_worker_node(researcher, "researcher"))
    builder.add_node("analyst", make_worker_node(analyst, "analyst"))
    builder.add_node("writer", make_worker_node(writer, "writer"))

    # Entry point: always start at supervisor
    builder.add_edge(START, "supervisor")

    # Supervisor decides the next step via conditional edges
    builder.add_conditional_edges("supervisor", route_after_supervisor)

    # After each worker finishes, return to supervisor
    builder.add_edge("researcher", "supervisor")
    builder.add_edge("analyst", "supervisor")
    builder.add_edge("writer", "supervisor")

    return builder.compile()


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(query: str) -> str:
    """
    Run the multi-agent supervisor on a query.

    Args:
        query: The user's task. Complex tasks work best here — the supervisor
               will delegate to the right specialists automatically.

    Returns:
        The final response from the writer (or last active agent).
    """
    graph = build_supervisor_graph()

    print(f"\n[Supervisor Graph] Task: {query}")
    print("=" * 60)

    result = graph.invoke({
        "messages": [HumanMessage(content=query)],
        "next_worker": "",
    })

    return result["messages"][-1].content


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else (
        "Research what LangGraph is and write a 3-bullet summary of its key features."
    )
    answer = run(task)
    print(f"\n[Final Output]\n{answer}")
