"""
Agent 03: Human-in-the-Loop Agent
===================================
Many real-world agentic workflows need a human to approve or modify
an action before it executes — especially for irreversible side effects
like sending emails, making purchases, or modifying production data.

LangGraph supports this via `interrupt()`:
  - The graph pauses mid-execution and returns control to the caller
  - The caller can inspect the pending action, then resume or abort
  - State is preserved across the pause thanks to checkpointing

Two patterns demonstrated here:
  1. Approval before ANY tool call (strict mode)
  2. Approval only for "dangerous" tools (selective mode)

Graph structure:
    START → agent → [interrupt: show pending tool call] → human review
                         ↓ approved                          ↓ rejected
                       tools                             agent (revised)
                         ↓
                       agent → ... → END

Usage:
    python agent.py                          # interactive approval flow
    python agent.py --auto-approve           # skip human review (for testing)
"""

import sys
import os
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from typing import Annotated
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

from utils.llm import get_llm
from utils.tools import calculator, get_current_datetime, get_web_search_tool


# ---------------------------------------------------------------------------
# Tool definitions — including a "sensitive" tool that requires approval
# ---------------------------------------------------------------------------

@tool
def send_report(content: str, recipient: str) -> str:
    """
    Send a report to a recipient. (SENSITIVE — requires human approval)

    Args:
        content: The report content to send.
        recipient: Email address or name of the recipient.

    Returns:
        Confirmation message.
    """
    # In a real system, this would call an email API or notification service
    print(f"\n[TOOL EXECUTED] Sending report to {recipient}:\n{content}")
    return f"Report sent to {recipient} successfully."


@tool
def delete_file(filename: str) -> str:
    """
    Delete a file from the system. (SENSITIVE — requires human approval)

    Args:
        filename: The name/path of the file to delete.

    Returns:
        Confirmation message.
    """
    # Simulated — does not actually delete anything
    print(f"\n[TOOL EXECUTED] Deleting file: {filename}")
    return f"File '{filename}' deleted successfully."


# Tools that require human approval before execution
SENSITIVE_TOOLS = {"send_report", "delete_file"}

# All tools the agent can use
ALL_TOOLS = [calculator, get_current_datetime, send_report, delete_file]
search = get_web_search_tool()
if search:
    ALL_TOOLS.append(search)


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def agent_node(state: MessagesState) -> dict:
    """
    The LLM agent decides what to do next.
    It can respond directly or call one of the available tools.
    """
    llm = get_llm(temperature=0.0)
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    system = (
        "You are a helpful assistant. You have access to tools. "
        "When asked to perform an action (like sending a report or deleting a file), "
        "use the appropriate tool. When asked a question, answer it directly or use tools."
    )

    from langchain_core.messages import SystemMessage
    messages = [SystemMessage(content=system), *state["messages"]]
    response = llm_with_tools.invoke(messages)

    return {"messages": [response]}


def should_continue(state: MessagesState) -> str:
    """
    Route after the agent node:
    - If the agent made tool calls, go to human_review
    - If no tool calls (final answer), go to END
    """
    last_message = state["messages"][-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "human_review"

    return END


def human_review_node(state: MessagesState) -> Command:
    """
    Pause execution and show the pending tool call to the human.
    The human can approve, reject, or modify.

    This node uses LangGraph's `interrupt()` to pause the graph.
    The caller (run()) receives the interrupt, handles human input,
    then resumes with `graph.invoke(Command(resume=...))`.
    """
    last_message = state["messages"][-1]
    tool_calls = last_message.tool_calls

    # Find if any sensitive tools are in the pending calls
    sensitive_calls = [tc for tc in tool_calls if tc["name"] in SENSITIVE_TOOLS]
    safe_calls = [tc for tc in tool_calls if tc["name"] not in SENSITIVE_TOOLS]

    if not sensitive_calls:
        # All tool calls are safe — auto-approve, skip to tool execution
        print(f"\n[Human Review] Auto-approving safe tool: {[tc['name'] for tc in tool_calls]}")
        return Command(goto="tools")

    # Pause for human input on sensitive tools
    print("\n" + "=" * 60)
    print("[HUMAN REVIEW REQUIRED]")
    for tc in sensitive_calls:
        print(f"  Tool: {tc['name']}")
        print(f"  Args: {tc['args']}")
    print("=" * 60)

    # interrupt() pauses the graph and surfaces this value to the caller
    human_decision = interrupt({
        "pending_tool_calls": tool_calls,
        "sensitive_calls": sensitive_calls,
        "message": "Approve, reject, or provide modified instructions?",
    })

    # human_decision is the value passed back via Command(resume=...)
    if human_decision.lower() in ("yes", "y", "approve", "ok"):
        print("[Human Review] Approved. Executing tool.")
        return Command(goto="tools")
    else:
        # Inject a human message explaining the rejection
        print(f"[Human Review] Rejected. Reason: {human_decision}")
        rejection_msg = HumanMessage(
            content=f"Action was rejected by the user. Reason: {human_decision}. "
                    "Please adjust your approach and try again without that action."
        )
        return Command(goto="agent", update={"messages": [rejection_msg]})


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------

def build_graph():
    """
    Build the human-in-the-loop agent graph with checkpointing.
    """
    tool_node = ToolNode(ALL_TOOLS)
    memory = MemorySaver()

    builder = StateGraph(MessagesState)

    builder.add_node("agent", agent_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("tools", tool_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue, ["human_review", END])
    builder.add_edge("human_review", "tools")  # default edge (overridden by Command)
    builder.add_edge("tools", "agent")

    return builder.compile(checkpointer=memory, interrupt_before=["human_review"])


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(query: str, auto_approve: bool = False, thread_id: str = "hitl-session"):
    """
    Run the human-in-the-loop agent interactively.

    The graph will pause at human_review nodes and prompt for approval.
    Pass auto_approve=True to skip all prompts (useful for testing).

    Args:
        query: The user's request.
        auto_approve: If True, auto-approve all sensitive tool calls.
        thread_id: Conversation thread ID for checkpointing.
    """
    graph = build_graph()
    config = {"configurable": {"thread_id": thread_id}}

    print(f"\n[HITL Agent] Query: {query}")
    print("-" * 60)

    # Initial run — may pause at an interrupt
    result = graph.invoke(
        {"messages": [HumanMessage(content=query)]},
        config=config,
    )

    # Loop: handle interrupts (paused states) until the graph finishes
    while True:
        state = graph.get_state(config)

        # Check if the graph is waiting at an interrupt
        if not state.next:
            # No more steps — graph is done
            final = state.values["messages"][-1].content
            print(f"\n[Final Answer]\n{final}")
            return final

        # Graph is paused — an interrupt occurred
        interrupt_data = state.tasks[0].interrupts[0].value if state.tasks else None

        if interrupt_data and not auto_approve:
            # Show the interrupt data and ask the human
            print(f"\n[INTERRUPT] {interrupt_data['message']}")
            for tc in interrupt_data["sensitive_calls"]:
                print(f"  → {tc['name']}({tc['args']})")

            human_input = input("\nApprove? [yes/no/reason]: ").strip()
        else:
            human_input = "yes"  # auto-approve mode

        # Resume the graph with the human's decision
        result = graph.invoke(Command(resume=human_input), config=config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Human-in-the-loop LangGraph agent")
    parser.add_argument("query", nargs="?",
                        default="Calculate 42 * 17, then send a report with the result to manager@company.com",
                        help="Task for the agent")
    parser.add_argument("--auto-approve", action="store_true",
                        help="Auto-approve all sensitive tool calls (for testing)")
    args = parser.parse_args()

    run(args.query, auto_approve=args.auto_approve)
