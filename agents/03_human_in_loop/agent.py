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

Two modes demonstrated here:
  1. Interactive: pauses and asks for terminal input on sensitive tools
  2. Auto-approve (--auto-approve): skips all prompts, useful for testing

Graph structure:
    START → agent → should_continue?
                       ├── no tool calls → END
                       └── tool calls → human_review
                                            ├── approved → tools → agent
                                            └── rejected → agent (revised)

Usage:
    python agent.py                          # interactive approval flow
    python agent.py --auto-approve           # skip human review (for testing)
"""

import sys
import os
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

from utils.llm import get_llm
from utils.tools import calculator, get_current_datetime, get_web_search_tool


# ---------------------------------------------------------------------------
# Tool definitions — including "sensitive" tools that require approval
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
_search = get_web_search_tool()
if _search:
    ALL_TOOLS.append(_search)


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
        "use the appropriate tool. When asked a question, answer directly or use tools."
    )

    messages = [SystemMessage(content=system), *state["messages"]]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


def should_continue(state: MessagesState) -> str:
    """
    Route after the agent node:
    - If the agent made tool calls → go to human_review
    - If no tool calls (final answer) → END
    """
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "human_review"
    return END


def human_review_node(state: MessagesState) -> Command:
    """
    Gate for sensitive tool calls.

    Uses LangGraph's `interrupt()` to pause execution mid-node and surface
    the pending action to the caller. When resumed via `Command(resume=value)`,
    `interrupt()` returns that value and the node continues.

    Safe tools are auto-approved without pausing.
    Sensitive tools (send_report, delete_file) require explicit approval.
    """
    last_message = state["messages"][-1]
    tool_calls = last_message.tool_calls

    sensitive_calls = [tc for tc in tool_calls if tc["name"] in SENSITIVE_TOOLS]

    if not sensitive_calls:
        # All pending tool calls are safe — execute without interrupting
        print(f"\n[Human Review] Auto-approving safe tools: {[tc['name'] for tc in tool_calls]}")
        return Command(goto="tools")

    # Surface the sensitive tool calls to the human via interrupt()
    # interrupt() pauses the graph here and returns the value passed to
    # Command(resume=...) when the caller resumes.
    print("\n" + "=" * 60)
    print("[HUMAN REVIEW REQUIRED]")
    for tc in sensitive_calls:
        print(f"  Tool : {tc['name']}")
        print(f"  Args : {tc['args']}")
    print("=" * 60)

    human_decision = interrupt({
        "pending_tool_calls": tool_calls,
        "sensitive_calls": sensitive_calls,
        "message": "Approve, reject, or provide a reason for rejection.",
    })

    if human_decision.strip().lower() in ("yes", "y", "approve", "ok"):
        print("[Human Review] Approved. Executing tool.")
        return Command(goto="tools")
    else:
        # Inject a rejection message so the agent can revise its approach
        print(f"[Human Review] Rejected. Reason: {human_decision}")
        rejection_msg = HumanMessage(
            content=(
                f"The action was rejected by the user. Reason: {human_decision}. "
                "Please adjust your approach and try again without performing that action."
            )
        )
        return Command(goto="agent", update={"messages": [rejection_msg]})


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------

def build_graph():
    """
    Build the human-in-the-loop agent graph.

    Checkpointing (MemorySaver) is required for interrupt/resume to work —
    the graph must be able to persist state across the pause.

    We do NOT use `interrupt_before` at compile time; instead, the
    `interrupt()` call inside human_review_node controls the pause point.
    This gives the node logic full control over when to interrupt vs. auto-approve.
    """
    tool_node = ToolNode(ALL_TOOLS)
    memory = MemorySaver()

    builder = StateGraph(MessagesState)

    builder.add_node("agent", agent_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("tools", tool_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue, ["human_review", END])
    # human_review returns a Command that overrides this default edge
    builder.add_edge("human_review", "tools")
    builder.add_edge("tools", "agent")

    return builder.compile(checkpointer=memory)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(query: str, auto_approve: bool = False, thread_id: str = "hitl-session"):
    """
    Run the human-in-the-loop agent interactively.

    Args:
        query: The user's request.
        auto_approve: If True, auto-approve all sensitive tool calls (for testing).
        thread_id: Conversation thread ID. Each unique ID gets its own memory.
    """
    graph = build_graph()
    config = {"configurable": {"thread_id": thread_id}}

    print(f"\n[HITL Agent] Query: {query}")
    print("-" * 60)

    # First invoke — runs until completion or an interrupt
    graph.invoke({"messages": [HumanMessage(content=query)]}, config=config)

    # Loop: handle any interrupts until the graph finishes
    while True:
        state = graph.get_state(config)

        if not state.next:
            # No pending nodes — graph has finished
            final = state.values["messages"][-1].content
            print(f"\n[Final Answer]\n{final}")
            return final

        # Graph is paused at an interrupt() call — extract the interrupt payload
        interrupt_data = None
        if state.tasks:
            interrupts = state.tasks[0].interrupts
            if interrupts:
                interrupt_data = interrupts[0].value

        if interrupt_data and not auto_approve:
            print(f"\n[INTERRUPT] {interrupt_data.get('message', 'Review required')}")
            for tc in interrupt_data.get("sensitive_calls", []):
                print(f"  → {tc['name']}({tc['args']})")
            human_input = input("\nApprove? [yes/no/reason]: ").strip()
        else:
            # Auto-approve mode or no interrupt data — resume with approval
            human_input = "yes"

        # Resume the graph, passing the human's decision back to interrupt()
        graph.invoke(Command(resume=human_input), config=config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Human-in-the-loop LangGraph agent")
    parser.add_argument(
        "query",
        nargs="?",
        default="Calculate 42 * 17, then send a report with the result to manager@company.com",
        help="Task for the agent",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Auto-approve all sensitive tool calls (for testing)",
    )
    args = parser.parse_args()
    run(args.query, auto_approve=args.auto_approve)
