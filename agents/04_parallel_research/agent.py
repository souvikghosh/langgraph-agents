"""
Agent 04: Parallel Research Agent
===================================
Sequential agents process tasks one at a time. When tasks are independent,
that's wasteful — you can fan-out to multiple agents in parallel,
then fan-in to synthesize their outputs.

LangGraph supports this via the `Send` API:
  - A "dispatch" node creates N parallel branches dynamically
  - Each branch runs independently as a sub-graph
  - A "synthesizer" node waits for all branches to finish, then merges

This pattern is ideal for:
  - Researching multiple topics simultaneously
  - Running the same task on different inputs
  - Generating alternatives in parallel (e.g., 3 essay drafts)

Graph structure:
    START → dispatch ──► research_worker (topic 1) ──┐
                     ──► research_worker (topic 2) ──┤
                     ──► research_worker (topic 3) ──┴──► synthesize → END

Usage:
    python agent.py "Compare Python, Go, and Rust for backend development"
    python agent.py "Analyze pros and cons of solar, wind, and nuclear energy"
"""

import sys
import os
import operator

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from typing import Annotated, TypedDict
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from utils.llm import get_llm
from utils.tools import build_tool_list


# ---------------------------------------------------------------------------
# State schemas
# ---------------------------------------------------------------------------

class ResearchTopic(TypedDict):
    """State for a single parallel research worker."""
    topic: str          # The specific topic this worker should research
    findings: str       # The worker's research output (populated after running)


class ParallelResearchState(TypedDict):
    """
    Top-level state for the parallel research graph.

    The `findings` field uses `operator.add` as a reducer — each parallel
    branch appends its result to the list rather than overwriting it.
    This is how LangGraph merges state from parallel branches.
    """
    original_query: str
    topics: list[str]                                   # Topics to research in parallel
    findings: Annotated[list[ResearchTopic], operator.add]  # Merged results from all workers
    final_report: str                                   # Synthesized final output


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def parse_topics_node(state: ParallelResearchState) -> dict:
    """
    Ask the LLM to decompose the user's query into 3 independent research topics.

    This is the "planner" step — it figures out what to research in parallel.
    """
    llm = get_llm(temperature=0.0)

    messages = [
        SystemMessage(content=(
            "You are a research planner. Break the user's query into exactly 3 "
            "independent sub-topics that can be researched in parallel. "
            "Return ONLY a numbered list, one topic per line, no extra text."
        )),
        HumanMessage(content=state["original_query"]),
    ]

    response = llm.invoke(messages)

    # Parse the numbered list into a clean list of strings
    lines = [
        line.strip().lstrip("0123456789.-) ").strip()
        for line in response.content.strip().split("\n")
        if line.strip()
    ]
    topics = lines[:3]  # Take at most 3

    print(f"\n[Dispatch] Researching {len(topics)} topics in parallel:")
    for i, t in enumerate(topics, 1):
        print(f"  {i}. {t}")

    return {"topics": topics}


def dispatch_node(state: ParallelResearchState) -> list[Send]:
    """
    Fan-out: create one parallel Send per topic.

    Each Send targets the `research_worker` node with that topic's sub-state.
    LangGraph runs all of these branches concurrently (or in fast sequence
    depending on executor configuration).
    """
    return [
        Send("research_worker", {"topic": topic, "findings": ""})
        for topic in state["topics"]
    ]


def research_worker_node(state: ResearchTopic) -> dict:
    """
    One parallel research worker. Researches its assigned topic and returns findings.

    This node runs N times concurrently (once per topic from dispatch_node).
    """
    llm = get_llm(temperature=0.0)
    tools = build_tool_list(include_search=True)

    # Use tool-augmented LLM if tools available, else just LLM
    if tools:
        from langgraph.prebuilt import create_react_agent
        agent = create_react_agent(
            model=llm,
            tools=tools,
            state_modifier=(
                "You are a research specialist. Research the given topic thoroughly. "
                "Provide 3-5 key facts, data points, or insights. Be specific and concise."
            ),
        )
        result = agent.invoke({"messages": [HumanMessage(content=f"Research this topic: {state['topic']}")]})
        findings = result["messages"][-1].content
    else:
        response = llm.invoke([
            SystemMessage(content=(
                "You are a research specialist. Provide 3-5 key facts about the given topic. "
                "Be specific and concise."
            )),
            HumanMessage(content=f"Research this topic: {state['topic']}"),
        ])
        findings = response.content

    print(f"\n[Worker] Finished: {state['topic'][:50]}...")

    # Return a list — the `operator.add` reducer will append this to the parent state's findings
    return {"findings": [{"topic": state["topic"], "findings": findings}]}


def synthesize_node(state: ParallelResearchState) -> dict:
    """
    Fan-in: all parallel branches have completed.
    Synthesize the individual findings into a coherent final report.
    """
    llm = get_llm(temperature=0.3)  # slight creativity for the synthesis

    # Build a structured prompt with all research findings
    findings_text = "\n\n".join(
        f"### {item['topic']}\n{item['findings']}"
        for item in state["findings"]
    )

    messages = [
        SystemMessage(content=(
            "You are a research synthesizer. You have received parallel research "
            "from multiple specialists. Combine their findings into a single, "
            "coherent, well-structured response to the original query. "
            "Use headers for each topic. End with a brief overall conclusion."
        )),
        HumanMessage(content=(
            f"Original query: {state['original_query']}\n\n"
            f"Research findings:\n{findings_text}"
        )),
    ]

    response = llm.invoke(messages)
    print("\n[Synthesizer] Report complete.")

    return {"final_report": response.content}


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------

def build_graph():
    """
    Assemble the parallel research graph.

    Flow: parse_topics → dispatch (fan-out) → N×research_worker → synthesize (fan-in)
    """
    builder = StateGraph(ParallelResearchState)

    builder.add_node("parse_topics", parse_topics_node)
    builder.add_node("research_worker", research_worker_node)
    builder.add_node("synthesize", synthesize_node)

    # Entry: parse the query into topics
    builder.add_edge(START, "parse_topics")

    # Fan-out: dispatch creates Send() objects pointing to research_worker
    builder.add_conditional_edges("parse_topics", dispatch_node, ["research_worker"])

    # Fan-in: all research_worker branches converge at synthesize
    builder.add_edge("research_worker", "synthesize")

    builder.add_edge("synthesize", END)

    return builder.compile()


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(query: str) -> str:
    """
    Run the parallel research agent on a comparison or multi-topic query.

    Args:
        query: A question that naturally decomposes into 3+ parallel topics.
               Works best for comparisons, pros/cons, multi-factor analyses.

    Returns:
        A synthesized research report as a string.
    """
    graph = build_graph()

    print(f"\n[Parallel Research Agent] Query: {query}")
    print("=" * 60)

    result = graph.invoke({
        "original_query": query,
        "topics": [],
        "findings": [],
        "final_report": "",
    })

    return result["final_report"]


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else (
        "Compare LangChain, LlamaIndex, and Haystack for building RAG applications"
    )
    report = run(query)
    print(f"\n{'=' * 60}\n[Final Report]\n{'=' * 60}\n{report}")
