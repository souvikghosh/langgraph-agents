# LangGraph Agents

A progressive collection of AI agents built with [LangGraph](https://github.com/langchain-ai/langgraph), covering core agentic patterns from simple ReAct loops to parallel multi-agent systems.

Built alongside the O'Reilly course **"Building AI Agents"** using Anthropic Claude and OpenAI GPT-4o.

---

## Agents

| # | Agent | Pattern | Key Concept |
|---|-------|---------|-------------|
| 01 | [ReAct Agent](agents/01_react_agent/) | Reason + Act loop | Tool use, memory, streaming |
| 02 | [Multi-Agent Supervisor](agents/02_supervisor/) | Supervisor + specialists | Agent delegation, routing |
| 03 | [Human-in-the-Loop](agents/03_human_in_loop/) | Interrupt + resume | Approval flows, checkpointing |
| 04 | [Parallel Research](agents/04_parallel_research/) | Fan-out / fan-in | Concurrent agents, `Send` API |

---

## Setup

```bash
git clone https://github.com/souvikghosh/langgraph-agents
cd langgraph-agents
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env — add your ANTHROPIC_API_KEY or OPENAI_API_KEY
```

Set `MODEL_PROVIDER=anthropic` (default) or `MODEL_PROVIDER=openai` in `.env`.

---

## Agent 01 — ReAct Agent

The foundational agentic pattern: the LLM reasons about what to do, acts using a tool, observes the result, then reasons again.

```bash
python agents/01_react_agent/agent.py "What is the square root of 17161?"
python agents/01_react_agent/agent.py "What is today's date?"
```

**Tools available:** calculator, datetime, web search (Tavily, optional)

**Concepts:** `create_react_agent`, `MemorySaver`, streaming with `stream_mode="values"`

---

## Agent 02 — Multi-Agent Supervisor

A supervisor LLM coordinates three specialists: **researcher**, **analyst**, and **writer**. The supervisor decides who acts next based on the current state of the conversation.

```bash
python agents/02_supervisor/agent.py "Research transformer attention mechanisms and write a 3-bullet summary"
```

**Concepts:** `StateGraph`, `MessagesState`, conditional routing, sub-agent wrapping

---

## Agent 03 — Human-in-the-Loop

Agents that can take irreversible actions (send emails, delete files) need human approval. This agent pauses mid-execution using LangGraph's `interrupt()`, waits for your input, then resumes.

```bash
# Interactive approval prompts
python agents/03_human_in_loop/agent.py "Calculate 99*99 then send the result to cfo@company.com"

# Auto-approve mode (for testing)
python agents/03_human_in_loop/agent.py --auto-approve "Delete the file report.csv"
```

**Concepts:** `interrupt()`, `Command(resume=...)`, `interrupt_before`, selective tool gating

---

## Agent 04 — Parallel Research

Decomposes a query into 3 independent topics, researches them concurrently using LangGraph's `Send` API, then synthesizes the results into a unified report.

```bash
python agents/04_parallel_research/agent.py "Compare Python, Go, and Rust for backend APIs"
python agents/04_parallel_research/agent.py "Pros and cons of solar, wind, and nuclear energy"
```

**Concepts:** `Send`, fan-out/fan-in, `operator.add` state reducer, parallel subgraphs

---

## Tech Stack

- **LangGraph** — agent orchestration and graph execution
- **LangChain** — LLM abstractions, tool definitions, prompts
- **Anthropic Claude** / **OpenAI GPT-4o** — underlying LLMs (switchable)
- **Tavily** — web search tool (optional)

---

## Learning Path

This repo maps to core agentic AI concepts:

```
Tool Use → Memory → Multi-Agent → Human Oversight → Parallelism
   01         01         02              03               04
```

Each agent builds on the previous. Start with `01_react_agent` if you're new to LangGraph.
