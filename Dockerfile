FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY . .

# Default: run the ReAct agent with a sample query
# Override at runtime: docker run langgraph-agents python agents/02_supervisor/agent.py "your task"
CMD ["python", "agents/01_react_agent/agent.py", "What is the square root of 17161?"]
