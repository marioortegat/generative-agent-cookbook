# AI Task Planner

> **A Multi-Agent System for Intelligent Task Planning**  
> Built with LangGraph and the Supervisor Pattern

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-green.svg)](https://github.com/langchain-ai/langgraph)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

AI Task Planner demonstrates how to build a **multi-agent AI system** using LangGraph's Supervisor pattern. The system coordinates specialized agents to break down complex tasks into actionable plans.

```
+-------------------------------------------------------------+
|                          USER                               |
|                           |                                 |
|                           v                                 |
|                    +-----------+                            |
|                    | SUPERVISOR|<-----------+               |
|                    |   Agent   |            |               |
|                    +-----+-----+            |               |
|                          |                  |               |
|             +------------+------------+     |               |
|             v            v            v     |               |
|      +----------+  +-----------+  +------+  |               |
|      | PLANNER  |  | RESEARCHER|  | CRITIC| |               |
|      |  Agent   |  |   Agent   |  | Agent | |               |
|      +----+-----+  +-----+-----+  +---+---+ |               |
|           |              |            |     |               |
|           +--------------+------------+-----+               |
|                                                             |
|                           |                                 |
|                           v                                 |
|                    +-----------+                            |
|                    |   FINAL   |                            |
|                    |  RESPONSE |                            |
|                    +-----------+                            |
+-------------------------------------------------------------+
```

## Features

- **Supervisor Pattern**: Intelligent routing between specialized agents
- **Task Decomposition**: Breaks complex tasks into actionable subtasks
- **Web Research**: Optional integration with Tavily or DuckDuckGo
- **Constructive Critique**: AI-powered plan review and improvement
- **Interactive CLI**: Easy-to-use command-line interface

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/marioortegat/generative-agent-cookbook.git
cd generative-agent-cookbook

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and add your OpenAI API key
OPENAI_API_KEY=sk-your-key-here
```

### 3. Run

```bash
# Single query
python main.py "Plan a product launch for a mobile app"

# Interactive mode
python main.py --interactive
```

## Project Structure

```
generative-agent-cookbook/
├── main.py                 # CLI entry point
├── requirements.txt        # Dependencies
├── .env.example           # Environment template
├── agents/
│   ├── __init__.py
│   ├── state.py           # Shared state definition
│   ├── supervisor.py      # Orchestrator agent
│   ├── planner.py         # Task decomposition
│   ├── researcher.py      # Web search agent
│   ├── critic.py          # Plan review agent
│   └── workflow.py        # LangGraph graph builder
└── examples/
    └── demo_tasks.py      # Example usage
```

## How It Works

### Agent Roles

| Agent | Responsibility |
|-------|----------------|
| **Supervisor** | Analyzes requests and routes to appropriate worker |
| **Planner** | Breaks tasks into structured subtasks with priorities |
| **Researcher** | Searches the web for relevant information |
| **Critic** | Reviews plans and suggests improvements |

### Workflow

1. **User Input** - Supervisor receives the task
2. **Routing** - Supervisor decides which agent handles it
3. **Execution** - Worker agent processes and returns to Supervisor
4. **Iteration** - Supervisor routes to next agent or finishes
5. **Synthesis** - Final response combines all agent outputs

## Configuration

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENAI_API_KEY` | Yes | Your OpenAI API key |
| `TAVILY_API_KEY` | No | For better web search (falls back to DuckDuckGo) |

### Customization

- **Change LLM Model**: Edit `workflow.py` - `get_llm()` function
- **Modify Agent Prompts**: Each agent file contains its prompt at the top
- **Add New Agents**: Create a new file in `agents/` and add to `workflow.py`

## Example Output

```
> Enter your task: Plan a startup launch for an AI SaaS product

[Supervisor] -> Planner
[Planner] Analyzing: Plan a startup launch for an AI SaaS...
[Planner] Plan created: Launch an AI SaaS startup

[Supervisor] -> Researcher
[Researcher] Investigating: Launch an AI SaaS startup...
[Researcher] Research completed

[Supervisor] -> Critic  
[Critic] Reviewing plan: Launch an AI SaaS startup...
[Critic] Critique completed

[Synthesis] Generating final response...
[Synthesis] Response ready

============================================================

[RESULT]:

## Task Plan
**Goal**: Launch an AI SaaS startup successfully
**Priority**: high
**Estimated Time**: 3-6 months

### Subtasks
- [ ] Validate product-market fit with 10+ customer interviews
- [ ] Build MVP with core AI features
- [ ] Set up pricing and billing infrastructure
- [ ] Create landing page and marketing materials
- [ ] Launch beta program with early adopters
- [ ] Iterate based on user feedback

---

## Research Insights
Based on current SaaS launch best practices...

---

## Review & Recommendations
### Strengths
- Clear phased approach
- Focus on validation before building

### Suggestions
- Add metrics for each phase
- Consider hiring timeline
```

## Learning Resources

This project demonstrates key LangGraph concepts:

- **StateGraph**: Managing shared state across agents
- **Conditional Edges**: Routing based on agent decisions
- **Tool Integration**: Connecting agents to external APIs
- **Async Execution**: Running agents asynchronously

For more on LangGraph: [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)

## License

MIT License - feel free to use this for learning and building!

---

Built with [LangChain](https://langchain.com) and [LangGraph](https://github.com/langchain-ai/langgraph)
