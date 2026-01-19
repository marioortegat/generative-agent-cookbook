"""
Multi-Agent Workflow

Builds and compiles the LangGraph workflow that coordinates
all agents (Supervisor, Planner, Researcher, Critic).

This is the core of the multi-agent system, implementing the
Supervisor pattern where one agent orchestrates multiple workers.
"""

import os
from typing import Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, END

from agents.state import AgentState
from agents.supervisor import create_supervisor
from agents.planner import create_planner
from agents.researcher import create_researcher
from agents.critic import create_critic


# Load environment variables
load_dotenv()


def get_llm() -> ChatOpenAI:
    """Initialize the LLM with OpenAI."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your_openai_api_key_here":
        raise ValueError(
            "OPENAI_API_KEY not configured. "
            "Please copy .env.example to .env and add your key."
        )
    
    return ChatOpenAI(
        model="gpt-4o-mini",  # Cost-effective for demos
        api_key=api_key,
        temperature=0.7
    )


def create_final_synthesizer(llm: ChatOpenAI):
    """
    Create the final response synthesizer.
    
    Combines all agent outputs into a coherent final response.
    """
    
    def synthesize(state: AgentState) -> AgentState:
        """Synthesize all agent outputs into final response."""
        task_plan = state.get("task_plan", {})
        research = state.get("research_results", "")
        critique = state.get("critique", "")
        
        print("[Synthesis] Generating final response...")
        
        # Build comprehensive summary
        parts = []
        
        if task_plan:
            parts.append(f"""## Task Plan
**Goal**: {task_plan.get('task', 'N/A')}
**Priority**: {task_plan.get('priority', 'N/A')}
**Estimated Time**: {task_plan.get('estimated_time', 'N/A')}

### Subtasks
{chr(10).join(f"- [ ] {st}" for st in task_plan.get('subtasks', []))}
""")
        
        if research:
            parts.append(f"## Research Insights\n{research}")
        
        if critique:
            parts.append(f"## Review & Recommendations\n{critique}")
        
        if parts:
            final_content = "\n\n---\n\n".join(parts)
        else:
            # Fallback for simple queries
            messages = state["messages"]
            user_query = messages[0].content if messages else "Hello"
            
            response = llm.invoke([
                {"role": "system", "content": "You are a helpful AI assistant."},
                {"role": "user", "content": user_query}
            ])
            final_content = response.content
        
        print("[Synthesis] Response ready")
        
        return {
            "messages": [AIMessage(content=final_content)],
            "next": "END",
            "task_plan": task_plan,
            "research_results": research,
            "critique": critique,
            "iteration": state.get("iteration", 0)
        }
    
    return synthesize


def router(state: AgentState) -> Literal["Planner", "Researcher", "Critic", "synthesize"]:
    """Route to the next node based on supervisor decision."""
    next_node = state.get("next", "FINISH")
    
    if next_node == "FINISH" or next_node == "":
        return "synthesize"
    
    if next_node in ["Planner", "Researcher", "Critic"]:
        return next_node
    
    return "synthesize"


def build_workflow() -> StateGraph:
    """
    Build and compile the multi-agent workflow graph.
    
    Graph Structure:
        supervisor → (Planner | Researcher | Critic) → supervisor → ... → synthesize → END
    
    Returns:
        Compiled LangGraph workflow
    """
    llm = get_llm()
    
    # Create the graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("supervisor", create_supervisor(llm))
    workflow.add_node("Planner", create_planner(llm))
    workflow.add_node("Researcher", create_researcher(llm))
    workflow.add_node("Critic", create_critic(llm))
    workflow.add_node("synthesize", create_final_synthesizer(llm))
    
    # Set entry point - start with supervisor
    workflow.set_entry_point("supervisor")
    
    # Supervisor routes to workers or finish
    workflow.add_conditional_edges(
        "supervisor",
        router,
        {
            "Planner": "Planner",
            "Researcher": "Researcher",
            "Critic": "Critic",
            "synthesize": "synthesize"
        }
    )
    
    # Workers return to supervisor for next decision
    workflow.add_edge("Planner", "supervisor")
    workflow.add_edge("Researcher", "supervisor")
    workflow.add_edge("Critic", "supervisor")
    
    # Synthesize ends the graph
    workflow.add_edge("synthesize", END)
    
    return workflow.compile()


# Compiled workflow instance
_workflow = None


def get_workflow():
    """Get or create the compiled workflow (singleton pattern)."""
    global _workflow
    if _workflow is None:
        _workflow = build_workflow()
    return _workflow


async def run_task_planner(query: str) -> str:
    """
    Run the multi-agent task planner.
    
    Args:
        query: User's task or question
        
    Returns:
        Final synthesized response from all agents
    """
    workflow = get_workflow()
    
    initial_state: AgentState = {
        "messages": [HumanMessage(content=query)],
        "next": "",
        "task_plan": None,
        "research_results": "",
        "critique": "",
        "iteration": 0
    }
    
    # Run the workflow
    final_state = await workflow.ainvoke(initial_state)
    
    # Extract final response
    for msg in reversed(final_state["messages"]):
        if isinstance(msg, AIMessage):
            return msg.content
    
    return "Unable to generate a response. Please try again."
