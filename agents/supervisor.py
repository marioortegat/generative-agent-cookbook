"""
Supervisor Agent

The orchestrator that analyzes user requests and routes them to the
appropriate worker agent (Planner, Researcher, or Critic).

This implements the Supervisor pattern from LangGraph where one agent
coordinates multiple specialized workers.
"""

from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage

from agents.state import AgentState


# Available workers for the supervisor to route to
WORKERS = ["Planner", "Researcher", "Critic"]

SUPERVISOR_PROMPT = """You are a Supervisor agent coordinating a team of AI specialists to help plan tasks.

Your team consists of:
- **Planner**: Breaks down complex tasks into actionable subtasks with priorities
- **Researcher**: Searches the web for relevant information to inform the plan  
- **Critic**: Reviews plans and suggests improvements

Given the user's request and current state, decide which specialist should act next.

**Routing Rules:**
1. For a NEW task request → Start with "Planner" to create initial breakdown
2. If plan exists but needs research → Route to "Researcher"
3. If plan exists and ready for review → Route to "Critic"
4. If the task is complete or simple greeting → Respond with "FINISH"

Current iteration: {iteration}/3 (max loops to prevent infinite cycles)

If iteration is 3 or higher, respond with "FINISH" to synthesize the final response.

Respond with ONLY one of: {options}
"""


def create_supervisor(llm: ChatOpenAI):
    """
    Create the supervisor agent function.
    
    The supervisor examines the current state and decides which
    worker should handle the next step of the task.
    
    Args:
        llm: ChatOpenAI instance for decision making
        
    Returns:
        Supervisor function compatible with LangGraph
    """
    options = WORKERS + ["FINISH"]
    
    def supervisor(state: AgentState) -> AgentState:
        """Route the request to appropriate worker or finish."""
        messages = state["messages"]
        iteration = state.get("iteration", 0)
        task_plan = state.get("task_plan")
        
        # Get user's original query
        user_query = ""
        for msg in messages:
            if hasattr(msg, 'type') and msg.type == 'human':
                user_query = msg.content
                break
        
        if not user_query and messages:
            user_query = messages[-1].content
        
        # Build context for decision
        context_parts = [f"User request: {user_query}"]
        
        if task_plan:
            context_parts.append(f"Current plan exists: {task_plan.get('task', 'N/A')}")
        
        if state.get("research_results"):
            context_parts.append("Research has been completed.")
            
        if state.get("critique"):
            context_parts.append("Critique has been provided.")
        
        context = "\n".join(context_parts)
        
        # Create decision prompt
        prompt = SUPERVISOR_PROMPT.format(
            iteration=iteration,
            options=", ".join(options)
        )
        
        decision_messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"{context}\n\nWho should act next?"}
        ]
        
        response = llm.invoke(decision_messages)
        next_worker = response.content.strip().upper()
        
        # Normalize response
        next_worker_map = {w.upper(): w for w in WORKERS}
        if next_worker in next_worker_map:
            next_worker = next_worker_map[next_worker]
        elif "FINISH" in next_worker:
            next_worker = "FINISH"
        else:
            # Default to FINISH if response is unclear
            next_worker = "FINISH"
        
        print(f"[Supervisor] -> {next_worker}")
        
        return {
            "messages": [],
            "next": next_worker,
            "task_plan": state.get("task_plan"),
            "research_results": state.get("research_results", ""),
            "critique": state.get("critique", ""),
            "iteration": iteration + 1
        }
    
    return supervisor
