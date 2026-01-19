"""
Planner Agent

Specialized agent for breaking down complex tasks into structured,
actionable subtasks with priorities and time estimates.

Uses structured output to ensure consistent planning format.
"""

import json
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage

from agents.state import AgentState, TaskPlan


PLANNER_PROMPT = """You are a Task Planning specialist. Your job is to break down complex tasks into clear, actionable subtasks.

For any task, provide a structured breakdown with:
1. Main task summary (1 sentence)
2. 3-7 specific subtasks
3. Priority level (high/medium/low)
4. Rough time estimate

Respond in this exact JSON format:
{
    "task": "Brief summary of the main task",
    "subtasks": [
        "First subtask - specific and actionable",
        "Second subtask - specific and actionable",
        "..."
    ],
    "priority": "high|medium|low",
    "estimated_time": "X hours/days/weeks"
}

Be specific and actionable. Each subtask should be something someone can actually do.
"""


def create_planner(llm: ChatOpenAI):
    """
    Create the planner agent function.
    
    The planner takes a user's task and creates a structured
    breakdown with subtasks and priorities.
    
    Args:
        llm: ChatOpenAI instance for planning
        
    Returns:
        Planner function compatible with LangGraph
    """
    
    def planner(state: AgentState) -> AgentState:
        """Break down the task into structured subtasks."""
        messages = state["messages"]
        
        # Get user's original query
        user_query = ""
        for msg in messages:
            if hasattr(msg, 'type') and msg.type == 'human':
                user_query = msg.content
                break
        
        if not user_query and messages:
            user_query = messages[-1].content
        
        print(f"[Planner] Analyzing: {user_query[:50]}...")
        
        # Generate plan
        planning_messages = [
            {"role": "system", "content": PLANNER_PROMPT},
            {"role": "user", "content": f"Create a plan for: {user_query}"}
        ]
        
        response = llm.invoke(planning_messages)
        
        # Parse JSON response
        try:
            # Extract JSON from response (handle markdown code blocks)
            content = response.content
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            task_plan: TaskPlan = json.loads(content.strip())
            print(f"[Planner] Plan created: {task_plan['task']}")
            
        except (json.JSONDecodeError, KeyError, IndexError):
            # Fallback if JSON parsing fails
            task_plan: TaskPlan = {
                "task": user_query,
                "subtasks": ["Analyze requirements", "Research solutions", "Implement plan"],
                "priority": "medium",
                "estimated_time": "TBD"
            }
            print("[Planner] Using fallback plan structure")
        
        return {
            "messages": [AIMessage(content=f"Plan created: {task_plan['task']}", name="Planner")],
            "next": "",
            "task_plan": task_plan,
            "research_results": state.get("research_results", ""),
            "critique": state.get("critique", ""),
            "iteration": state.get("iteration", 0)
        }
    
    return planner
