"""
Agent State Definition

Defines the shared state structure passed between all agents in the graph.
Uses TypedDict with Annotated types for LangGraph compatibility.
"""

import operator
from typing import Annotated, TypedDict, Sequence, List
from langchain_core.messages import BaseMessage


class TaskPlan(TypedDict):
    """Structure for a planned task."""
    task: str
    subtasks: List[str]
    priority: str
    estimated_time: str


class AgentState(TypedDict):
    """
    Shared state passed between nodes in the LangGraph workflow.
    
    Attributes:
        messages: Accumulated conversation messages
        next: Next agent to route to (set by supervisor)
        task_plan: Structured task breakdown from planner
        research_results: Findings from researcher agent
        critique: Improvements suggested by critic agent
        iteration: Current iteration count (max 3 loops)
    """
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next: str
    task_plan: TaskPlan | None
    research_results: str
    critique: str
    iteration: int
