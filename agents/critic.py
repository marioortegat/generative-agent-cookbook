"""
Critic Agent

Specialized agent that reviews plans and suggests improvements.
Uses chain-of-thought reasoning to provide constructive feedback.
"""

from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage

from agents.state import AgentState


CRITIC_PROMPT = """You are a Constructive Critic specialist. Your job is to review task plans and suggest improvements.

Analyze the plan considering:
1. **Completeness**: Are any important steps missing?
2. **Clarity**: Are subtasks specific and actionable?
3. **Order**: Is the sequence logical?
4. **Risks**: What could go wrong?
5. **Resources**: What resources or skills are needed?

Provide constructive feedback with specific suggestions for improvement.
Be helpful, not harsh. Focus on making the plan better.

Format your response as:
## Strengths
- What's good about this plan

## Suggestions
- Specific improvements

## Risks to Consider
- Potential challenges
"""


def create_critic(llm: ChatOpenAI):
    """
    Create the critic agent function.
    
    The critic reviews the current plan and research results,
    then provides constructive feedback for improvement.
    
    Args:
        llm: ChatOpenAI instance for analysis
        
    Returns:
        Critic function compatible with LangGraph
    """
    
    def critic(state: AgentState) -> AgentState:
        """Review the plan and provide constructive feedback."""
        task_plan = state.get("task_plan", {})
        research_results = state.get("research_results", "")
        
        if not task_plan:
            return {
                "messages": [AIMessage(content="No plan to critique yet.", name="Critic")],
                "next": "",
                "task_plan": None,
                "research_results": research_results,
                "critique": "No plan available for review.",
                "iteration": state.get("iteration", 0)
            }
        
        print(f"[Critic] Reviewing plan: {task_plan.get('task', 'Unknown')[:50]}...")
        
        # Build context for critique
        plan_summary = f"""
Task: {task_plan.get('task', 'N/A')}
Priority: {task_plan.get('priority', 'N/A')}
Estimated Time: {task_plan.get('estimated_time', 'N/A')}

Subtasks:
{chr(10).join(f"- {st}" for st in task_plan.get('subtasks', []))}
"""

        context = f"## Plan to Review\n{plan_summary}"
        
        if research_results:
            context += f"\n\n## Research Findings\n{research_results[:500]}"
        
        # Generate critique
        critique_messages = [
            {"role": "system", "content": CRITIC_PROMPT},
            {"role": "user", "content": context}
        ]
        
        response = llm.invoke(critique_messages)
        critique = response.content
        
        print("[Critic] Critique completed")
        
        return {
            "messages": [AIMessage(content="Plan review completed.", name="Critic")],
            "next": "",
            "task_plan": task_plan,
            "research_results": research_results,
            "critique": critique,
            "iteration": state.get("iteration", 0)
        }
    
    return critic
