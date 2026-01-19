"""
Researcher Agent

Specialized agent for searching the web to gather relevant information
that can inform and improve task planning.

Supports both Tavily (if API key available) and DuckDuckGo as fallback.
"""

import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage

from agents.state import AgentState


RESEARCHER_PROMPT = """You are a Research specialist. Based on the search results provided, 
synthesize the key information that would be helpful for planning the task.

Focus on:
- Relevant best practices
- Common approaches or methodologies  
- Potential challenges to consider
- Useful resources or tools

Keep your summary concise and actionable.
"""


def get_search_tool():
    """
    Get the available search tool.
    
    Tries Tavily first (better results), falls back to DuckDuckGo.
    
    Returns:
        Search function or None if no search available
    """
    tavily_key = os.getenv("TAVILY_API_KEY", "")
    
    if tavily_key and tavily_key != "your_tavily_api_key_here":
        try:
            from langchain_community.tools.tavily_search import TavilySearchResults
            return TavilySearchResults(api_key=tavily_key, max_results=3)
        except ImportError:
            pass
    
    # Fallback to DuckDuckGo
    try:
        from langchain_community.tools import DuckDuckGoSearchRun
        return DuckDuckGoSearchRun()
    except ImportError:
        return None


def create_researcher(llm: ChatOpenAI):
    """
    Create the researcher agent function.
    
    The researcher searches the web for information relevant to
    the task and synthesizes findings.
    
    Args:
        llm: ChatOpenAI instance for synthesis
        
    Returns:
        Researcher function compatible with LangGraph
    """
    search_tool = get_search_tool()
    
    def researcher(state: AgentState) -> AgentState:
        """Search for relevant information and synthesize findings."""
        task_plan = state.get("task_plan", {})
        task = task_plan.get("task", "") if task_plan else ""
        
        # Get original query if no plan yet
        if not task:
            messages = state["messages"]
            for msg in messages:
                if hasattr(msg, 'type') and msg.type == 'human':
                    task = msg.content
                    break
        
        print(f"[Researcher] Investigating: {task[:50]}...")
        
        research_results = ""
        
        if search_tool:
            try:
                # Create search query
                search_query = f"how to {task} best practices tips"
                raw_results = search_tool.invoke(search_query)
                
                # Handle different result formats
                if isinstance(raw_results, list):
                    results_text = "\n".join([
                        f"- {r.get('content', r.get('snippet', str(r)))}" 
                        for r in raw_results[:3]
                    ])
                else:
                    results_text = str(raw_results)[:1500]
                
                # Synthesize results
                synthesis_messages = [
                    {"role": "system", "content": RESEARCHER_PROMPT},
                    {"role": "user", "content": f"Task: {task}\n\nSearch results:\n{results_text}\n\nProvide a helpful summary."}
                ]
                
                response = llm.invoke(synthesis_messages)
                research_results = response.content
                print("[Researcher] Research completed")
                
            except Exception as e:
                research_results = f"Research encountered an issue: {str(e)[:100]}"
                print(f"[Researcher] Search error: {e}")
        else:
            # No search tool available - provide general guidance
            general_messages = [
                {"role": "system", "content": "You are a helpful assistant. Provide general best practices and considerations for the given task."},
                {"role": "user", "content": f"What are some general best practices and considerations for: {task}"}
            ]
            response = llm.invoke(general_messages)
            research_results = response.content
            print("[Researcher] Using general knowledge (no search API configured)")
        
        return {
            "messages": [AIMessage(content=f"Research completed for: {task}", name="Researcher")],
            "next": "",
            "task_plan": state.get("task_plan"),
            "research_results": research_results,
            "critique": state.get("critique", ""),
            "iteration": state.get("iteration", 0)
        }
    
    return researcher
