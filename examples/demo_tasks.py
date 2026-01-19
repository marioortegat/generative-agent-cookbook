#!/usr/bin/env python3
"""
Demo Tasks - Example Usage

This file demonstrates various ways to use the AI Task Planner.
Run these examples to see the multi-agent system in action.

Usage:
    python examples/demo_tasks.py
"""

import asyncio
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()


# Example tasks to demonstrate the system
DEMO_TASKS = [
    "Plan a product launch for a new mobile fitness app",
    "Create a 30-day learning plan for Python programming",
    "Organize a virtual team building event for 15 remote employees",
]


async def run_demo():
    """Run a single demo task."""
    from agents.workflow import run_task_planner
    
    print("=" * 60)
    print("AI Task Planner - Demo")
    print("=" * 60)
    
    # Use the first demo task
    task = DEMO_TASKS[0]
    
    print(f"\n[Demo Task]: {task}\n")
    print("-" * 60)
    
    try:
        result = await run_task_planner(task)
        print("\n" + "-" * 60)
        print("\n[RESULT]:\n")
        print(result)
        
    except ValueError as e:
        print(f"\n[Error]: {e}")
        print("\nTip: Make sure to configure your .env file with OPENAI_API_KEY")
        return
    
    print("\n" + "=" * 60)
    print("More example tasks to try:")
    for i, t in enumerate(DEMO_TASKS[1:], 2):
        print(f"   {i}. {t}")
    print("\nRun: python main.py \"your task here\"")


if __name__ == "__main__":
    asyncio.run(run_demo())
