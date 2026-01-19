#!/usr/bin/env python3
"""
AI Task Planner - CLI Entry Point

A multi-agent system for intelligent task planning and decomposition.
Demonstrates LangGraph's Supervisor pattern with specialized worker agents.

Usage:
    python main.py "Your task description here"
    python main.py --interactive
    python main.py --help

Example:
    python main.py "Plan a mobile app launch strategy"
"""

import asyncio
import argparse
import sys

from dotenv import load_dotenv

# Load environment variables first
load_dotenv()


def print_banner():
    """Print the application banner."""
    banner = """
============================================================
                    AI Task Planner                         
          Multi-Agent System with LangGraph                 
============================================================
    """
    print(banner)


def print_help_examples():
    """Print usage examples."""
    examples = """
Example Tasks to Try:
  * "Plan a product launch for a new mobile app"
  * "Create a study plan for learning machine learning"
  * "Organize a team offsite event for 20 people"
  * "Design a marketing strategy for a SaaS startup"
  * "Plan a home renovation project"

Tips:
  * Be specific about your goals and constraints
  * Mention timeline if you have one
  * Include any relevant context
    """
    print(examples)


async def run_query(query: str):
    """Run a single query through the multi-agent system."""
    from agents.workflow import run_task_planner
    
    print(f"\n[Processing]: {query}\n")
    print("=" * 60)
    
    try:
        result = await run_task_planner(query)
        print("\n" + "=" * 60)
        print("\n[RESULT]:\n")
        print(result)
        
    except ValueError as e:
        print(f"\n[Error] Configuration Error: {e}")
        print("\nPlease ensure you have:")
        print("   1. Copied .env.example to .env")
        print("   2. Added your OPENAI_API_KEY")
        sys.exit(1)
        
    except Exception as e:
        print(f"\n[Error]: {e}")
        sys.exit(1)


async def interactive_mode():
    """Run in interactive mode."""
    from agents.workflow import run_task_planner
    
    print_banner()
    print_help_examples()
    print("\n[Interactive Mode] (type 'quit' or 'exit' to stop)\n")
    
    while True:
        try:
            query = input("\n> Enter your task: ").strip()
            
            if not query:
                continue
                
            if query.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            if query.lower() in ['help', '?']:
                print_help_examples()
                continue
            
            print("\n" + "=" * 60)
            
            result = await run_task_planner(query)
            
            print("\n" + "=" * 60)
            print("\n[RESULT]:\n")
            print(result)
            
        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!")
            break
            
        except ValueError as e:
            print(f"\n[Error] Configuration Error: {e}")
            break
            
        except Exception as e:
            print(f"\n[Error]: {e}")
            continue


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="AI Task Planner - Multi-Agent System for Task Planning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py "Plan a startup launch"
  python main.py --interactive
  python main.py -i
        """
    )
    
    parser.add_argument(
        "query",
        nargs="?",
        help="Task to plan (or use --interactive for chat mode)"
    )
    
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="Run in interactive mode"
    )
    
    parser.add_argument(
        "--examples",
        action="store_true",
        help="Show example tasks"
    )
    
    args = parser.parse_args()
    
    if args.examples:
        print_help_examples()
        return
    
    if args.interactive:
        asyncio.run(interactive_mode())
        
    elif args.query:
        print_banner()
        asyncio.run(run_query(args.query))
        
    else:
        print_banner()
        parser.print_help()
        print_help_examples()


if __name__ == "__main__":
    main()
