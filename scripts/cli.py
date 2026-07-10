"""
Interactive CLI for the Student Learning Assistant.

Usage:
    .venv/bin/python scripts/cli.py
    .venv/bin/python scripts/cli.py --student S123
    .venv/bin/python scripts/cli.py --query "I am weak in Algebra. What should I do next?"
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Ensure src/ is on the path when running directly
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from assistant.agent.llm_client import GeminiClient
from assistant.agent.orchestrator import AgentOrchestrator
from assistant.data.loader import data_store
from assistant.logging_config import configure_logging
from assistant.retrieval.hybrid import HybridRetriever
from assistant.retrieval.semantic import SemanticIndex
from assistant.tools.registry import ToolRegistry

BANNER = """\
╔══════════════════════════════════════════════════════╗
║       📚  Student Learning Assistant  📚             ║
║   Powered by Google Gemini + FAISS Semantic Search  ║
╚══════════════════════════════════════════════════════╝
Type your question and press Enter. Type 'quit' to exit.
"""

SUGGESTED_QUERIES = [
    "I am weak in Algebra. What should I do next?",
    "What should I study this week?",
    "Which topic should I prioritise first?",
    "I have a Maths test coming up. Help me prepare.",
]


async def run_cli(student_id: str, single_query: str | None = None) -> None:
    """Initialise the assistant and run the interactive loop."""
    print("\n🚀 Initialising assistant (building FAISS index via Gemini)...")

    data_store.load()
    index = SemanticIndex()
    retriever = HybridRetriever(data_store, index)
    retriever.build_index()
    tool_registry = ToolRegistry(data_store, retriever)
    llm_client = GeminiClient()
    orchestrator = AgentOrchestrator(llm_client, tool_registry)

    profile = data_store.get_profile(student_id)
    print(f"✅ Ready! Loaded data for: {profile.name} (Grade {profile.grade}, {profile.board})\n")

    if single_query:
        await _ask(orchestrator, student_id, single_query)
        return

    print(BANNER)
    print("📝 Suggested queries:")
    for i, q in enumerate(SUGGESTED_QUERIES, 1):
        print(f"  {i}. {q}")
    print()

    while True:
        try:
            query = input(f"[{student_id}] You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            break

        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            print("👋 Goodbye!")
            break
        # Allow selecting a suggested query by number
        if query.isdigit() and 1 <= int(query) <= len(SUGGESTED_QUERIES):
            query = SUGGESTED_QUERIES[int(query) - 1]
            print(f"  → {query}")

        await _ask(orchestrator, student_id, query)


async def _ask(orchestrator: AgentOrchestrator, student_id: str, query: str) -> None:
    print("\n🤔 Thinking...\n")
    result = await orchestrator.process_query(student_id=student_id, query=query)
    print("─" * 60)
    print(result["response"])
    print("─" * 60)
    if result["tools_called"]:
        print(f"🔧 Tools used: {', '.join(result['tools_called'])}\n")


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Student Learning Assistant CLI")
    parser.add_argument("--student", default="S123", help="Student ID (default: S123)")
    parser.add_argument("--query", help="Single query (non-interactive mode)")
    args = parser.parse_args()
    asyncio.run(run_cli(student_id=args.student, single_query=args.query))


if __name__ == "__main__":
    main()
