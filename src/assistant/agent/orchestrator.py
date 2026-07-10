"""
Agent Orchestrator — the central coordinator between the API layer, prompt
templates, and the Gemini ReAct loop.

Responsibilities:
  1. Accept a raw student query from the API route handler.
  2. Wrap it with the build_user_prompt() template (adds intent-decomposition
     instructions so Gemini reasons step-by-step before calling tools).
  3. Delegate the full conversation loop to GeminiClient.run_agentic_loop().
  4. Return the final response text and a list of tool names that were called.

Design notes:
  - Each call to process_query() is FULLY STATELESS. No data is shared between
    requests. This means the same AgentOrchestrator instance can safely handle
    concurrent requests (FastAPI is async / multi-worker compatible).
  - The GeminiClient owns the Gemini Content history for a single request.
    The orchestrator does NOT maintain any conversation memory.
  - If you want to add multi-turn conversation memory in the future, this is
    the class to extend — inject a conversation store and pass history into
    build_user_prompt() or directly into run_agentic_loop().
"""
from __future__ import annotations

import time
from typing import Any

from assistant.agent.llm_client import GeminiClient
from assistant.agent.prompts import SYSTEM_PROMPT, build_user_prompt
from assistant.config import settings
from assistant.logging_config import get_logger
from assistant.tools.registry import ToolRegistry

# Module-level structured logger
log = get_logger(__name__)


class AgentOrchestrator:
    """
    Coordinates the LLM client, prompt templates, and tool registry.

    Instantiated once at application startup and shared across all requests
    via FastAPI's app.state (see main.py). Each call to process_query() is
    stateless — no cross-request memory.

    Args:
        llm_client:    Initialised GeminiClient instance.
        tool_registry: ToolRegistry wired to the DataStore and HybridRetriever.
    """

    def __init__(self, llm_client: GeminiClient, tool_registry: ToolRegistry) -> None:
        self._llm = llm_client         # handles Gemini API calls and the ReAct loop
        self._registry = tool_registry # provides tool declarations + execution

    async def process_query(
        self,
        student_id: str,
        query: str,
        conversation_history: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        """
        Process a student query end-to-end and return the agent's response.

        Flow:
          1. Format the user message using build_user_prompt() — this adds
             step-by-step reasoning instructions so Gemini decomposes the
             query before calling tools.
          2. Pass the formatted message + SYSTEM_PROMPT + tool declarations
             + conversation history to GeminiClient.run_agentic_loop().
          3. The loop runs the ReAct cycle (call tools → observe results →
             repeat) until Gemini produces a final text answer or max_rounds
             is reached.
          4. Return the final text and the list of tools that were called.

        Args:
            student_id: The student's unique identifier (e.g. 'S123').
            query:      Raw natural language query from the student.
            conversation_history: Optional list of (user_query, assistant_response)
                        tuples from prior conversation turns. Enables multi-turn
                        follow-ups like "tell me more" or "what about Science?".

        Returns:
            dict with:
              - "response"     : str — the agent's full formatted answer
              - "tools_called" : list[str] — names of tools called (deduped)
        """
        t0 = time.perf_counter()  # used to log total request time
        log.info(
            "agent.process_query.start",
            student_id=student_id,
            query=query[:80],
            has_history=bool(conversation_history),
            history_turns=len(conversation_history) if conversation_history else 0,
        )

        # Format the user message — build_user_prompt() wraps the raw query
        # with structured instructions that guide Gemini to:
        #   1. Identify the query intent
        #   2. Decide which tools to call
        #   3. Use all 4 response sections (Situation / Recommendation / Resources / Timeline)
        user_message = build_user_prompt(query=query, student_id=student_id)

        # Run the full agentic loop — this is a synchronous call that blocks
        # until the LLM produces its final answer (or max_rounds is exceeded).
        # conversation_history (if provided) is prepended so Gemini can
        # reference prior messages for context-aware follow-up responses.
        final_text, tools_called = self._llm.run_agentic_loop(
            user_query=user_message,
            system_prompt=SYSTEM_PROMPT,
            tool_declarations=self._registry.get_tool_declarations(),
            tool_executor=self._registry.execute,
            max_rounds=settings.agent_max_tool_rounds,
            conversation_history=conversation_history,
        )

        elapsed = time.perf_counter() - t0
        log.info(
            "agent.process_query.done",
            student_id=student_id,
            tools_called=tools_called,
            elapsed_s=round(elapsed, 2),
        )

        # Return a plain dict — the API route handler will convert this to
        # a ChatResponse Pydantic model before sending it to the client.
        return {"response": final_text, "tools_called": tools_called}
