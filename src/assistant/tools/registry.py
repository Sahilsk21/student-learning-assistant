"""
Tool Registry — wires Python tool functions to Gemini function-calling schemas.

The registry has two responsibilities:

  1. TOOL DECLARATIONS (TOOL_DECLARATIONS list)
     ------------------------------------
     Each entry is a JSON object following the OpenAPI / Gemini FunctionDeclaration
     schema. These are passed to `GenerateContentConfig(tools=[...])` so Gemini
     knows which tools exist, what arguments they accept, and when to call them.
     Clear, specific descriptions are critical — the LLM reads them to decide
     which tool to call and with which arguments.

  2. TOOL EXECUTOR (ToolRegistry.execute)
     ---------------------------------------
     When Gemini returns a function_call part, the agent calls
     `registry.execute(tool_name, args)` to actually run the Python function
     and get back a JSON string result. That result is then injected into the
     conversation as a function_response Part.

Usage example:
    registry = ToolRegistry(data_store, retriever)
    schemas  = registry.get_tool_declarations()   # → pass to Gemini API config
    result   = registry.execute("get_weak_topics", {"student_id": "S123"})
    # result is a JSON string: '{"status": "success", "weak_topics": [...], ...}'
"""
from __future__ import annotations

import json
from typing import Any

from assistant.data.loader import DataStore
from assistant.logging_config import get_logger
from assistant.retrieval.hybrid import HybridRetriever
from assistant.tools.study_material import recommend_study_material
from assistant.tools.study_plan import get_study_plan
from assistant.tools.upcoming_tests import get_upcoming_tests
from assistant.tools.weak_topics import get_weak_topics

# Module-level structured logger
log = get_logger(__name__)

# ── Gemini function-calling tool declarations ─────────────────────────────────
# These dicts define the PUBLIC INTERFACE of each tool from Gemini's perspective.
# The `description` field is the most important — it controls when Gemini
# chooses to call this tool. Be specific and include example use cases.
# The `parameters` follow JSON Schema format (type, properties, required).
TOOL_DECLARATIONS: list[dict] = [
    {
        "name": "get_weak_topics",
        "description": (
            "Retrieve the student's weak topics along with their priority order "
            "for studying, subject performance scores, and daily available study time. "
            "Always call this first when the student asks about weaknesses or what to study."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {
                    "type": "string",
                    "description": "The student's unique ID (e.g. 'S123').",
                }
            },
            # student_id is always required — it identifies which student's data to fetch
            "required": ["student_id"],
        },
    },
    {
        "name": "get_upcoming_tests",
        "description": (
            "Retrieve the student's upcoming tests sorted by date, including "
            "days until each test, urgency flag, and which test topics overlap "
            "with the student's weak areas. Call this when the student mentions "
            "tests, exams, or asks about this week's preparation."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {
                    "type": "string",
                    "description": "The student's unique ID.",
                }
            },
            "required": ["student_id"],
        },
    },
    {
        "name": "recommend_study_material",
        "description": (
            "Recommend the most relevant study materials for a student using "
            "semantic search and structured filtering. Provide `topic` for "
            "exact-topic recommendations, `query` for free-form semantic search, "
            "or neither to get materials for all weak topics. Always call this "
            "before giving specific material recommendations."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {
                    "type": "string",
                    "description": "The student's unique ID.",
                },
                "topic": {
                    "type": "string",
                    "description": (
                        "Optional. Specific topic to filter by (e.g. 'Algebra', "
                        "'Quadratic Equations', 'Light - Reflection and Refraction'). "
                        "Use when the student mentions a specific topic."
                    ),
                },
                "query": {
                    "type": "string",
                    "description": (
                        "Optional. Free-form search query for semantic search "
                        "(e.g. 'video on solving quadratic equations step by step')."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "description": "Max number of recommendations to return (default 5).",
                },
            },
            # Only student_id is required; topic, query, and limit are all optional
            "required": ["student_id"],
        },
    },
    {
        "name": "get_study_plan",
        "description": (
            "Generate a personalised day-by-day study plan for the next N days. "
            "The plan prioritises topics with upcoming tests, allocates weak topics "
            "across the days, and includes specific study materials for each day. "
            "Call this when the student asks 'what should I study this week' or "
            "requests a structured schedule."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {
                    "type": "string",
                    "description": "The student's unique ID.",
                },
                "days": {
                    "type": "integer",
                    "description": "Number of days to plan ahead (default 7).",
                },
            },
            "required": ["student_id"],
        },
    },
]


class ToolRegistry:
    """
    Binds Gemini tool schemas to their Python implementations.

    Acts as the bridge between the LLM (which produces function_call parts)
    and the actual Python functions that query student data. The registry:

      - Stores references to the data_store and retriever so tool functions
        don't need to manage dependencies themselves.
      - Catches all exceptions from tool execution and returns a structured
        error dict — this prevents a single failing tool from crashing the
        entire agent loop.
      - Returns JSON strings (not dicts) because Gemini's function_response
        Part expects a serialised result.
    """

    def __init__(self, data_store: DataStore, retriever: HybridRetriever) -> None:
        # Store shared dependencies — all tool functions receive these as args
        self._data_store = data_store
        self._retriever = retriever

    def get_tool_declarations(self) -> list[dict]:
        """
        Return the list of Gemini-compatible function declarations.

        These are passed directly to GenerateContentConfig(tools=[...]).
        Each declaration tells Gemini: tool name, what it does, and what
        arguments it accepts — Gemini uses this to decide when/how to call tools.
        """
        return TOOL_DECLARATIONS

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """
        Execute a named tool with the provided arguments.

        This method is passed as a callback to GeminiClient.run_agentic_loop().
        Each time Gemini returns a function_call part, the loop calls this method
        and injects the returned JSON string back into the conversation history
        as a function_response Part.

        Args:
            tool_name:  Name of the tool to execute (must match a TOOL_DECLARATIONS entry).
            arguments:  Dict of arguments extracted from Gemini's function_call part.

        Returns:
            JSON string of the tool result.
            Always returns a valid JSON string — errors are caught and wrapped
            in a structured {"status": "error", ...} dict so the LLM can handle
            them gracefully without the agent loop crashing.
        """
        log.info("tool_registry.execute", tool=tool_name, args=list(arguments.keys()))

        try:
            result = self._dispatch(tool_name, arguments)
        except Exception as exc:
            # Catch any unexpected exception from the tool function.
            # We return an error dict rather than re-raising so the agent loop
            # can continue and let Gemini decide how to respond to the failure.
            log.exception("tool_registry.execute_error", tool=tool_name)
            result = {
                "status": "error",
                "tool": tool_name,
                "message": f"Tool execution failed: {exc}",
            }

        # Serialise to JSON string.
        # `default=str` handles date objects (from test dates) and other
        # non-JSON-serialisable types by converting them to strings.
        # `ensure_ascii=False` preserves Unicode characters in names/titles.
        return json.dumps(result, default=str, ensure_ascii=False)

    def _dispatch(self, tool_name: str, args: dict[str, Any]) -> dict:
        """
        Route a tool call to the correct Python function.

        Each branch extracts the relevant arguments from `args` (which comes
        directly from Gemini's function_call.args field) and calls the
        appropriate tool function with the shared data_store / retriever.

        Returns:
            A plain Python dict (not yet JSON-serialised at this point).
        """
        # student_id is present in every tool call — extract it once
        sid = args.get("student_id", "")

        if tool_name == "get_weak_topics":
            # Returns weak topics ranked by urgency score
            return get_weak_topics(student_id=sid, data_store=self._data_store)

        if tool_name == "get_upcoming_tests":
            # Returns upcoming tests enriched with days_until and overlap_with_weak
            return get_upcoming_tests(student_id=sid, data_store=self._data_store)

        if tool_name == "recommend_study_material":
            # topic and query are both optional — the tool handles all three modes
            return recommend_study_material(
                student_id=sid,
                data_store=self._data_store,
                retriever=self._retriever,
                topic=args.get("topic"),    # None if Gemini did not provide it
                query=args.get("query"),    # None if Gemini did not provide it
                limit=int(args.get("limit", 5)),
            )

        if tool_name == "get_study_plan":
            # days defaults to 7 if Gemini did not specify
            return get_study_plan(
                student_id=sid,
                data_store=self._data_store,
                retriever=self._retriever,
                days=int(args.get("days", 7)),
            )

        # Unknown tool name — this should never happen if TOOL_DECLARATIONS is
        # in sync with the dispatch table above. Return an error the LLM can read.
        return {
            "status": "error",
            "message": f"Unknown tool: '{tool_name}'. Available: {[t['name'] for t in TOOL_DECLARATIONS]}",
        }
