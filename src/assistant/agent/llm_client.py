"""
Gemini LLM client with correct multi-turn function-calling (ReAct loop).

KEY DESIGN DECISIONS
====================

1. Native Gemini Content/Part objects throughout
   -----------------------------------------------
   We use genai_types.Content and genai_types.Part (not plain dicts or
   OpenAI-style message objects). This is required because Gemini's
   function_call → function_response history MUST be in native format.
   Using dicts instead would cause the API to reject the conversation history.

2. Filtering "thought" parts from gemini-2.5-flash
   --------------------------------------------------
   gemini-2.5-flash has a built-in thinking mechanism. Before the model
   produces its actual output, it generates internal "thought" parts with
   part.thought == True. These MUST be filtered out before checking for
   text or function_call parts — otherwise the agent loop would incorrectly
   detect an empty response.
   We also set ThinkingConfig(thinking_budget=0) to minimize (but not
   completely eliminate) these thought parts.

3. Retry logic for empty-output errors
   -------------------------------------
   Occasionally the Gemini API returns an error: "model output must contain
   either output text or tool calls". This is a transient server-side issue.
   We retry up to 3 times with exponential backoff (1s, 1.5s) before failing.

4. The loop owns the full Gemini conversation history
   ----------------------------------------------------
   The `contents` list grows with each round:
     Round 1: [user_message]
     After tool calls: [user_message, model_turn (function_calls), user_turn (function_responses)]
     Round 2: Gemini sees the full history → decides whether to call more tools or answer
   This is the correct ReAct (Reason → Act → Observe) pattern for Gemini.
"""
from __future__ import annotations

import json
import time
from typing import Any, Callable

from google import genai
from google.genai import types as genai_types

from assistant.config import settings
from assistant.logging_config import get_logger

# Module-level structured logger
log = get_logger(__name__)

# ── Gemini thinking config ────────────────────────────────────────────────────
# gemini-2.5-flash supports "thinking" — internal reasoning before responding.
# Setting thinking_budget=0 reduces (but does not fully prevent) thought parts.
# We always filter thought parts from the response regardless of this setting.
_THINKING_CONFIG = genai_types.ThinkingConfig(thinking_budget=0)


class GeminiClient:
    """
    Wraps the google-genai SDK and manages a full agentic (ReAct) loop.

    The client owns the Gemini Content history so that function_call /
    function_response parts are kept in their native format — this is required
    for Gemini's function-calling API to work correctly across multiple turns.

    Public interface:
        run_agentic_loop(user_query, system_prompt, tool_declarations,
                         tool_executor, max_rounds) → (response_text, tools_called)
    """

    def __init__(self) -> None:
        # Validate API key early — fail fast with a helpful error message
        if not settings.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. "
                "Add it to your .env file. "
                "Get a free key at https://aistudio.google.com/app/apikey"
            )
        # The google-genai SDK client — used for both chat and embeddings
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._model = settings.gemini_chat_model   # e.g. "gemini-2.5-flash"
        log.info("gemini_client.initialized", model=self._model)

    # ── Public API ─────────────────────────────────────────────────────────────

    def run_agentic_loop(
        self,
        user_query: str,
        system_prompt: str,
        tool_declarations: list[dict],
        tool_executor: Callable[[str, dict[str, Any]], str],
        max_rounds: int = 5,
        conversation_history: list[tuple[str, str]] | None = None,
    ) -> tuple[str, list[str]]:
        """
        Execute the full ReAct (Reason → Act → Observe) agentic loop.

        Loop flow:
          1. Send current conversation history to Gemini.
          2. Parse the response — filter thought parts, separate function_calls from text.
          3a. If the model produced function_calls → execute each tool, append
              the results to history, loop back to step 1.
          3b. If the model produced text (no function_calls) → return it as the
              final answer.
          4. If max_rounds is reached before a text answer is produced → return
             the last fallback message.

        Args:
            user_query:        The student's query (already formatted by build_user_prompt).
            system_prompt:     SYSTEM_PROMPT — instructs Gemini on format and tool usage.
            tool_declarations: List of Gemini FunctionDeclaration dicts (from ToolRegistry).
            tool_executor:     Callable that takes (tool_name, args_dict) and returns
                               a JSON string result. This is ToolRegistry.execute.
            max_rounds:        Maximum tool-calling rounds before forcing a text answer.
                               Prevents infinite loops if Gemini keeps calling tools.
            conversation_history: Optional list of (user_message, assistant_response) tuples
                               from prior turns. Prepended to the conversation so Gemini
                               has multi-turn context for follow-up questions.

        Returns:
            Tuple of:
              - final_response_text : The model's final answer as a string.
              - tools_called        : Deduplicated list of tool names that were called.
        """
        t0 = time.perf_counter()   # used to log total elapsed time at the end
        tools_called: list[str] = []  # accumulates tool names across all rounds

        # ── Build Gemini tool config ──────────────────────────────────────────
        # Convert our plain dict declarations to native Gemini FunctionDeclaration
        # objects and wrap them in a Tool object (required by the SDK).
        gemini_tools = [
            genai_types.Tool(
                function_declarations=[
                    genai_types.FunctionDeclaration(**d) for d in tool_declarations
                ]
            )
        ]

        # GenerateContentConfig is reused across all rounds — same tools,
        # same temperature, same system instruction throughout the conversation.
        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,   # tells Gemini how to behave
            tools=gemini_tools,                 # tools available in this conversation
            temperature=0.2,                    # low temperature for factual, consistent output
            max_output_tokens=2048,             # enough for a full structured response
            thinking_config=_THINKING_CONFIG,   # reduce (but not eliminate) thought parts
        )

        # ── Initialise conversation history ───────────────────────────────────
        # The `contents` list is the full Gemini conversation.
        # If conversation_history is provided, we prepend prior turns so Gemini
        # can understand follow-up queries like "tell me more about that" or
        # "what about Science?". Each prior turn is a (user_msg, assistant_msg) pair.
        contents: list[genai_types.Content] = []

        # Prepend prior conversation turns (if any) for multi-turn memory.
        # We keep only the last 5 turns to stay within Gemini's context window
        # and avoid excessive token usage.
        if conversation_history:
            for prev_user, prev_assistant in conversation_history[-5:]:
                contents.append(
                    genai_types.Content(
                        role="user",
                        parts=[genai_types.Part(text=prev_user)],
                    )
                )
                contents.append(
                    genai_types.Content(
                        role="model",
                        parts=[genai_types.Part(text=prev_assistant)],
                    )
                )
            log.info(
                "gemini_client.conversation_memory",
                prior_turns=len(conversation_history[-5:]),
            )

        # Append the current user query as the latest message
        contents.append(
            genai_types.Content(
                role="user",
                parts=[genai_types.Part(text=user_query)],
            )
        )

        # Default fallback — returned if all rounds are exhausted without a text answer
        final_text = "I'm sorry, I could not generate a response. Please try again."

        for round_num in range(max_rounds):
            log.debug("gemini_client.react_round", round=round_num + 1)

            # ── Call Gemini with retry logic ──────────────────────────────────
            # Occasionally the API returns an "empty output" error (a transient
            # server-side issue). We retry up to 3 times with exponential backoff.
            response = None
            last_err = None
            for attempt in range(3):
                try:
                    response = self._client.models.generate_content(
                        model=self._model,
                        contents=contents,
                        config=config,
                    )
                    break  # successful call — exit the retry loop
                except Exception as exc:
                    err_str = str(exc).lower()
                    # Only retry on the specific "empty output" error
                    if "empty" in err_str or "output text" in err_str or "tool calls" in err_str:
                        log.warning(
                            "gemini_client.empty_response_retry",
                            attempt=attempt + 1,
                            error=str(exc)[:120],
                        )
                        last_err = exc
                        time.sleep(1.5 ** attempt)  # backoff: 1s, 1.5s
                    else:
                        raise  # non-retryable error — propagate immediately

            if response is None:
                # All 3 attempts failed — give up with a clear error
                raise RuntimeError(
                    f"Gemini returned empty output after 3 attempts: {last_err}"
                )

            # ── Parse the response ────────────────────────────────────────────
            candidate = response.candidates[0]
            model_content = candidate.content  # the raw Content from Gemini

            # Separate "thought" parts (internal reasoning) from real output.
            # Thought parts have part.thought == True and must be ignored —
            # they are not function calls or final text answers.
            function_call_parts: list[genai_types.Part] = []
            text_parts: list[str] = []

            for part in model_content.parts:
                # Skip internal reasoning parts produced by the thinking mechanism
                if getattr(part, "thought", False):
                    continue
                # Check for function_call parts (tool use request from Gemini)
                if hasattr(part, "function_call") and part.function_call:
                    function_call_parts.append(part)
                # Check for text parts (the final answer or intermediate text)
                elif hasattr(part, "text") and part.text:
                    text_parts.append(part.text)

            # ── Handle final text answer ──────────────────────────────────────
            if not function_call_parts:
                # No tool calls → this is the final answer round
                if text_parts:
                    final_text = "\n".join(text_parts)
                elif round_num < max_rounds - 1:
                    # Edge case: response had only thought parts and no text.
                    # Continue the loop — Gemini may produce output in the next round.
                    log.warning("gemini_client.empty_parts_retry", round=round_num + 1)
                    continue
                log.info(
                    "gemini_client.final_answer",
                    round=round_num + 1,
                    length=len(final_text),
                    elapsed_s=round(time.perf_counter() - t0, 2),
                )
                break

            # ── Handle tool calls ─────────────────────────────────────────────
            # Step 1: Append the model's turn (containing function_call parts)
            # to the conversation history. Gemini requires this BEFORE the
            # function_response parts can be appended.
            contents.append(model_content)

            # Step 2: Execute each tool and collect the results
            response_parts: list[genai_types.Part] = []
            for fc_part in function_call_parts:
                fc = fc_part.function_call
                tool_name = fc.name
                tool_args = dict(fc.args) if fc.args else {}
                tools_called.append(tool_name)  # track which tools were used

                log.info("gemini_client.tool_call", tool=tool_name, args=list(tool_args.keys()))

                # Execute the tool — result is always a JSON string
                result_json = tool_executor(tool_name, tool_args)

                # Parse the JSON string back to a dict for Gemini's function_response.
                # Gemini requires a dict (not a string) in the function_response.
                try:
                    result_dict = json.loads(result_json)
                except json.JSONDecodeError:
                    # Fallback: wrap non-JSON result in a simple dict
                    result_dict = {"result": result_json}

                # Create the native Gemini function_response Part
                response_parts.append(
                    genai_types.Part.from_function_response(
                        name=tool_name,
                        response=result_dict,
                    )
                )

            # Step 3: Append tool results as a "user" turn.
            # IMPORTANT: Gemini's multi-turn function-calling convention requires
            # function_response parts to be in the "user" role — not "model".
            contents.append(
                genai_types.Content(role="user", parts=response_parts)
            )
            # Loop continues to round_num + 1 — Gemini will now see the tool
            # results and decide whether to call more tools or produce a final answer.

        else:
            # This `else` block runs only if the for-loop exhausted all rounds
            # without hitting a `break` (i.e. Gemini never produced a text answer).
            log.warning("gemini_client.max_rounds_exceeded", max_rounds=max_rounds)

        # Deduplicate tools_called while preserving order (dict.fromkeys trick)
        return final_text, list(dict.fromkeys(tools_called))
