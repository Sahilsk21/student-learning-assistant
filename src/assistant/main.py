"""
FastAPI application entry point.

This file does two things:
  1. Defines the startup / shutdown lifecycle (the `lifespan` context manager).
  2. Creates and configures the FastAPI app instance.

STARTUP SEQUENCE (runs once when the server starts):
  1. Configure structured logging (structlog → stdout).
  2. Load all JSON data files into the DataStore singleton.
  3. Build the FAISS semantic index by calling Gemini embeddings for all
     study materials. This takes ~10–15 seconds but only runs once.
  4. Wire together HybridRetriever, ToolRegistry, GeminiClient, and
     AgentOrchestrator.
  5. Attach all singletons to app.state so route handlers can access them
     via `request.app.state.*`.

SHUTDOWN (runs when the server receives SIGTERM / Ctrl+C):
  - Currently just logs the shutdown event.
  - Add cleanup code here if you later add DB connections, file handles, etc.

CORS:
  - Allow-all origins is set for development convenience.
  - Restrict `allow_origins` in production to your frontend domain.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from assistant.agent.llm_client import GeminiClient
from assistant.agent.orchestrator import AgentOrchestrator
from assistant.config import settings
from assistant.data.loader import data_store
from assistant.logging_config import configure_logging, get_logger
from assistant.retrieval.hybrid import HybridRetriever
from assistant.retrieval.semantic import SemanticIndex
from assistant.tools.registry import ToolRegistry
from assistant.api.routes import router

# Configure structured logging BEFORE any other imports that might log.
# This ensures all log output goes through structlog from the start.
configure_logging()
log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Application startup and shutdown lifecycle manager.

    FastAPI calls this function once when the server starts (code before `yield`)
    and once when the server shuts down (code after `yield`).

    All expensive initialisation (data loading, FAISS index building, API client
    creation) happens here so it runs exactly once, not on every request.
    The initialised objects are attached to `app.state` so any route handler
    can access them via `request.app.state.<attribute>`.
    """
    # ── STARTUP ───────────────────────────────────────────────────────────────
    log.info("app.startup.begin")

    # Step 1: Load all student data from JSON files into the in-memory DataStore.
    # data_store is a module-level singleton defined in assistant/data/loader.py.
    # After this call, data_store.get_profile(), .get_performance(), etc. work.
    data_store.load()
    app.state.data_store = data_store  # make accessible in route handlers

    # Step 2: Build the FAISS semantic index.
    # SemanticIndex embeds all 8 study materials using the Gemini embedding API.
    # This is the slowest part of startup (~10–15s) but runs only once.
    semantic_index = SemanticIndex()

    # HybridRetriever wraps both the SemanticIndex and the DataStore.
    # It combines exact-topic filtering (from DataStore) with semantic search
    # (from the FAISS index) to find the most relevant study materials.
    retriever = HybridRetriever(data_store, semantic_index)
    retriever.build_index()  # triggers the Gemini embedding calls
    app.state.retriever = retriever

    # Step 3: Create the ToolRegistry — binds tool names to Python functions.
    # The registry holds references to data_store and retriever so tools
    # don't need to manage these dependencies themselves.
    tool_registry = ToolRegistry(data_store, retriever)
    app.state.tool_registry = tool_registry

    # Step 4: Create the Gemini LLM client and the agent orchestrator.
    # GeminiClient manages the Gemini API connection and the ReAct loop.
    # AgentOrchestrator coordinates prompts, tools, and the LLM for each request.
    llm_client = GeminiClient()
    orchestrator = AgentOrchestrator(llm_client, tool_registry)
    app.state.orchestrator = orchestrator  # route handlers call orchestrator.process_query()

    log.info("app.startup.complete", students=data_store.known_student_ids)

    yield  # FastAPI serves requests between startup and shutdown

    # ── SHUTDOWN ──────────────────────────────────────────────────────────────
    # Add cleanup here if you later add persistent connections (DB, Redis, etc.)
    log.info("app.shutdown")


# ── FastAPI app ────────────────────────────────────────────────────────────────
# `lifespan=lifespan` connects our startup/shutdown function to FastAPI.
# `docs_url="/docs"` enables the interactive Swagger UI at http://localhost:8000/docs.
app = FastAPI(
    title="Student Learning Assistant",
    description=(
        "AI-powered assistant that provides personalised study guidance "
        "based on student performance, weak topics, and upcoming tests. "
        "Uses Google Gemini for LLM + embeddings and FAISS for semantic search."
    ),
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",      # Swagger UI
    redoc_url="/redoc",    # ReDoc documentation
)

# ── CORS middleware ────────────────────────────────────────────────────────────
# Cross-Origin Resource Sharing — allows the Streamlit frontend (running on
# a different port) and any other client to call this API.
# WARNING: allow_origins=["*"] is fine for development but should be
# restricted to your production frontend domain in a deployed environment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],              # allow requests from any origin
    allow_methods=["GET", "POST"],    # only the HTTP methods we actually use
    allow_headers=["*"],              # allow all request headers
)

# Register the API routes (defined in assistant/api/routes.py)
# All routes will be prefixed with the router's settings (no prefix = root level).
app.include_router(router)
