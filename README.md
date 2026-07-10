# Student Learning Assistant

An AI-powered system that helps students understand what to study next based on their performance and learning history.

> **Powered by:** Google Gemini 2.5 Flash (LLM) · Gemini Embedding 2 (3072-dim) · FAISS · FastAPI · Streamlit

---

## Architecture

```
Student Query  ──►  FastAPI /chat  ──►  AgentOrchestrator
                 OR Streamlit UI              │
                                   GeminiClient (gemini-2.5-flash)
                                   ┌─────────┴─────────┐
                                   │   Tool Registry    │
                                   │ get_weak_topics    │── DataStore (JSON)
                                   │ get_upcoming_tests │── DataStore (JSON)
                                   │ recommend_material │── HybridRetriever
                                   │ get_study_plan     │── HybridRetriever
                                   └────────────────────┘
                                             │
                                   HybridRetriever
                                   ├── Structured filter (exact topic)
                                   └── SemanticIndex
                                         └── gemini-embedding-2 → FAISS
```

### Key Design Decisions

| Decision | Rationale |
|----------|-----------| 
| **Custom ReAct loop** over LangChain | Transparent, debuggable, no framework lock-in |
| **FAISS** over ChromaDB | Zero infrastructure, fastest for small corpora |
| **Hybrid retrieval** | Exact match for explicit topics + semantic fallback for fuzzy queries |
| **Tools = data, LLM = reasoning** | LLM never sees raw JSON; it only synthesizes structured tool outputs |
| **Gemini function_response Parts** | Native Gemini history format ensures correct multi-turn tool calling |

---

## Approach

### Problem Decomposition
The core challenge is turning a vague student query ("I'm weak in Algebra") into a **specific, data-backed, actionable response**. This requires three things working together:
1. **Understanding intent** — is this a weakness question, test-prep, or schedule request?
2. **Retrieving real data** — actual scores, test dates, and curated materials — not guesses
3. **Synthesising guidance** — combining multiple data points into a coherent, personalised plan

### Why an AI Agent with Tools?
A plain LLM would hallucinate scores and material titles. A rule-based system can't handle natural language. The solution is an **AI agent** (ReAct pattern) that:
- Uses the LLM **only** for reasoning and language generation
- Uses **tools** exclusively to fetch real student data
- Loops until it has enough information before generating a response

Every score, material, and date in a response comes from a real tool call — never fabricated.

### Retrieval Strategy
Student queries are often fuzzy ("something for algebra practice"). A single method fails:
- **Keyword search** misses synonyms and topic variations
- **Pure semantic search** can drift from the intended topic

The solution is a **Hybrid Retriever**:
1. **Structured filter** — exact topic match, returns score = 1.0
2. **Semantic search** — `gemini-embedding-2` (3072-dim) + FAISS `IndexFlatIP` cosine similarity
3. **Merge and deduplicate** — structured results ranked above semantic, sorted by score

### ReAct Loop (Reason → Act → Observe)
Each query goes through up to 5 rounds:
1. **Reason** — Gemini reads the query and decides which tools to call
2. **Act** — Tools execute and return structured JSON
3. **Observe** — Results are injected back as native `function_response` Parts
4. **Repeat** — Until Gemini has enough data for a final answer

The loop is **stateless per request** — no shared memory between queries.

### Data Design
All student data lives in four JSON files loaded at startup into a `DataStore` singleton:

| File | Contains |
|------|----------|
| `student_profile.json` | Name, grade, weak/strong topics, daily study time |
| `performance_history.json` | Per-subject scores, topic-level breakdowns |
| `upcoming_tests.json` | Test dates, topics covered, urgency flags |
| `study_materials.json` | 8 materials with topic, type, difficulty, duration |

---

## High-Level Workflow

```mermaid
flowchart TD
    A([Student Query]) --> B[FastAPI /chat endpoint\nor Streamlit UI]
    B --> C{Student ID valid?}
    C -- No --> D([404 Not Found])
    C -- Yes --> E[AgentOrchestrator]
    E --> F[GeminiClient - gemini-2.5-flash]
    F --> G{ReAct Loop Round 1}
    G -- Tool calls --> H[Tool Registry]
    H --> I[get_weak_topics]
    H --> J[get_upcoming_tests]
    H --> K[recommend_study_material]
    H --> L[get_study_plan]
    I --> M[(DataStore - JSON Files)]
    J --> M
    K --> N[HybridRetriever]
    L --> N
    N --> O[Structured Filter - Exact match]
    N --> P[SemanticIndex - FAISS + Gemini Embeddings]
    O --> Q([Tool Results JSON])
    P --> Q
    Q --> R{ReAct Loop Round 2+}
    R -- More tools needed --> H
    R -- Final answer ready --> S[Synthesise Personalised Response]
    S --> T([Student receives actionable guidance])
```

---

## Quick Start

### Prerequisites

- Python 3.11+
- A free **Google Gemini API key** → [Get one at aistudio.google.com](https://aistudio.google.com/app/apikey)

### Installation

```bash
# Clone / navigate to project
cd student-learning-assistant

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate          # On Windows: .venv\Scripts\activate

# Install all runtime dependencies (faiss-cpu needs pre-built wheels)
pip install --only-binary=faiss-cpu,numpy -r requirements.txt

# Install project source in editable mode
pip install -e . --no-deps

# (Optional) Install testing tools
pip install -r requirements-dev.txt
```

### Configuration

```bash
cp .env.example .env
# Open .env and add your GEMINI_API_KEY
```

Or export directly:

```bash
export GEMINI_API_KEY=your_key_here
```

---

## Running the System

Three ways to interact with the assistant:

### Option 1 — Streamlit Chat UI (Recommended)

The easiest way to interact with the assistant — a fully featured web chat interface.

```bash
# With GEMINI_API_KEY already in .env:
streamlit run scripts/streamlit_app.py --server.port 8501

# Or pass the key directly:
GEMINI_API_KEY=your_key streamlit run scripts/streamlit_app.py
```

Open **http://localhost:8501** in your browser.

**Features of the Streamlit UI:**
- 💬 Full chat interface with message history
- 📊 Sidebar showing live subject scores with progress bars
- ⚠️ Weak topics and strong topics panel
- 📅 Upcoming test countdown with urgency highlights
- 💡 Suggested quick-query buttons (one click to ask)
- 🔧 Tool call transparency — shows which tools were used per response
- Dark theme with a premium design

### Option 2 — FastAPI REST Server

```bash
uvicorn assistant.main:app --app-dir src --host 0.0.0.0 --port 8000
```

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health check**: http://localhost:8000/health

### Option 3 — Interactive CLI

```bash
python scripts/cli.py
# Or non-interactive:
python scripts/cli.py --query "I am weak in Algebra. What should I do next?"
python scripts/cli.py --student S123 --query "What should I study this week?"
```

---

## Streamlit UI — Detailed Guide

### Launching

```bash
cd student-learning-assistant
GEMINI_API_KEY=your_key streamlit run scripts/streamlit_app.py --server.port 8501
```

> First launch takes ~15 seconds to build the FAISS semantic index (embedding all study materials via Gemini API). Subsequent interactions are fast.

### Interface Layout

```
┌────────────────────┬──────────────────────────────────────────┐
│     SIDEBAR        │              MAIN CHAT AREA              │
│                    │                                          │
│  Learning          │  [Welcome message + quick-start tips]    │
│  Assistant         │                                          │
│  ─────────────     │  💡 Try one of these:                    │
│                    │  [What are my weak topics?] [Study plan] │
│  📊 Subject Scores │  [Upcoming tests?]  [Algebra resources]  │
│  Mathematics  52%  │                                          │
│  Science      68%  │  ─────────────────────────────────────── │
│  English      74%  │                                          │
│                    │  Student: I am weak in Algebra...        │
│  ⚠️ Weak Topics    │                                          │
│  • Algebra         │  🤖 [Thinking... tool calls shown]       │
│  • Quadratic Eq.   │                                          │
│  • Trigonometry    │  📊 Your Situation                       │
│                    │  🎯 Recommendation                       │
│  ✅ Strong Topics   │  📚 Study Resources                      │
│  • Linear Eq.      │  ⏰ Timeline                             │
│                    │                                          │
│  [Clear Chat]      │  [Type your message here...]             │
└────────────────────┴──────────────────────────────────────────┘
```

### Suggested Queries (Quick Buttons)

| Button | What it does |
|--------|-------------|
| "What are my weak topics?" | Lists all weak areas ranked by urgency |
| "Give me a 7-day study plan" | Full week schedule with materials per day |
| "Any urgent tests coming up?" | Lists upcoming tests with days remaining |
| "Recommend Algebra resources" | Top study materials for Algebra |

### Tool Transparency

Each assistant response shows which tools were called:
- `get_weak_topics` — fetched student's weak areas and scores
- `get_upcoming_tests` — checked for upcoming exams
- `recommend_study_material` — retrieved relevant materials via hybrid search
- `get_study_plan` — generated a personalised day-by-day plan

---

## API Reference

### `GET /health`

Returns server status and model configuration.

```json
{
  "status": "ok",
  "version": "0.1.0",
  "llm_provider": "Google Gemini (gemini-2.5-flash)",
  "embedding_model": "gemini-embedding-2"
}
```

### `POST /chat`

Submit a natural language student query.

**Request:**
```json
{
  "student_id": "S123",
  "query": "I am weak in Algebra. What should I do next?"
}
```

**Response:**
```json
{
  "student_id": "S123",
  "query": "I am weak in Algebra. What should I do next?",
  "response": "Hello Arjun! ...(personalized response)...",
  "tools_called": ["get_weak_topics", "get_upcoming_tests", "recommend_study_material"]
}
```

**Error responses:**
| Code | Reason |
|------|--------|
| 404 | Student ID not found |
| 422 | Missing/invalid fields (empty query, wrong format) |
| 500 | Internal agent error |

---

## Tools

The agent has 4 tools it can call autonomously:

| Tool | When Called | Returns |
|------|-------------|---------|
| `get_weak_topics` | Any weakness/priority query | Weak topics ranked by urgency, subject scores |
| `get_upcoming_tests` | Test/exam mentions | Tests sorted by date, overlap with weak topics |
| `recommend_study_material` | Resource requests | Materials ranked by semantic + exact relevance |
| `get_study_plan` | Weekly/schedule queries | Day-by-day plan with topic and material per day |

---

## Testing

```bash
# Run all tests (retrieval tests require GEMINI_API_KEY, others do not)
pytest tests/ -v

# Run only the tests that don't need an API key
pytest tests/test_data_loader.py tests/test_tools.py tests/test_api.py -v

# Run with coverage report
pytest tests/ --cov=src/assistant --cov-report=term-missing

# Run only retrieval tests (requires GEMINI_API_KEY)
GEMINI_API_KEY=<key> pytest tests/test_retrieval.py -v
```

### Test Summary

| File | Tests | API Key? | What it covers |
|------|-------|----------|----------------|
| `test_data_loader.py` | 17 | ❌ | DataStore, Pydantic models, error handling |
| `test_retrieval.py` | 19 | ✅ | SemanticIndex (FAISS), HybridRetriever |
| `test_tools.py` | 30 | ❌ | All 4 tools, ToolRegistry, schemas |
| `test_api.py` | 15 | ❌ | FastAPI /health, /chat, validation errors |

---

## 📂 Project Structure

```
student-learning-assistant/
├── README.md
├── pyproject.toml              # Dependencies & build config
├── requirements.txt            # Runtime dependencies (pip install -r)
├── requirements-dev.txt        # Testing dependencies
├── .env.example                # Environment template (copy to .env)
├── .gitignore
│
├── data/                       # Student data (JSON)
│   ├── student_profile.json    # Name, grade, weak/strong topics
│   ├── performance_history.json# Per-subject scores and breakdowns
│   ├── study_materials.json    # 8 study materials with metadata
│   └── upcoming_tests.json     # Test dates, topics, urgency flags
│
├── src/assistant/
│   ├── config.py               # pydantic-settings (.env loader)
│   ├── logging_config.py       # structlog JSON/console logging
│   ├── main.py                 # FastAPI app + startup lifecycle
│   │
│   ├── models/                 # Pydantic data models
│   │   ├── student.py          # StudentProfile, PerformanceHistory
│   │   ├── materials.py        # StudyMaterial, MaterialRecommendation
│   │   ├── tests.py            # UpcomingTest, UpcomingTestsData
│   │   └── api.py              # ChatRequest, ChatResponse, HealthResponse
│   │
│   ├── data/loader.py          # DataStore singleton (JSON → Pydantic)
│   │
│   ├── retrieval/
│   │   ├── semantic.py         # gemini-embedding-2 + FAISS IndexFlatIP
│   │   └── hybrid.py           # HybridRetriever (exact + semantic)
│   │
│   ├── tools/
│   │   ├── weak_topics.py      # get_weak_topics (priority scoring)
│   │   ├── upcoming_tests.py   # get_upcoming_tests (urgency + overlap)
│   │   ├── study_material.py   # recommend_study_material (hybrid search)
│   │   ├── study_plan.py       # get_study_plan (7-day scheduler)
│   │   └── registry.py         # ToolRegistry + Gemini function schemas
│   │
│   ├── agent/
│   │   ├── llm_client.py       # GeminiClient (ReAct loop, thinking filter)
│   │   ├── orchestrator.py     # AgentOrchestrator (async, stateless)
│   │   └── prompts.py          # System prompt + user prompt builder
│   │
│   └── api/
│       └── routes.py           # /chat + /health FastAPI routes
│
├── tests/
│   ├── conftest.py             # Shared fixtures (FAISS index, retriever)
│   ├── test_data_loader.py     # DataStore + model tests (17)
│   ├── test_retrieval.py       # Retrieval layer tests (19)
│   ├── test_tools.py           # Tool function tests (30)
│   └── test_api.py             # FastAPI endpoint tests (15)
│
└── scripts/
    ├── streamlit_app.py        # Streamlit chat UI (http://localhost:8501)
    └── cli.py                  # Interactive + single-query CLI
```

---

## Sample Queries & Responses

### "I am weak in Algebra. What should I do next?"
```
📊 Your Situation
Arjun, Algebra is your top priority weak area with a Mathematics score of 52%.
Your Math Weekly Test covers Algebra — prepare urgently.

🎯 Recommendation
1. Review Algebra basics using M101 (45 min)
2. Practice with M102 problem set (60 min)

📚 Study Resources
• M101: Algebra Basics Revision Notes — 45 min (Notes)
• M102: Algebra Practice Problems Set — 60 min (Practice)

⏰ Timeline
Day 1: M101 (45 min) + start M102 (45 min)
Day 2: Complete M102 (15 min remaining)

🔧 Tools used: get_weak_topics, get_upcoming_tests, recommend_study_material
```

### "What should I study this week?"
📊 Your Situation — Arjun, here are your weak topics in priority order:

Algebra (Mathematics: 52%) — lowest score, foundational topic
Quadratic Equations (Mathematics: 52%) — builds on Algebra
Light - Reflection and Refraction (Science: 63%) You have no urgent tests right now, so we can focus on strengthening your foundational understanding.
🎯 Recommendation — To make the most of your week, you should prioritise Algebra first. Here's why:

It's currently your lowest-scoring topic in Mathematics (52%).
Algebra is a foundational topic; mastering it will significantly help you with Quadratic Equations, your second weak topic.
Since there are no urgent tests, this is the perfect time to build a strong base.
📚 Study Resources — For Algebra, I recommend the following materials:

Algebra Basics Revision Notes (M101) — Comprehensive revision notes covering algebraic expressions, variables, constants, and basic operations — 45 min
Algebra Practice Problems Set (M102) — Curated set of 50 practice problems on algebraic simplification and substitution — 60 min
⏰ Timeline — With 90 minutes of study time available per day, here's a plan for your week:

Day 1:
Algebra Basics Revision Notes (M101) — 45 min
Start Algebra Practice Problems Set (M102) — 45 min
Day 2:
Complete Algebra Practice Problems Set (M102) — 15 min (remaining)
Begin Quadratic Equations Concept Video (M103) — 30 min
Start Quadratic Equations Solved Examples (M104) — 45 min
Day 3:
Complete Quadratic Equations Solved Examples (M104) — 40 min (remaining)
Review any difficult Algebra or Quadratic Equation problems — 50 min
Day 4:
Light - Reflection and Refraction (find relevant materials) — 90 min
Day 5:
Light - Reflection and Refraction (find relevant materials) — 90 min
Day 6 & 7:
Review all topics covered this week and practice mixed problems — 90 min each day

### "Which topic should I prioritize first?"
📊 Your Situation — Arjun, here are your weak topics in priority order:

Algebra (Mathematics: 52%) — lowest score, foundational topic
Quadratic Equations (Mathematics: 52%) — builds on Algebra
Light - Reflection and Refraction (Science: 63%) You have no urgent tests right now, so focusing on foundational improvement is key.
🎯 Recommendation — Your #1 priority is Algebra. Here's why:

It has the lowest score (52%) in Mathematics, making it a critical area for improvement.
Algebra is a foundational topic for Quadratic Equations, your second weakest area. Mastering Algebra will significantly help you understand and improve in Quadratic Equations.
Starting with Algebra will provide a strong base for other mathematical concepts.
📚 Study Resources — For Algebra:

Algebra Basics Revision Notes (M101) — Comprehensive revision notes covering algebraic expressions, variables, constants, and basic operations — 45 min
Algebra Practice Problems Set (M102) — Curated set of 50 practice problems on algebraic simplification and substitution — 60 min
⏰ Timeline — With your 90 minutes of study time per day:

Day 1: Review Algebra Basics Revision Notes (M101) (45 min) and begin Algebra Practice Problems Set (M102) (45 min).
Day 2: Complete the remaining Algebra Practice Problems Set (M102) (15 min) and then move on to reviewing Quadratic Equations.
---

## ⚙️ Configuration Reference

All settings are loaded from a `.env` file in the project root.
Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

### Complete `.env` file

```ini
# Student Learning Assistant — Environment Configuration

# ─── Google Gemini API ─────────────────────────────────────────────────────────
GEMINI_API_KEY=your_gemini_api_key_here    # ← REQUIRED — get free at aistudio.google.com
GEMINI_CHAT_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-2

# ─── Retrieval Settings ────────────────────────────────────────────────────────
SEMANTIC_SIMILARITY_THRESHOLD=0.3
SEMANTIC_TOP_K=5

# ─── Data Paths ────────────────────────────────────────────────────────────────
DATA_DIR=./data

# ─── API Settings ──────────────────────────────────────────────────────────────
API_HOST=0.0.0.0
API_PORT=8000
API_RELOAD=true

# ─── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL=INFO
LOG_FORMAT=console

# ─── Agent Settings ────────────────────────────────────────────────────────────
AGENT_MAX_TOOL_ROUNDS=5
```

### Variable Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `GEMINI_API_KEY` | — | **Required.** Get free at [aistudio.google.com](https://aistudio.google.com/app/apikey) |
| `GEMINI_CHAT_MODEL` | `gemini-2.5-flash` | LLM for chat + function calling |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2` | Embedding model (3072-dim vectors) |
| `SEMANTIC_SIMILARITY_THRESHOLD` | `0.3` | Minimum cosine similarity to include a result |
| `SEMANTIC_TOP_K` | `5` | Max results per semantic search call |
| `DATA_DIR` | `./data` | Path to the folder containing the 4 JSON data files |
| `API_HOST` | `0.0.0.0` | FastAPI server host |
| `API_PORT` | `8000` | FastAPI server port |
| `API_RELOAD` | `true` | Auto-reload on code changes (disable in production) |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG` / `INFO` / `WARNING` / `ERROR`) |
| `LOG_FORMAT` | `console` | Log format: `console` (coloured) or `json` (structured) |
| `AGENT_MAX_TOOL_ROUNDS` | `5` | Max ReAct loop iterations per query |

---

## Known Limitations

1. **Single student** — currently wired to `S123`; adding students is a JSON-file operation
2. **Conversation memory is session-only** — the Streamlit UI remembers the last 5 turns within a session, but memory resets when the page is refreshed (no persistent storage)
3. **Static data** — scores don't update automatically after tests
4. **Gemini API rate limits** — free tier is ~15 req/min; embedding 8 docs takes ~10s on first launch

---

## Future Improvements

| Priority | Feature |
|----------|---------|
| High | PostgreSQL + pgvector backend for multi-student persistent storage |
| High | Conversation memory (session-based) for multi-turn dialogues |
| Medium | Auto-update performance scores after test completion |
| Medium | Spaced repetition scheduling (SM-2 algorithm) |
| Low | Teacher dashboard for monitoring student progress |
| Low | Mobile-responsive PWA version of the Streamlit UI |

---

## Technical Notes

### Gemini Embedding API Behaviour (Important)
`gemini-embedding-2` via `google-genai` SDK v2.x treats `contents=[list]` as a **single multi-part document** — it returns only 1 embedding regardless of list length. The fix: call `embed_content` once per document with a plain string `contents=text`. See [`semantic.py`](src/assistant/retrieval/semantic.py).

### Gemini 2.5 Flash Thinking Parts
`gemini-2.5-flash` returns internal "thought" parts before its actual response. These must be filtered out before checking for function calls or text. The client sets `ThinkingConfig(thinking_budget=0)` and filters `part.thought == True` parts. See [`llm_client.py`](src/assistant/agent/llm_client.py).

### Function Calling History
Gemini requires tool results as `Part.from_function_response()` in the `user` role — not as plain text messages. Our `GeminiClient` maintains the full `Content` history in Gemini-native format across all ReAct rounds.

---

## License

MIT
