"""
Streamlit Chat UI — Student Learning Assistant

A premium, dark-themed chat interface that connects to the full agent stack:
  • Shows student profile, scores, and weak topics in the sidebar
  • Uses st.chat_input / st.chat_message for a native chat feel
  • Streams tool-call activity as status messages during inference
  • Renders tool badge chips beneath each AI response
  • Caches the heavy startup (FAISS index build) with st.cache_resource
  • Suggested quick-query buttons below the chat input
"""

import asyncio
import sys
from pathlib import Path

import streamlit as st

# ── Path bootstrap (works both as script and from project root) ───────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# ── Page config (MUST be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Student Learning Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* ── Global tokens ───────────────────────────────────────────────────────── */
:root {
    --bg-primary:    #0f1117;
    --bg-card:       #1a1d27;
    --bg-sidebar:    #13151f;
    --accent:        #6c63ff;
    --accent-light:  #8b83ff;
    --accent-glow:   rgba(108,99,255,0.25);
    --success:       #22c55e;
    --warning:       #f59e0b;
    --danger:        #ef4444;
    --text-primary:  #e8eaf0;
    --text-muted:    #8b92a8;
    --border:        rgba(255,255,255,0.06);
}

/* App background */
.stApp { background: var(--bg-primary); }
section[data-testid="stSidebar"] { background: var(--bg-sidebar) !important; border-right: 1px solid var(--border); }

/* Hide default Streamlit header/footer */
#MainMenu, footer, header { visibility: hidden; }

/* ── Top header bar ──────────────────────────────────────────────────────── */
.app-header {
    display: flex; align-items: center; gap: 14px;
    padding: 1.2rem 0 1.6rem 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.4rem;
}
.app-header .icon { font-size: 2.4rem; line-height: 1; }
.app-header h1  { margin: 0; font-size: 1.7rem; font-weight: 700; color: var(--text-primary); }
.app-header p   { margin: 0; font-size: 0.85rem; color: var(--text-muted); }
.status-dot { width: 9px; height: 9px; border-radius: 50%; background: var(--success); box-shadow: 0 0 8px var(--success); display: inline-block; margin-right: 6px; }

/* ── Sidebar profile card ────────────────────────────────────────────────── */
.profile-card {
    background: linear-gradient(135deg, rgba(108,99,255,0.18), rgba(108,99,255,0.05));
    border: 1px solid rgba(108,99,255,0.3);
    border-radius: 14px; padding: 1.1rem 1.2rem; margin-bottom: 1rem;
}
.profile-name { font-size: 1.15rem; font-weight: 700; color: var(--text-primary); margin-bottom: 4px; }
.profile-sub  { font-size: 0.78rem; color: var(--text-muted); margin-bottom: .8rem; }
.profile-badge {
    display: inline-block; background: rgba(108,99,255,0.2);
    border: 1px solid rgba(108,99,255,0.35); color: var(--accent-light);
    border-radius: 20px; padding: 2px 10px; font-size: 0.72rem; font-weight: 600; margin: 2px;
}

/* Score bars */
.score-row { margin: 6px 0; }
.score-label { font-size: 0.76rem; color: var(--text-muted); margin-bottom: 3px; display: flex; justify-content: space-between; }
.score-bar { height: 6px; border-radius: 6px; background: rgba(255,255,255,0.08); overflow: hidden; }
.score-fill { height: 100%; border-radius: 6px; transition: width .6s ease; }

/* Weak topics list */
.weak-topic {
    display: flex; align-items: center; gap: 8px;
    background: rgba(239,68,68,0.08); border: 1px solid rgba(239,68,68,0.2);
    border-radius: 8px; padding: 6px 10px; margin: 4px 0; font-size: 0.8rem; color: #fca5a5;
}
.priority-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }

/* ── Chat messages ───────────────────────────────────────────────────────── */
.stChatMessage { border-radius: 12px !important; }

/* Tool chip badges */
.tool-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.tool-chip {
    display: inline-flex; align-items: center; gap: 5px;
    background: rgba(108,99,255,0.12); border: 1px solid rgba(108,99,255,0.3);
    color: var(--accent-light); border-radius: 20px;
    padding: 3px 10px; font-size: 0.72rem; font-weight: 600;
}
.tool-chip .chip-icon { font-size: 0.9em; }

/* ── Suggested queries ───────────────────────────────────────────────────── */
.suggest-label { font-size: 0.78rem; color: var(--text-muted); margin: .6rem 0 .35rem 0; font-weight: 500; letter-spacing: .03em; }

/* ── Welcome screen ─────────────────────────────────────────────────────── */
.welcome-box {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 18px; padding: 2.5rem; text-align: center;
    max-width: 620px; margin: 3rem auto;
}
.welcome-box h2 { color: var(--text-primary); font-size: 1.5rem; margin-bottom: .5rem; }
.welcome-box p  { color: var(--text-muted); font-size: .9rem; margin-bottom: 1.5rem; }
.quick-btn {
    display: inline-block; width: 100%;
    background: rgba(108,99,255,0.1); border: 1px solid rgba(108,99,255,0.3);
    color: var(--accent-light); border-radius: 10px;
    padding: 10px 14px; margin: 5px 0; font-size: .85rem;
    text-align: left; cursor: pointer;
    transition: background .2s, transform .15s;
}
.quick-btn:hover { background: rgba(108,99,255,0.22); transform: translateX(3px); }

/* Stat cards in sidebar */
.stat-card {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 10px; padding: .7rem 1rem; margin: .4rem 0;
    display: flex; justify-content: space-between; align-items: center;
}
.stat-card .stat-label { font-size: .75rem; color: var(--text-muted); }
.stat-card .stat-value { font-size: 1.1rem; font-weight: 700; color: var(--text-primary); }
</style>
""",
    unsafe_allow_html=True,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

TOOL_META = {
    "get_weak_topics":         ("🧩", "Weak Topics"),
    "get_upcoming_tests":      ("📅", "Upcoming Tests"),
    "recommend_study_material": ("📚", "Study Materials"),
    "get_study_plan":          ("🗓️", "Study Plan"),
}

SUGGESTED_QUERIES = [
    "I am weak in Algebra. What should I do next?",
    "What should I study this week?",
    "Which topic should I prioritise first?",
    "I have a Maths test coming up. Help me prepare.",
    "What are my weak areas?",
    "Give me a 7-day study plan.",
]

SCORE_COLORS = {
    range(0, 50):  ("#ef4444", "Needs Work"),
    range(50, 70): ("#f59e0b", "Improving"),
    range(70, 85): ("#22c55e", "Good"),
    range(85, 101):("#6c63ff", "Excellent"),
}


def get_score_color(score: int) -> tuple[str, str]:
    for r, (color, label) in SCORE_COLORS.items():
        if score in r:
            return color, label
    return "#8b92a8", "N/A"


def score_bar_html(subject: str, score: int) -> str:
    color, label = get_score_color(score)
    return f"""
<div class="score-row">
  <div class="score-label"><span>{subject}</span><span style="color:{color}">{score}% · {label}</span></div>
  <div class="score-bar"><div class="score-fill" style="width:{score}%;background:{color}"></div></div>
</div>"""


def tool_chips_html(tools: list[str]) -> str:
    chips = ""
    for t in tools:
        icon, label = TOOL_META.get(t, ("🔧", t))
        chips += f'<span class="tool-chip"><span class="chip-icon">{icon}</span>{label}</span>'
    return f'<div class="tool-chips">{chips}</div>'


# ── Cached resource: initialise the full agent stack once ─────────────────────

@st.cache_resource(show_spinner=False)
def init_agent():
    """Build FAISS index and wire all components. Cached across sessions."""
    from assistant.config import settings
    from assistant.data.loader import DataStore
    from assistant.retrieval.semantic import SemanticIndex
    from assistant.retrieval.hybrid import HybridRetriever
    from assistant.tools.registry import ToolRegistry
    from assistant.agent.llm_client import GeminiClient
    from assistant.agent.orchestrator import AgentOrchestrator

    ds = DataStore()
    ds.load(data_dir=Path("data"))

    idx = SemanticIndex()
    ret = HybridRetriever(ds, idx)
    ret.build_index()

    reg = ToolRegistry(ds, ret)
    llm = GeminiClient()
    orch = AgentOrchestrator(llm, reg)

    return ds, orch


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar(ds, student_id: str) -> None:
    with st.sidebar:
        st.markdown("##  Learning Assistant")
        st.divider()

        try:
            profile = ds.get_profile(student_id)

            # Profile card
            st.markdown(f"""
<div class="profile-card">
  <div class="profile-name">👤 {profile.name}</div>
  <div class="profile-sub">Grade {profile.grade} · {profile.board} · {profile.target_exam}</div>
  <div>
    <span class="profile-badge">⏱ {profile.daily_study_time_minutes} min/day</span>
    <span class="profile-badge">Grade {profile.grade}</span>
  </div>
</div>""", unsafe_allow_html=True)

            # Performance scores
            st.markdown("####  Subject Scores")
            perf = ds.get_performance(student_id)
            for sp in perf.subject_performance:
                st.markdown(score_bar_html(sp.subject, int(sp.overall_score_percentage)), unsafe_allow_html=True)

            st.divider()

            # Weak topics
            st.markdown("####  Weak Topics")
            priority_colors = ["#ef4444", "#f59e0b", "#8b92a8"]
            for i, topic in enumerate(profile.weak_topics):
                color = priority_colors[min(i, len(priority_colors) - 1)]
                st.markdown(f"""
<div class="weak-topic">
  <div class="priority-dot" style="background:{color}"></div>
  {topic}
</div>""", unsafe_allow_html=True)

            # Strong topics
            if profile.strong_topics:
                st.divider()
                st.markdown("####  Strong Topics")
                for topic in profile.strong_topics:
                    st.markdown(f"""
<div style="display:flex;align-items:center;gap:8px;background:rgba(34,197,94,0.08);
border:1px solid rgba(34,197,94,0.2);border-radius:8px;padding:6px 10px;margin:4px 0;
font-size:.8rem;color:#86efac">
  <div style="width:8px;height:8px;border-radius:50%;background:#22c55e;flex-shrink:0"></div>
  {topic}
</div>""", unsafe_allow_html=True)

        except Exception:
            st.error(f"Student {student_id} not found")

        st.divider()
        # Stats
        n_messages = len([m for m in st.session_state.get("messages", []) if m["role"] == "user"])
        st.markdown(f"""
<div class="stat-card"><span class="stat-label">Queries asked</span><span class="stat-value">{n_messages}</span></div>""",
                    unsafe_allow_html=True)

        st.divider()
        if st.button(" Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


# ── Welcome screen ────────────────────────────────────────────────────────────

def render_welcome():
    st.markdown("""
<div class="welcome-box">
  <div style="font-size:3.5rem;margin-bottom:.5rem">📚</div>
  <h2>Hello, Arjun! Ready to study?</h2>
  <p>Ask me anything about your studies — I'll check your performance data,
  upcoming tests, and recommend the best materials for you.</p>
</div>
""", unsafe_allow_html=True)

    # Suggested query buttons in 2 columns
    st.markdown('<div class="suggest-label"> Try one of these:</div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, q in enumerate(SUGGESTED_QUERIES):
        if cols[i % 2].button(q, key=f"suggest_{i}", use_container_width=True):
            return q
    return None


# ── Main app ──────────────────────────────────────────────────────────────────

def main():
    student_id = "S123"

    # Header
    st.markdown("""
<div class="app-header">
  <div class="icon">📚</div>
  <div>
    <h1>Student Learning Assistant</h1>
    <p><span class="status-dot"></span>Powered by Gemini 2.5 Flash · FAISS Semantic Search</p>
  </div>
</div>""", unsafe_allow_html=True)

    # Initialise components
    with st.spinner(" Building semantic index (first load takes ~15s)..."):
        try:
            ds, orchestrator = init_agent()
        except Exception as e:
            st.error(f"**Startup failed:** {e}")
            st.info("Make sure `GEMINI_API_KEY` is set in your `.env` file.")
            st.stop()

    # Sidebar
    render_sidebar(ds, student_id)

    # Session state
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Replay chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🎓" if msg["role"] == "user" else "🤖"):
            st.markdown(msg["content"])
            if msg.get("tools_called"):
                st.markdown(tool_chips_html(msg["tools_called"]), unsafe_allow_html=True)

    # Show welcome + quick queries if chat is empty
    suggested = None
    if not st.session_state.messages:
        suggested = render_welcome()

    # Chat input
    user_input = st.chat_input("Ask about your studies, weak topics, upcoming tests…") or suggested

    if user_input:
        # Show user message
        with st.chat_message("user", avatar="🎓"):
            st.markdown(user_input)
        st.session_state.messages.append({"role": "user", "content": user_input})

        # Agent response
        with st.chat_message("assistant", avatar="🤖"):
            with st.status(" Thinking…", expanded=True) as status_box:
                st.write(" Calling Gemini and retrieving student data…")
                try:
                    # Build conversation history from past messages for multi-turn memory.
                    # We pair up (user_msg, assistant_msg) tuples from the session state
                    # so Gemini can understand follow-up questions like "tell me more"
                    # or "what about Science?" by referencing prior conversation context.
                    history: list[tuple[str, str]] = []
                    msgs = st.session_state.messages
                    for i in range(0, len(msgs) - 1, 2):
                        if (msgs[i]["role"] == "user"
                                and i + 1 < len(msgs)
                                and msgs[i + 1]["role"] == "assistant"):
                            history.append((msgs[i]["content"], msgs[i + 1]["content"]))

                    result = asyncio.run(
                        orchestrator.process_query(
                            student_id=student_id,
                            query=user_input,
                            conversation_history=history if history else None,
                        )
                    )
                    tools_used = result["tools_called"]
                    response_text = result["response"]

                    if tools_used:
                        tools_display = ", ".join(
                            TOOL_META.get(t, ("🔧", t))[1] for t in tools_used
                        )
                        st.write(f" Used tools: **{tools_display}**")

                    status_box.update(label="Done!", state="complete", expanded=False)
                except Exception as e:
                    status_box.update(label=" Error", state="error")
                    st.error(f"Agent error: {e}")
                    response_text = "Sorry, I encountered an error. Please try again."
                    tools_used = []

            # Render response
            st.markdown(response_text)

            # Tool chips
            if tools_used:
                st.markdown(tool_chips_html(tools_used), unsafe_allow_html=True)

        # Save to history
        st.session_state.messages.append({
            "role": "assistant",
            "content": response_text,
            "tools_called": tools_used,
        })

        # Quick follow-up suggestions (only after first response)
        st.markdown('<div class="suggest-label">💡 Follow-up suggestions:</div>', unsafe_allow_html=True)
        follow_ups = [q for q in SUGGESTED_QUERIES if q.lower() not in user_input.lower()][:3]
        fcols = st.columns(len(follow_ups))
        for i, q in enumerate(follow_ups):
            if fcols[i].button(q, key=f"followup_{hash(q)}_{len(st.session_state.messages)}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": q})
                st.rerun()


if __name__ == "__main__":
    main()
