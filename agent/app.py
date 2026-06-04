"""
Streamlit web UI for the U.S. Electricity Demand Forecasting Agent.

Run with:
    streamlit run agent/app.py

Requires ANTHROPIC_API_KEY set in the environment or in .streamlit/secrets.toml:
    ANTHROPIC_API_KEY = "sk-ant-..."
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

# ── resolve project root so imports work regardless of cwd ────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

# ── page config (must be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title="Electricity Demand Forecasting Agent",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Base: white bg + subtle blue dot-grid ── */
    .stApp {
        background-color: #f0f6ff;
        background-image: radial-gradient(rgba(99, 179, 237, 0.35) 1.5px, transparent 1.5px);
        background-size: 28px 28px;
        color: #1a202c;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 2px solid #bee3f8;
    }
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label {
        color: #1e3a5f !important;
    }

    /* ── Sidebar suggestion buttons ── */
    [data-testid="stSidebar"] .stButton > button {
        background-color: #ebf8ff;
        color: #1e40af;
        border: 1px solid #93c5fd;
        border-radius: 8px;
        font-size: 0.82rem;
        text-align: left;
        transition: all 0.15s;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background-color: #dbeafe;
        border-color: #3b82f6;
        transform: translateX(2px);
    }

    /* ── Chat message bubbles ── */
    [data-testid="stChatMessage"] {
        border-radius: 14px;
        margin-bottom: 10px;
        padding: 6px 10px;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background-color: #dbeafe;
        border: 1px solid #93c5fd;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        background-color: #ffffff;
        border: 1px solid #bfdbfe;
        box-shadow: 0 1px 4px rgba(59,130,246,0.08);
    }

    /* ── Metric cards ── */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #bfdbfe;
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 2px 8px rgba(59,130,246,0.10);
    }
    [data-testid="stMetricValue"] {
        color: #1d4ed8 !important;
        font-size: 1.45rem !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricLabel"] {
        color: #475569 !important;
        font-weight: 500 !important;
    }
    [data-testid="stMetricDelta"] { color: #15803d !important; }

    /* ── Content card (wraps chat area) ── */
    .main-card {
        background: rgba(255,255,255,0.92);
        border-radius: 16px;
        padding: 20px 28px;
        border: 1px solid #bfdbfe;
        box-shadow: 0 4px 24px rgba(59,130,246,0.08);
        margin-bottom: 16px;
    }

    /* ── Divider ── */
    hr { border-color: #bfdbfe; }

    /* ── Chat input box ── */
    [data-testid="stChatInput"] textarea {
        background-color: #ffffff !important;
        border: 1.5px solid #93c5fd !important;
        border-radius: 12px !important;
        color: #1a202c !important;
        box-shadow: 0 0 0 3px rgba(147,197,253,0.2) !important;
    }

    /* ── Alert boxes ── */
    [data-testid="stAlert"] { border-radius: 10px; }

    /* ── Spinner ── */
    .stSpinner > div { color: #2563eb; }

    /* ── Lightning pulse animation (hero elements) ── */
    @keyframes bolt-pulse {
        0%,100% { opacity: 0.75; filter: drop-shadow(0 0 4px #60a5fa); }
        50%      { opacity: 1.00; filter: drop-shadow(0 0 12px #3b82f6); }
    }
    @keyframes line-travel {
        0%   { stroke-dashoffset: 200; }
        100% { stroke-dashoffset: 0;   }
    }
    @keyframes node-blink {
        0%,100% { opacity: 0.4; }
        50%     { opacity: 1.0; }
    }
    .bolt-anim  { animation: bolt-pulse  2.4s ease-in-out infinite; }
    .line-anim  { animation: line-travel 3.0s linear infinite; }
    .node-anim  { animation: node-blink  1.8s ease-in-out infinite; }

    /* ── Hide Streamlit branding ── */
    #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── load agent (cached — only runs once per session) ───────────────────────────
@st.cache_resource(show_spinner="Loading forecast data and Prophet model...")
def load_agent(api_key: str):
    from agent.forecasting_agent import build_agent, DF, PROPHET_MODEL, HISTORY_START, HISTORY_END, FORECAST_END
    agent = build_agent(api_key)
    meta  = {
        "rows":           len(DF),
        "history_start":  HISTORY_START.date(),
        "history_end":    HISTORY_END.date(),
        "forecast_end":   FORECAST_END.date(),
        "model_loaded":   PROPHET_MODEL is not None,
    }
    return agent, meta, DF


@st.cache_resource(show_spinner=False)
def load_data_only():
    """Load DF without building the LLM agent — used for sidebar stats."""
    from agent.forecasting_agent import DF, HISTORY_START, HISTORY_END, FORECAST_END
    return DF, HISTORY_START, HISTORY_END, FORECAST_END


# ── API key resolution ─────────────────────────────────────────────────────────
def get_api_key() -> str:
    # Priority: st.secrets > environment variable > sidebar input
    if "ANTHROPIC_API_KEY" in st.secrets:
        return st.secrets["ANTHROPIC_API_KEY"]
    env_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if env_key:
        return env_key
    return ""


# ── sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ Demand Forecasting")
    st.markdown("---")

    # API key input (only shown if not already set)
    api_key = get_api_key()
    if not api_key:
        st.markdown("### 🔑 API Key")
        api_key = st.text_input(
            "Anthropic API Key",
            type="password",
            placeholder="sk-ant-...",
            help="Get a free key at console.anthropic.com",
        )
        if api_key:
            st.success("Key set for this session.")
    else:
        st.success("API key loaded from environment.")

    st.markdown("---")

    # Dataset stats
    st.markdown("### 📊 Dataset")
    try:
        df_sidebar, h_start, h_end, fc_end = load_data_only()
        actual_rows = df_sidebar["y_actual"].notna().sum()
        st.metric("Historical rows",  f"{actual_rows:,}")
        st.metric("Forecast through", str(fc_end.date()))
        st.metric("Data source",      "EIA US48")
        st.markdown(f"**Range:** {h_start.date()} → {h_end.date()}")
    except Exception:
        st.info("Load the app with an API key to see stats.")

    st.markdown("---")

    # Model info
    st.markdown("### 🤖 Model")
    st.markdown("""
| Param | Value |
|---|---|
| Framework | Prophet |
| Mode | Multiplicative |
| Changepoint | 0.05 |
| Horizon | 730 days |
| LLM | Claude Sonnet |
""")

    st.markdown("---")

    # Florida context card
    st.markdown("---")
    st.markdown("### 🌴 Florida State Context")
    st.markdown("""
**Region:** FRCC (Florida grid)
**Rank:** 3rd highest U.S. electricity consumer
**Peak season:** Summer only (Jun–Sep AC load)
**Avg daily demand:** ~2,030 GWh statewide
**Major utility (Tampa):** Tampa Electric (TECO)
**USF campus use:** ~200–220 GWh/year
""")

    # Suggested queries
    st.markdown("### 💡 Example Questions")
    SUGGESTIONS = [
        "What will demand be in August 2025?",
        "When is peak demand this summer?",
        "How much has demand grown since 2019?",
        "What was the lowest demand in 2020?",
        "Compare summer 2024 vs 2023.",
        "Tell me about Florida's electricity demand.",
    ]
    for q in SUGGESTIONS:
        if st.button(q, key=f"sug_{q}", use_container_width=True):
            st.session_state["pending_question"] = q

    st.markdown("---")
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state["messages"] = []
        st.session_state["lc_history"] = []
        st.rerun()


# ── main panel ─────────────────────────────────────────────────────────────────
st.markdown("""
<div style="
    background: linear-gradient(120deg, #0f2657 0%, #1a4480 40%, #1e6091 70%, #0e7490 100%);
    border-radius: 18px;
    padding: 0;
    margin-bottom: 24px;
    overflow: hidden;
    box-shadow: 0 8px 32px rgba(15,38,87,0.28);
    position: relative;
">
<!-- ── Electricity SVG illustration ── -->
<svg viewBox="0 0 900 160" xmlns="http://www.w3.org/2000/svg"
     style="display:block;width:100%;height:auto;">

  <!-- Sky-gradient backdrop -->
  <defs>
    <linearGradient id="sky" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%"   stop-color="#0f2657"/>
      <stop offset="45%"  stop-color="#1a4480"/>
      <stop offset="75%"  stop-color="#1e6091"/>
      <stop offset="100%" stop-color="#0e7490"/>
    </linearGradient>
    <radialGradient id="glow1" cx="50%" cy="50%" r="50%">
      <stop offset="0%"   stop-color="#93c5fd" stop-opacity="0.55"/>
      <stop offset="100%" stop-color="#93c5fd" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="glow2" cx="50%" cy="50%" r="50%">
      <stop offset="0%"   stop-color="#67e8f9" stop-opacity="0.4"/>
      <stop offset="100%" stop-color="#67e8f9" stop-opacity="0"/>
    </radialGradient>
    <filter id="blur-sm">
      <feGaussianBlur stdDeviation="2.5"/>
    </filter>
    <filter id="blur-lg">
      <feGaussianBlur stdDeviation="6"/>
    </filter>
  </defs>

  <!-- Base fill -->
  <rect width="900" height="160" fill="url(#sky)"/>

  <!-- Soft glow halos behind towers -->
  <ellipse cx="200" cy="90" rx="90" ry="60" fill="url(#glow1)" filter="url(#blur-lg)"/>
  <ellipse cx="700" cy="90" rx="90" ry="60" fill="url(#glow2)" filter="url(#blur-lg)"/>

  <!-- ── Transmission towers (left) ── -->
  <!-- Tower L1 -->
  <g opacity="0.92">
    <line x1="120" y1="145" x2="120" y2="55"  stroke="#93c5fd" stroke-width="2.2"/>
    <line x1="104" y1="88"  x2="136" y2="88"  stroke="#93c5fd" stroke-width="2.0"/>
    <line x1="108" y1="70"  x2="132" y2="70"  stroke="#93c5fd" stroke-width="1.6"/>
    <line x1="120" y1="55"  x2="104" y2="88"  stroke="#93c5fd" stroke-width="1.4"/>
    <line x1="120" y1="55"  x2="136" y2="88"  stroke="#93c5fd" stroke-width="1.4"/>
    <circle cx="104" cy="88" r="3.5" fill="#bfdbfe"/>
    <circle cx="136" cy="88" r="3.5" fill="#bfdbfe"/>
    <circle cx="108" cy="70" r="2.5" fill="#e0f2fe"/>
    <circle cx="132" cy="70" r="2.5" fill="#e0f2fe"/>
  </g>
  <!-- Tower L2 -->
  <g opacity="0.80">
    <line x1="55"  y1="155" x2="55"  y2="72"  stroke="#7dd3fc" stroke-width="1.8"/>
    <line x1="42"  y1="102" x2="68"  y2="102" stroke="#7dd3fc" stroke-width="1.6"/>
    <line x1="45"  y1="87"  x2="65"  y2="87"  stroke="#7dd3fc" stroke-width="1.3"/>
    <line x1="55"  y1="72"  x2="42"  y2="102" stroke="#7dd3fc" stroke-width="1.2"/>
    <line x1="55"  y1="72"  x2="68"  y2="102" stroke="#7dd3fc" stroke-width="1.2"/>
    <circle cx="42"  cy="102" r="2.8" fill="#bae6fd"/>
    <circle cx="68"  cy="102" r="2.8" fill="#bae6fd"/>
  </g>

  <!-- ── Transmission towers (right) ── -->
  <!-- Tower R1 -->
  <g opacity="0.92">
    <line x1="780" y1="145" x2="780" y2="55"  stroke="#67e8f9" stroke-width="2.2"/>
    <line x1="764" y1="88"  x2="796" y2="88"  stroke="#67e8f9" stroke-width="2.0"/>
    <line x1="768" y1="70"  x2="792" y2="70"  stroke="#67e8f9" stroke-width="1.6"/>
    <line x1="780" y1="55"  x2="764" y2="88"  stroke="#67e8f9" stroke-width="1.4"/>
    <line x1="780" y1="55"  x2="796" y2="88"  stroke="#67e8f9" stroke-width="1.4"/>
    <circle cx="764" cy="88" r="3.5" fill="#a5f3fc"/>
    <circle cx="796" cy="88" r="3.5" fill="#a5f3fc"/>
    <circle cx="768" cy="70" r="2.5" fill="#cffafe"/>
    <circle cx="792" cy="70" r="2.5" fill="#cffafe"/>
  </g>
  <!-- Tower R2 -->
  <g opacity="0.80">
    <line x1="845" y1="155" x2="845" y2="72"  stroke="#22d3ee" stroke-width="1.8"/>
    <line x1="832" y1="102" x2="858" y2="102" stroke="#22d3ee" stroke-width="1.6"/>
    <line x1="835" y1="87"  x2="855" y2="87"  stroke="#22d3ee" stroke-width="1.3"/>
    <line x1="845" y1="72"  x2="832" y2="102" stroke="#22d3ee" stroke-width="1.2"/>
    <line x1="845" y1="72"  x2="858" y2="102" stroke="#22d3ee" stroke-width="1.2"/>
    <circle cx="832" cy="102" r="2.8" fill="#a5f3fc"/>
    <circle cx="858" cy="102" r="2.8" fill="#a5f3fc"/>
  </g>

  <!-- ── Power lines (catenary curves) ── -->
  <!-- Top wires L→R -->
  <path d="M104,88 Q450,130 796,88"  fill="none" stroke="#bfdbfe" stroke-width="1.3" stroke-dasharray="6 3" opacity="0.7" class="line-anim"/>
  <path d="M136,88 Q450,125 764,88"  fill="none" stroke="#bfdbfe" stroke-width="1.3" stroke-dasharray="6 3" opacity="0.6"/>
  <path d="M108,70 Q450,115 792,70"  fill="none" stroke="#e0f2fe" stroke-width="1.0" opacity="0.5"/>
  <path d="M132,70 Q450,112 768,70"  fill="none" stroke="#e0f2fe" stroke-width="1.0" opacity="0.5"/>
  <!-- Lower wires from small towers -->
  <path d="M42,102 Q450,145 858,102" fill="none" stroke="#7dd3fc" stroke-width="1.1" stroke-dasharray="5 4" opacity="0.55"/>
  <path d="M68,102 Q450,140 832,102" fill="none" stroke="#7dd3fc" stroke-width="1.1" opacity="0.45"/>

  <!-- ── Central glow burst ── -->
  <circle cx="450" cy="80" r="48" fill="url(#glow1)" filter="url(#blur-lg)"/>

  <!-- ── Central large lightning bolt ── -->
  <g class="bolt-anim">
    <path d="M460 18 L436 74 L452 74 L428 138 L484 62 L466 62 Z"
          fill="#facc15" opacity="0.95"
          filter="url(#blur-sm)"/>
    <path d="M460 18 L436 74 L452 74 L428 138 L484 62 L466 62 Z"
          fill="#ffffff" opacity="0.75"/>
  </g>

  <!-- ── Small side lightning bolts ── -->
  <g class="bolt-anim" style="animation-delay:0.6s">
    <path d="M230 35 L222 56 L229 56 L218 78 L242 52 L233 52 Z"
          fill="#fde68a" opacity="0.80" filter="url(#blur-sm)"/>
    <path d="M230 35 L222 56 L229 56 L218 78 L242 52 L233 52 Z"
          fill="#fff" opacity="0.60"/>
  </g>
  <g class="bolt-anim" style="animation-delay:1.2s">
    <path d="M670 35 L662 56 L669 56 L658 78 L682 52 L673 52 Z"
          fill="#fde68a" opacity="0.80" filter="url(#blur-sm)"/>
    <path d="M670 35 L662 56 L669 56 L658 78 L682 52 L673 52 Z"
          fill="#fff" opacity="0.60"/>
  </g>

  <!-- ── Animated travelling nodes on main wire ── -->
  <circle r="4" fill="#facc15" opacity="0.9" class="node-anim">
    <animateMotion dur="4s" repeatCount="indefinite">
      <mpath href="#wire1"/>
    </animateMotion>
  </circle>
  <circle r="3" fill="#67e8f9" opacity="0.85" class="node-anim" style="animation-delay:2s">
    <animateMotion dur="4s" begin="2s" repeatCount="indefinite">
      <mpath href="#wire1"/>
    </animateMotion>
  </circle>
  <path id="wire1" d="M104,88 Q450,130 796,88" fill="none"/>

</svg>

<!-- ── Title text overlay ── -->
<div style="
    position: absolute;
    top: 50%; left: 50%;
    transform: translate(-50%, -50%);
    text-align: center;
    pointer-events: none;
">
  <div style="
      font-size: 1.85rem;
      font-weight: 800;
      color: #ffffff;
      text-shadow: 0 2px 16px rgba(0,0,0,0.55);
      letter-spacing: 0.5px;
      line-height: 1.2;
  ">⚡ U.S. Electricity Demand Forecasting Agent</div>
  <div style="
      font-size: 0.9rem;
      color: #bae6fd;
      margin-top: 6px;
      letter-spacing: 1px;
  ">Powered by Prophet · Claude Sonnet · EIA data 2019 – 2025</div>
</div>
</div>
""", unsafe_allow_html=True)

# Model performance strip
col1, col2, col3, col4 = st.columns(4)
col1.metric("MAE",  "20,140 MWh",  "4.36% of mean")
col2.metric("RMSE", "26,907 MWh",  "5.83% of mean")
col3.metric("MAPE", "4.11%",       "2024 holdout")
col4.metric("2025 Peak", "Jul 23", "564,294 MWh")

st.markdown("---")

# ── session state init ─────────────────────────────────────────────────────────
if "messages"   not in st.session_state: st.session_state["messages"]   = []
if "lc_history" not in st.session_state: st.session_state["lc_history"] = []

# ── render conversation history ────────────────────────────────────────────────
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "⚡"):
        st.markdown(msg["content"])

# ── handle input (chat input or sidebar suggestion button) ─────────────────────
pending = st.session_state.pop("pending_question", None)
user_input = st.chat_input("Ask about electricity demand…") or pending

if user_input:
    if not api_key:
        st.warning("Please enter your Anthropic API key in the sidebar to start chatting.")
        st.stop()

    # Show user message immediately
    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_input)

    # Build / retrieve agent
    with st.spinner("Thinking…"):
        try:
            agent, meta, _ = load_agent(api_key)

            lc_history = st.session_state["lc_history"] + [HumanMessage(content=user_input)]
            response   = agent.invoke({"messages": lc_history})

            ai_msgs = [m for m in response["messages"] if isinstance(m, AIMessage)]
            answer  = ai_msgs[-1].content if ai_msgs else "I couldn't generate a response. Please try again."

            # Persist updated LangChain history (last 20 messages for context window)
            st.session_state["lc_history"] = response["messages"][-20:]

        except Exception as e:
            answer = f"⚠️ Error: {e}"

    # Show and store agent response
    st.session_state["messages"].append({"role": "assistant", "content": answer})
    with st.chat_message("assistant", avatar="⚡"):
        st.markdown(answer)

# ── empty state prompt ─────────────────────────────────────────────────────────
if not st.session_state["messages"]:
    st.info(
        "👋 Ask me anything about U.S. electricity demand — historical patterns, "
        "2025 forecasts, seasonal peaks, or year-over-year growth. "
        "Try one of the example questions in the sidebar to get started."
    )
