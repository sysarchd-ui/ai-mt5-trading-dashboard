"""
AI Bot Trading — 24/7 Live Holographic Dashboard
Step 4 of 4 | Sapphire-Cyan & Gold Holographic Theme + Neural Brain Sphere Visualizer
Project: ai-mt5-trading
"""

import time
from datetime import datetime, timezone
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from strategy_creator import ensure_authenticated, render_strategy_creator, sign_out_user

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
FIREBASE_DB_URL = "https://ai-mt5-trading-default-rtdb.asia-southeast1.firebasedatabase.app"
FIREBASE_BASE = FIREBASE_DB_URL.rstrip("/")

st.set_page_config(
    page_title="AI Bot Trading | Live Neural Terminal",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==============================================================================
# 2. DATA FETCHER
# ==============================================================================
def fb_get(path: str) -> dict:
    """Fetches a fresh JSON node from the cloud database (cache-busted)."""
    url = f"{FIREBASE_BASE}/{path.lstrip('/')}.json?_={int(time.time() * 1000)}"
    try:
        resp = requests.get(url, timeout=6, headers={"Cache-Control": "no-cache"})
        if resp.status_code == 200 and resp.text and resp.text != "null":
            data = resp.json()
            return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}

def sync_age_seconds(updated_utc: str) -> int:
    """Returns seconds since last MT5 sync (large number if missing/unparseable)."""
    if not updated_utc or updated_utc == "--":
        return 999999
    for fmt in ("%Y.%m.%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            dt = datetime.strptime(updated_utc.strip(), fmt).replace(tzinfo=timezone.utc)
            return max(0, int((datetime.now(timezone.utc) - dt).total_seconds()))
        except Exception:
            pass
    return 999999


STRATEGY_META = {
    "LONDON_BREAKOUT": (
        "London Asian-Range Breakout (M15)",
        "Selected for Metals/breakout pairs when Asian range expands cleanly into the London/NY overlap with H1 EMA50 + ADX > 20 confirmation.",
    ),
    "SMC_FVG": (
        "SMC Liquidity Sweep + FVG (M15)",
        "Selected for Forex pairs to capture institutional stop-hunts followed by Fair Value Gap displacement in the H1 EMA50 trend direction.",
    ),
}


# ==============================================================================
# 3. THEME STATE & HOLOGRAPHIC SAPPHIRE / GOLD PALETTE
# ==============================================================================
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True
if "active_page" not in st.session_state:
    st.session_state.active_page = "📡 Live Terminal"

with st.sidebar:
    st.markdown("## ⚡ Control Center")
    _signed_in = st.session_state.get("auth_user")
    if _signed_in:
        _sb_choice = st.radio(
            "Navigation",
            ["📡 Live Terminal", "🛠️ Strategy Creator"],
            index=0 if st.session_state.active_page == "📡 Live Terminal" else 1,
            label_visibility="collapsed",
        )
        if _sb_choice != st.session_state.active_page:
            st.session_state.active_page = _sb_choice
            st.rerun()
        st.caption(f"👤 {_signed_in.get('email', '')}")
        if st.button("Sign Out", use_container_width=True, key="sb_sign_out"):
            sign_out_user()
        st.divider()
    dark_mode = st.toggle("🌙 Dark Mode", value=st.session_state.dark_mode)
    st.session_state.dark_mode = dark_mode
    auto_refresh = st.toggle("🔄 Live Auto-Refresh (2s)", value=True)

    st.divider()
    st.markdown("**Active System**")
    st.caption(
        "• **Core:** Autonomous AI Engine\n"
        "• **Sync:** Real-Time Cloud Bridge\n"
        "• **Executor:** Universal MT5 EA\n"
        "• **Risk Profile:** BE 1:1 + 1R Trail"
    )

if dark_mode:
    T = {
        "bg": "#030a18",
        "bg_grad": "radial-gradient(circle at 50% 18%, #0c2754 0%, #051129 48%, #020712 100%)",
        "card": "rgba(8, 24, 54, 0.72)",
        "card_solid": "#071633",
        "card_alt": "rgba(12, 34, 74, 0.85)",
        "border": "rgba(56, 189, 248, 0.30)",
        "border_gold": "rgba(251, 191, 36, 0.42)",
        "text": "#f0f7ff",
        "muted": "#8fb3d9",
        "cyan": "#00d4ff",
        "cyan_soft": "rgba(0, 212, 255, 0.25)",
        "gold": "#fbbf24",
        "gold_soft": "rgba(251, 191, 36, 0.28)",
        "green": "#22d3ee",
        "profit": "#34d399",
        "red": "#fb7185",
        "svg_bg": "radial-gradient(circle at 50% 58%, #0c2b5e 0%, #05132e 55%, #020917 100%)",
        "ticker_bg": "linear-gradient(90deg, rgba(0,212,255,0.12), rgba(14,165,233,0.18), rgba(251,191,36,0.12))",
    }
else:
    T = {
        "bg": "#e8f2fc",
        "bg_grad": "radial-gradient(circle at 50% 15%, #dbeafe 0%, #edf4fc 55%, #f8fafc 100%)",
        "card": "rgba(255, 255, 255, 0.82)",
        "card_solid": "#ffffff",
        "card_alt": "rgba(241, 247, 255, 0.95)",
        "border": "rgba(2, 132, 199, 0.28)",
        "border_gold": "rgba(217, 119, 6, 0.38)",
        "text": "#0b1e3b",
        "muted": "#47668a",
        "cyan": "#0284c7",
        "cyan_soft": "rgba(2, 132, 199, 0.18)",
        "gold": "#d97706",
        "gold_soft": "rgba(217, 119, 6, 0.20)",
        "green": "#0ea5e9",
        "profit": "#059669",
        "red": "#e11d48",
        "svg_bg": "radial-gradient(circle at 50% 58%, #0f346e 0%, #071d42 60%, #041129 100%)",
        "ticker_bg": "linear-gradient(90deg, rgba(2,132,199,0.10), rgba(56,189,248,0.16), rgba(217,119,6,0.10))",
    }

st.markdown(
    f"""
    <style>
    .stApp {{
        background: {T['bg_grad']};
        color: {T['text']};
    }}
    header[data-testid="stHeader"] {{
        background: transparent !important;
        height: 2.5rem !important;
    }}
    [data-testid="stToolbarActions"],
    [data-testid="stStatusWidget"],
    [data-testid="stDecoration"],
    #MainMenu,
    footer,
    .stAppDeployButton,
    [data-testid="manage-app-button"],
    [data-testid="stAppDeployButton"],
    button[title="Manage app"],
    button[aria-label="Manage app"] {{
        display: none !important;
        visibility: hidden !important;
    }}
    button[data-testid="stExpandSidebarButton"],
    button[data-testid="baseButton-headerNoPadding"] {{
        color: {T['cyan']} !important;
        background: {T['card']} !important;
        border: 1px solid {T['border']} !important;
        border-radius: 10px !important;
    }}
    .block-container {{
        padding-top: 1.6rem !important;
    }}
    div[data-testid="stHorizontalBlock"]:first-of-type > div:nth-child(2) {{
        display: flex;
        justify-content: flex-end;
        align-items: center;
    }}
    section[data-testid="stSidebar"] {{
        background: {T['card_solid']};
        border-right: 1px solid {T['border']};
    }}
    section[data-testid="stSidebar"] * {{
        color: {T['text']} !important;
    }}

    /* === HIGH-CONTRAST GLOBAL WIDGET THEME (DARK & LIGHT SAFE) === */
    .stApp, .stApp p, .stApp span, .stApp label, .stApp li,
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] * {{
        color: {T['text']};
    }}
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] * {{
        color: {T['muted']} !important;
    }}

    /* Secondary / Default Buttons (fixes white-on-white!) */
    button[kind="secondary"],
    button[data-testid="baseButton-secondary"],
    [data-testid="stFormSubmitButton"] button[kind="secondary"],
    [data-testid="stDownloadButton"] button {{
        background: {('#10233f' if dark_mode else '#ffffff')} !important;
        color: {('#f1f5f9' if dark_mode else '#0f172a')} !important;
        border: 1px solid {('#38bdf8' if dark_mode else '#94a3b8')} !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }}
    button[kind="secondary"] *,
    button[data-testid="baseButton-secondary"] *,
    [data-testid="stDownloadButton"] button * {{
        color: {('#f1f5f9' if dark_mode else '#0f172a')} !important;
    }}
    button[kind="secondary"]:hover,
    button[data-testid="baseButton-secondary"]:hover,
    [data-testid="stDownloadButton"] button:hover {{
        background: {('#19355c' if dark_mode else '#e0f2fe')} !important;
        border-color: {('#00d4ff' if dark_mode else '#0284c7')} !important;
    }}

    /* Primary Buttons */
    button[kind="primary"],
    button[data-testid="baseButton-primary"],
    [data-testid="stFormSubmitButton"] button[kind="primary"] {{
        background: {('linear-gradient(135deg, #0284c7, #0ea5e9)' if dark_mode else '#0284c7')} !important;
        color: #ffffff !important;
        border: 1px solid {('#38bdf8' if dark_mode else '#0369a1')} !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
    }}
    button[kind="primary"] *,
    button[data-testid="baseButton-primary"] *,
    [data-testid="stFormSubmitButton"] button[kind="primary"] * {{
        color: #ffffff !important;
    }}
    button[kind="primary"]:hover,
    button[data-testid="baseButton-primary"]:hover {{
        background: {('linear-gradient(135deg, #0369a1, #0284c7)' if dark_mode else '#0369a1')} !important;
    }}

    /* Tabs */
    [data-testid="stTabs"] [role="tablist"] {{
        border-bottom: 1px solid {('#1e3a5f' if dark_mode else '#cbd5e1')} !important;
    }}
    [data-testid="stTabs"] button[role="tab"] {{
        color: {('#94a3b8' if dark_mode else '#475569')} !important;
        font-weight: 600 !important;
    }}
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
        color: {('#38bdf8' if dark_mode else '#0284c7')} !important;
        border-bottom-color: {('#38bdf8' if dark_mode else '#0284c7')} !important;
    }}
    [data-testid="stTabs"] button[role="tab"] p {{
        color: inherit !important;
    }}

    /* Expanders (fixes white header strip!) */
    [data-testid="stExpander"] {{
        background: {('#0a192f' if dark_mode else '#ffffff')} !important;
        border: 1px solid {('#1e3a5f' if dark_mode else '#cbd5e1')} !important;
        border-radius: 12px !important;
        overflow: hidden;
    }}
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary:hover {{
        background: {('#10233f' if dark_mode else '#f1f5f9')} !important;
        color: {('#f1f5f9' if dark_mode else '#0f172a')} !important;
        padding: 10px 14px !important;
    }}
    [data-testid="stExpander"] summary *,
    [data-testid="stExpander"] details > div * {{
        color: {('#f1f5f9' if dark_mode else '#0f172a')} !important;
    }}

    /* Chat Messages & Chat Input */
    [data-testid="stChatMessage"] {{
        background: {('#0f2342' if dark_mode else '#f1f5f9')} !important;
        border: 1px solid {('#1e3a5f' if dark_mode else '#cbd5e1')} !important;
        border-radius: 12px !important;
        padding: 10px 14px !important;
        margin-bottom: 8px !important;
    }}
    [data-testid="stChatMessage"] * {{
        color: {('#f1f5f9' if dark_mode else '#0f172a')} !important;
    }}
    [data-testid="stChatInput"],
    [data-testid="stChatInput"] > div {{
        background: {('#0f2342' if dark_mode else '#ffffff')} !important;
        border-color: {('#38bdf8' if dark_mode else '#94a3b8')} !important;
        border-radius: 12px !important;
    }}
    [data-testid="stChatInput"] textarea {{
        color: {('#f1f5f9' if dark_mode else '#0f172a')} !important;
        caret-color: {('#38bdf8' if dark_mode else '#0284c7')} !important;
        background: transparent !important;
    }}
    [data-testid="stChatInput"] textarea::placeholder {{
        color: {('#94a3b8' if dark_mode else '#64748b')} !important;
    }}
    [data-testid="stChatInputSubmitButton"] {{
        background: {('#0284c7' if dark_mode else '#0284c7')} !important;
        color: #ffffff !important;
        border-radius: 8px !important;
    }}

    /* Inputs, Number Inputs, Textareas, Selectboxes */
    input[type="text"],
    input[type="password"],
    input[type="number"],
    textarea,
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"] {{
        background: {('#0f2342' if dark_mode else '#ffffff')} !important;
        color: {('#f1f5f9' if dark_mode else '#0f172a')} !important;
        border-color: {('#2a4b7c' if dark_mode else '#cbd5e1')} !important;
    }}
    div[data-baseweb="select"] * {{
        color: {('#f1f5f9' if dark_mode else '#0f172a')} !important;
    }}
    ul[role="listbox"],
    ul[role="listbox"] li {{
        background: {('#0f2342' if dark_mode else '#ffffff')} !important;
        color: {('#f1f5f9' if dark_mode else '#0f172a')} !important;
    }}
    ul[role="listbox"] li:hover {{
        background: {('#1e3a5f' if dark_mode else '#e0f2fe')} !important;
    }}
    [data-testid="stNumberInput"] button {{
        background: {('#163156' if dark_mode else '#f1f5f9')} !important;
        color: {('#f1f5f9' if dark_mode else '#0f172a')} !important;
        border-color: {('#2a4b7c' if dark_mode else '#cbd5e1')} !important;
    }}
    [data-testid="stForm"] {{
        background: {('#0a192f' if dark_mode else '#ffffff')} !important;
        border: 1px solid {('#1e3a5f' if dark_mode else '#cbd5e1')} !important;
        border-radius: 14px !important;
        padding: 16px !important;
    }}
    [data-testid="stMetric"] label,
    [data-testid="stMetric"] [data-testid="stMetricValue"] {{
        color: {('#f1f5f9' if dark_mode else '#0f172a')} !important;
    }}
    /* Inline code & pre blocks */
    code {{
        background: {('#163156' if dark_mode else '#e2e8f0')} !important;
        color: {('#7dd3fc' if dark_mode else '#0f172a')} !important;
        border-radius: 5px !important;
    }}
    /* Sidebar input / button polish */
    section[data-testid="stSidebar"] button[kind="secondary"] {{
        background: {('#10233f' if dark_mode else '#ffffff')} !important;
        color: {('#f1f5f9' if dark_mode else '#0f172a')} !important;
        border: 1px solid {('#38bdf8' if dark_mode else '#94a3b8')} !important;
    }}
    @keyframes pulseBeacon {{
        0%, 100% {{ transform: scale(1); box-shadow: 0 0 0 0 {T['cyan_soft']}; }}
        50% {{ transform: scale(1.22); box-shadow: 0 0 0 9px rgba(0,212,255,0); }}
    }}
    @keyframes tickerScroll {{
        0% {{ transform: translateX(0%); }}
        100% {{ transform: translateX(-50%); }}
    }}
    @keyframes shimmerBar {{
        0% {{ background-position: 0% 50%; }}
        50% {{ background-position: 100% 50%; }}
        100% {{ background-position: 0% 50%; }}
    }}
    .live-dot {{
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: {T['cyan']};
        margin-right: 6px;
        animation: pulseBeacon 1.8s infinite;
    }}
    .ticker-wrap {{
        width: 100%;
        overflow: hidden;
        background: {T['ticker_bg']};
        border: 1px solid {T['border']};
        border-radius: 999px;
        padding: 8px 0;
        margin-bottom: 16px;
        white-space: nowrap;
        backdrop-filter: blur(10px);
    }}
    .ticker-track {{
        display: inline-block;
        animation: tickerScroll 28s linear infinite;
        font-size: 0.85rem;
        font-weight: 600;
        color: {T['text']};
    }}
    .ticker-wrap:hover .ticker-track {{
        animation-play-state: paused;
    }}
    .kpi-card {{
        position: relative;
        background: {T['card']};
        backdrop-filter: blur(14px);
        border: 1px solid {T['border']};
        border-radius: 18px;
        padding: 16px 18px;
        margin-bottom: 12px;
        overflow: hidden;
        transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        box-shadow: 0 8px 24px rgba(0, 12, 36, 0.22);
    }}
    .kpi-card:hover {{
        transform: translateY(-3px);
        border-color: {T['cyan']};
        box-shadow: 0 12px 28px {T['cyan_soft']};
    }}
    .kpi-bar {{
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background-size: 200% 200%;
        animation: shimmerBar 4s ease infinite;
    }}
    .kpi-label {{
        font-size: 0.73rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: {T['muted']};
        margin-bottom: 6px;
    }}
    .kpi-value {{
        font-size: 1.55rem;
        font-weight: 800;
        color: {T['text']};
        line-height: 1.15;
    }}
    .kpi-sub {{
        font-size: 0.79rem;
        color: {T['muted']};
        margin-top: 6px;
    }}
    .prog-bg {{
        width: 100%;
        height: 6px;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.18);
        margin-top: 8px;
        overflow: hidden;
    }}
    .prog-fill {{
        height: 100%;
        border-radius: 999px;
        transition: width 0.6s ease;
    }}
    .pair-card {{
        background: {T['card']};
        backdrop-filter: blur(14px);
        border: 1px solid {T['border']};
        border-radius: 16px;
        padding: 16px 18px;
        margin-bottom: 10px;
        box-shadow: 0 8px 22px rgba(0, 12, 36, 0.18);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }}
    .pair-card:hover {{
        transform: translateY(-2px);
        border-color: {T['gold']};
    }}
    .badge {{
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 800;
        letter-spacing: 0.05em;
        color: #ffffff;
    }}
    .section-title {{
        font-size: 1.12rem;
        font-weight: 800;
        color: {T['text']};
        margin: 16px 0 10px 0;
        letter-spacing: 0.02em;
    }}
    .trade-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: {T['card']};
        backdrop-filter: blur(12px);
        border: 1px solid {T['border']};
        border-radius: 14px;
        padding: 11px 15px;
        margin-bottom: 8px;
        font-size: 0.86rem;
    }}
    .ai-reason-box {{
        background: {T['card']};
        backdrop-filter: blur(12px);
        border: 1px solid {T['border']};
        border-left: 4px solid {T['cyan']};
        border-radius: 14px;
        padding: 13px 16px;
        margin-bottom: 14px;
        font-size: 0.92rem;
        color: {T['text']};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 4. HOLOGRAPHIC NEURAL "AI BRAIN & SIGNAL BUBBLES" VISUALIZER
# ==============================================================================
def render_ai_brain_visualizer(brain_state: dict, signal_data: dict, theme: dict) -> str:
    active = str(brain_state.get("active_stage", "standby")).lower()
    completed = [str(s).lower() for s in (brain_state.get("completed_stages") or [])]
    status_msg = str(brain_state.get("status_message", "Waiting for AI Scanner..."))
    stats = brain_state.get("stats") or {}
    regime = str(signal_data.get("market_regime", "WAITING"))
    updated = str(brain_state.get("updated_utc", "--"))

    cx, cy = 460, 215
    stages = [
        {"id": "scanner",    "label": "Market Scanner", "x": 150, "y": 275, "icon": "radar"},
        {"id": "volatility", "label": "Volatility",     "x": 185, "y": 165, "icon": "wave"},
        {"id": "news",       "label": "News Guard",     "x": 310, "y": 78,  "icon": "news"},
        {"id": "selector",   "label": "Pair Selector",  "x": 610, "y": 78,  "icon": "target"},
        {"id": "risk",       "label": "Risk Engine",    "x": 735, "y": 165, "icon": "shield"},
        {"id": "executor",   "label": "MT5 Executor",   "x": 770, "y": 275, "icon": "chart"},
    ]

    def icon_svg(kind: str, x: int, y: int, col: str) -> str:
        if kind == "radar":
            return (
                f'<circle cx="{x}" cy="{y}" r="14" fill="none" stroke="{col}" stroke-width="1.8"/>'
                f'<circle cx="{x}" cy="{y}" r="7" fill="none" stroke="{col}" stroke-width="1.4" stroke-opacity="0.7"/>'
                f'<line x1="{x}" y1="{y}" x2="{x+10}" y2="{y-10}" stroke="{col}" stroke-width="2" stroke-linecap="round"/>'
            )
        if kind == "wave":
            return (
                f'<path d="M {x-15} {y+2} L {x-8} {y+2} L {x-3} {y-11} L {x+3} {y+11} L {x+8} {y-4} L {x+15} {y-4}" '
                f'fill="none" stroke="{col}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
            )
        if kind == "news":
            return (
                f'<rect x="{x-13}" y="{y-11}" width="26" height="22" rx="4" fill="none" stroke="{col}" stroke-width="1.8"/>'
                f'<line x1="{x-8}" y1="{y-4}" x2="{x+8}" y2="{y-4}" stroke="{col}" stroke-width="1.8"/>'
                f'<line x1="{x-8}" y1="{y+2}" x2="{x+8}" y2="{y+2}" stroke="{col}" stroke-width="1.8"/>'
                f'<line x1="{x-8}" y1="{y+7}" x2="{x+2}" y2="{y+7}" stroke="{col}" stroke-width="1.8"/>'
            )
        if kind == "target":
            return (
                f'<circle cx="{x}" cy="{y}" r="13" fill="none" stroke="{col}" stroke-width="1.8"/>'
                f'<circle cx="{x}" cy="{y}" r="5" fill="{col}"/>'
                f'<line x1="{x}" y1="{y-17}" x2="{x}" y2="{y-10}" stroke="{col}" stroke-width="1.8"/>'
                f'<line x1="{x}" y1="{y+10}" x2="{x}" y2="{y+17}" stroke="{col}" stroke-width="1.8"/>'
                f'<line x1="{x-17}" y1="{y}" x2="{x-10}" y2="{y}" stroke="{col}" stroke-width="1.8"/>'
                f'<line x1="{x+10}" y1="{y}" x2="{x+17}" y2="{y}" stroke="{col}" stroke-width="1.8"/>'
            )
        if kind == "shield":
            return (
                f'<path d="M {x} {y-15} L {x+13} {y-9} V {y+1} C {x+13} {y+9} {x} {y+15} {x} {y+15} '
                f'C {x} {y+15} {x-13} {y+9} {x-13} {y+1} V {y-9} Z" fill="none" stroke="{col}" stroke-width="1.8"/>'
                f'<path d="M {x-5} {y} L {x-1} {y+4} L {x+6} {y-4}" fill="none" stroke="{col}" stroke-width="1.8" stroke-linecap="round"/>'
            )
        return (
            f'<rect x="{x-14}" y="{y-11}" width="28" height="22" rx="3" fill="none" stroke="{col}" stroke-width="1.8"/>'
            f'<path d="M {x-9} {y+5} L {x-2} {y-2} L {x+3} {y+2} L {x+10} {y-6}" '
            f'fill="none" stroke="{col}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>'
        )

    is_working = (active != "standby")
    arch_d = "M 150 275 Q 150 55 460 55 Q 770 55 770 275"
    paths_svg = [
        f'<path id="outerArch" d="{arch_d}" fill="none" stroke="url(#archGrad)" stroke-width="2.4" stroke-opacity="{"0.75" if is_working else "0.25"}" filter="url(#glow)"/>',
    ]
    if is_working:
        paths_svg.extend([
            '<circle r="4.5" fill="#00d4ff" filter="url(#glow)"><animateMotion dur="4.2s" repeatCount="indefinite"><mpath href="#outerArch"/></animateMotion></circle>',
            '<circle r="4.5" fill="#fbbf24" filter="url(#glow)"><animateMotion dur="4.2s" begin="2.1s" repeatCount="indefinite" keyPoints="1;0" keyTimes="0;1"><mpath href="#outerArch"/></animateMotion></circle>',
        ])

    nodes_svg = []
    for idx, s in enumerate(stages):
        sid = s["id"]
        is_active = (active == sid)
        is_done = (sid in completed)

        pid = f"stream_{idx}"
        ctrl_x = (cx + s["x"]) // 2
        ctrl_y = cy + 68 if s["y"] > 200 else cy + 12
        paths_svg.append(
            f'<path id="{pid}" d="M {cx} {cy+62} Q {ctrl_x} {ctrl_y} {s["x"]} {s["y"]+34}" '
            f'fill="none" stroke="{"#fbbf24" if is_active else "#00d4ff"}" '
            f'stroke-width="{"2.4" if is_active else "1.4"}" '
            f'stroke-opacity="{"0.95" if is_active else ("0.65" if is_done else "0.35")}" />'
        )

        if is_active or is_done:
            orb_col = "#fbbf24" if is_active else "#00d4ff"
            dur = "1.3s" if is_active else "2.4s"
            paths_svg.append(
                f'<circle r="{"5" if is_active else "3.5"}" fill="{orb_col}" filter="url(#glow)">'
                f'<animateMotion dur="{dur}" begin="{idx*0.3:.1f}s" repeatCount="indefinite">'
                f'<mpath href="#{pid}"/>'
                f'</animateMotion>'
                f'</circle>'
            )

        rim_col = "#fbbf24" if is_active else ("#38bdf8" if is_done else "rgba(125, 211, 252, 0.65)")
        rim_w = "2.8" if is_active else "1.8"
        icon_col = "#fbbf24" if is_active else "#e0f2fe"
        lbl_col = "#fbbf24" if is_active else "#dbeafe"
        cls = "sphere-active" if is_active else ("sphere-float" if is_working else "")

        nodes_svg.append(
            f'<g id="node_{idx}" class="{cls}">'
            f'<circle id="rim_{idx}" cx="{s["x"]}" cy="{s["y"]}" r="36" fill="url(#glassSphere)" stroke="{rim_col}" stroke-width="{rim_w}" filter="url(#glow)"/>'
            f'<path d="M {s["x"]-22} {s["y"]-18} A 28 28 0 0 1 {s["x"]+16} {s["y"]-24}" fill="none" stroke="#ffffff" stroke-width="1.6" stroke-opacity="0.55" stroke-linecap="round"/>'
            f'<g id="ico_{idx}">{icon_svg(s["icon"], s["x"], s["y"], icon_col)}</g>'
            f'<text id="lbl_{idx}" x="{s["x"]}" y="{s["y"]+52}" text-anchor="middle" font-size="12" font-weight="700" fill="{lbl_col}">{s["label"]}</text>'
            f'</g>'
        )

    scanned_txt = f"Scanned: {stats.get('total_scanned', '--')} | Active: {stats.get('passed_volatility', '--')}"

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      body {{
        margin: 0;
        padding: 0;
        background: transparent;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      }}
      .holo-wrap {{
        position: relative;
        background: {theme['svg_bg']};
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 20px;
        padding: 14px 18px 12px 18px;
        color: #f0f7ff;
        overflow: hidden;
        box-shadow: 0 14px 38px rgba(0, 12, 36, 0.45);
      }}
      #brainMesh {{
        position: absolute;
        top: 0; left: 0;
        width: 100%; height: 100%;
        z-index: 0;
        pointer-events: none;
      }}
      .holo-content {{
        position: relative;
        z-index: 1;
      }}
      .holo-hdr {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 2px;
      }}
      .holo-title {{
        font-size: 16px;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #e0f2fe, #fbbf24);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
      }}
      .holo-meta {{
        font-size: 12px;
        color: #93c5fd;
      }}
      .status-bar {{
        background: rgba(6, 20, 48, 0.82);
        border: 1px solid rgba(56, 189, 248, 0.30);
        border-radius: 12px;
        padding: 9px 14px;
        font-size: 13px;
        margin-top: 4px;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
        color: #e0f2fe;
      }}
      @keyframes floatSphere {{
        0%, 100% {{ transform: translateY(0px); }}
        50% {{ transform: translateY(-4px); }}
      }}
      @keyframes activeSphere {{
        0%, 100% {{ transform: translateY(0px) scale(1); }}
        50% {{ transform: translateY(-6px) scale(1.05); }}
      }}
      .sphere-float {{
        animation: floatSphere 3.6s ease-in-out infinite;
      }}
      .sphere-active {{
        animation: activeSphere 1.8s ease-in-out infinite;
        filter: drop-shadow(0 0 14px rgba(251, 191, 36, 0.8));
      }}
      @keyframes pedPulse {{
        0%, 100% {{ opacity: 0.72; }}
        50% {{ opacity: 1; }}
      }}
      .pedestal {{
        animation: pedPulse 2.4s ease-in-out infinite;
      }}
    </style>
    </head>
    <body>
      <div class="holo-wrap">
        <canvas id="brainMesh"></canvas>
        <div class="holo-content">
          <div class="holo-hdr">
            <div class="holo-title">🧠 AI Brain &amp; Signal Bubbles — Holographic Pipeline</div>
            <div class="holo-meta">Regime: <b style="color:#fbbf24;">{regime}</b> &nbsp;|&nbsp; {scanned_txt} &nbsp;|&nbsp; Sync: {updated}</div>
          </div>

          <svg viewBox="0 0 920 365" width="100%" height="335" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <filter id="glow" x="-60%" y="-60%" width="220%" height="220%">
                <feGaussianBlur stdDeviation="3.5" result="blur"/>
                <feMerge>
                  <feMergeNode in="blur"/>
                  <feMergeNode in="SourceGraphic"/>
                </feMerge>
              </filter>
              <radialGradient id="glassSphere" cx="35%" cy="30%" r="70%">
                <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.32"/>
                <stop offset="65%" stop-color="#0a2558" stop-opacity="0.68"/>
                <stop offset="100%" stop-color="#020c21" stop-opacity="0.88"/>
              </radialGradient>
              <linearGradient id="archGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                <stop offset="0%" stop-color="#00d4ff"/>
                <stop offset="50%" stop-color="#e0f2fe"/>
                <stop offset="100%" stop-color="#fbbf24"/>
              </linearGradient>
              <radialGradient id="pedGlow" cx="50%" cy="50%" r="50%">
                <stop offset="0%" stop-color="#00d4ff" stop-opacity="0.85"/>
                <stop offset="55%" stop-color="#fbbf24" stop-opacity="0.35"/>
                <stop offset="100%" stop-color="#00d4ff" stop-opacity="0"/>
              </radialGradient>
            </defs>

            <g class="pedestal">
              <ellipse cx="{cx}" cy="316" rx="195" ry="28" fill="url(#pedGlow)" />
              <ellipse cx="{cx}" cy="316" rx="170" ry="22" fill="none" stroke="#00d4ff" stroke-width="1.6" stroke-opacity="0.7" stroke-dasharray="14 6"/>
              <ellipse cx="{cx}" cy="316" rx="125" ry="15" fill="none" stroke="#fbbf24" stroke-width="1.8" stroke-opacity="0.85"/>
              <ellipse cx="{cx}" cy="316" rx="75" ry="9" fill="none" stroke="#ffffff" stroke-width="1.5" stroke-opacity="0.9"/>
            </g>

            {''.join(paths_svg)}

            <path d="M 385 210 C 375 170 405 136 445 138 C 460 128 495 132 512 146 C 542 152 552 188 536 218 C 525 236 502 242 480 240 L 468 272 L 456 270 L 460 238 C 428 242 394 235 385 210 Z"
                  fill="rgba(0, 212, 255, 0.10)" stroke="#00d4ff" stroke-width="1.6" stroke-opacity="0.65" filter="url(#glow)"/>

            {''.join(nodes_svg)}
          </svg>

          <div class="status-bar">
            <span>⚡ <b>Live Neural Status:</b> {status_msg}</span>
            <span id="footerStageText" style="color:#fbbf24; font-weight:700;">Active Stage: {active.upper()}</span>
          </div>
        </div>
      </div>

      <script>
        (function() {{
          const canvas = document.getElementById('brainMesh');
          const ctx = canvas.getContext('2d');
          let w, h, bgStars = [], brainNodes = [];

          function resize() {{
            w = canvas.width = canvas.offsetWidth;
            h = canvas.height = canvas.offsetHeight;
            initBrainNodes();
          }}

          function initBrainNodes() {{
            brainNodes = [];
            const bcx = w * 0.5;
            const bcy = h * 0.52;
            const rx = Math.min(w * 0.11, 95);
            const ry = Math.min(h * 0.14, 58);

            for (let i = 0; i < 42; i++) {{
              const ang = Math.random() * Math.PI * 2;
              const rad = Math.sqrt(Math.random());
              const x = bcx + Math.cos(ang) * rx * rad;
              const y = bcy + Math.sin(ang) * ry * rad;
              brainNodes.push({{
                bx: x, by: y, x: x, y: y,
                phase: Math.random() * Math.PI * 2,
                speed: 0.02 + Math.random() * 0.03,
                gold: i % 5 === 0
              }});
            }}
          }}

          window.addEventListener('resize', resize);
          resize();

          for (let i = 0; i < 28; i++) {{
            bgStars.push({{
              x: Math.random() * w,
              y: Math.random() * h,
              vy: -(0.15 + Math.random() * 0.35),
              r: Math.random() * 1.8 + 0.6,
              gold: i % 4 === 0
            }});
          }}

          function draw() {{
            ctx.clearRect(0, 0, w, h);

            for (const st of bgStars) {{
              st.y += st.vy;
              if (st.y < 0) {{ st.y = h; st.x = Math.random() * w; }}
              ctx.beginPath();
              ctx.arc(st.x, st.y, st.r, 0, Math.PI * 2);
              ctx.fillStyle = st.gold ? 'rgba(251, 191, 36, 0.55)' : 'rgba(0, 212, 255, 0.55)';
              ctx.fill();
            }}

            for (let i = 0; i < brainNodes.length; i++) {{
              const n = brainNodes[i];
              n.phase += n.speed;
              n.x = n.bx + Math.sin(n.phase) * 2.5;
              n.y = n.by + Math.cos(n.phase * 1.1) * 2.5;
            }}

            for (let i = 0; i < brainNodes.length; i++) {{
              const a = brainNodes[i];
              for (let j = i + 1; j < brainNodes.length; j++) {{
                const b = brainNodes[j];
                const d = Math.hypot(a.x - b.x, a.y - b.y);
                if (d < 46) {{
                  ctx.beginPath();
                  ctx.moveTo(a.x, a.y);
                  ctx.lineTo(b.x, b.y);
                  ctx.strokeStyle = (a.gold || b.gold) ? 'rgba(251, 191, 36, 0.38)' : 'rgba(0, 212, 255, 0.42)';
                  ctx.lineWidth = 1;
                  ctx.stroke();
                }}
              }}
            }}

            for (const n of brainNodes) {{
              const pulse = 0.65 + 0.35 * Math.sin(n.phase * 2);
              ctx.beginPath();
              ctx.arc(n.x, n.y, n.gold ? 2.6 : 2.1, 0, Math.PI * 2);
              ctx.fillStyle = n.gold ? `rgba(251, 191, 36, ${{pulse}})` : `rgba(125, 211, 252, ${{pulse}})`;
              ctx.fill();
            }}

            requestAnimationFrame(draw);
          }}
          draw();


        }})();
      </script>
    </body>
    </html>
    """
    return html


# Unified Account Gate — one sign-in unlocks both Live Terminal and Strategy Creator
auth_user = ensure_authenticated(T)
if not auth_user:
    st.stop()

# Always-visible unified top navigation & account bar
nav_c1, nav_c2, nav_sp, nav_user, nav_out = st.columns([1.4, 1.6, 2.2, 2.0, 0.9])
with nav_c1:
    if st.button(
        "📡 Live Terminal",
        use_container_width=True,
        type="primary" if st.session_state.active_page == "📡 Live Terminal" else "secondary",
        key="top_nav_live",
    ):
        st.session_state.active_page = "📡 Live Terminal"
        st.rerun()
with nav_c2:
    if st.button(
        "🛠️ Strategy Creator",
        use_container_width=True,
        type="primary" if st.session_state.active_page == "🛠️ Strategy Creator" else "secondary",
        key="top_nav_creator",
    ):
        st.session_state.active_page = "🛠️ Strategy Creator"
        st.rerun()
with nav_user:
    _mode_lbl = "Cloud" if auth_user.get("mode") == "cloud" else "Local"
    st.markdown(
        f"<div style='text-align:right; padding-top:8px; font-size:0.82rem; color:{T['muted']};'>"
        f"👤 <b style='color:{T['text']};'>{auth_user.get('email', '')}</b> ({_mode_lbl})</div>",
        unsafe_allow_html=True,
    )
with nav_out:
    if st.button("Sign Out", use_container_width=True, key="top_sign_out"):
        sign_out_user()

if st.session_state.active_page == "🛠️ Strategy Creator":
    render_strategy_creator(T, FIREBASE_BASE, auth_user)
    st.stop()

# ==============================================================================
# 5. LOAD LIVE DATA
# ==============================================================================
telemetry = fb_get("mt5_telemetry")
signal_data = fb_get("daily_signal")
brain_state = fb_get("ai_brain_state")

currency = telemetry.get("currency", "USD")
broker = telemetry.get("broker", signal_data.get("broker", "Waiting for MT5..."))
ea_status = telemetry.get("ea_status", "OFFLINE / WAITING FOR EA")
balance = float(telemetry.get("balance", 0.0))
equity = float(telemetry.get("equity", 0.0))
free_margin = float(telemetry.get("free_margin", 0.0))
float_pnl = float(telemetry.get("floating_pnl", 0.0))
realized_today = float(telemetry.get("realized_pnl_today", 0.0))
realized_total = float(telemetry.get("realized_pnl_total", 0.0))
curr_dd = float(telemetry.get("current_dd_pct", 0.0))
max_dd = float(telemetry.get("max_dd_pct", 0.0))
win_rate = float(telemetry.get("win_rate_pct", 0.0))
total_closed = int(telemetry.get("total_closed", 0))
open_count = int(telemetry.get("open_count", 0))
regime_val = signal_data.get("market_regime", "WAITING")
selected_pairs = signal_data.get("selected_pairs") or []

# ==============================================================================
# 6. LIVE SCROLLING TICKER & HEADER
# ==============================================================================
picks_label = ", ".join(p.get("broker_symbol", "") for p in selected_pairs) if selected_pairs else "Scanning / Standby"
ticker_text = (
    f"💠 TERMINAL: {broker} &nbsp;&nbsp;|&nbsp;&nbsp; "
    f"💳 BALANCE: {balance:,.2f} {currency} &nbsp;&nbsp;|&nbsp;&nbsp; "
    f"💎 EQUITY: {equity:,.2f} {currency} &nbsp;&nbsp;|&nbsp;&nbsp; "
    f"⚡ FLOATING P&amp;L: {float_pnl:+,.2f} {currency} &nbsp;&nbsp;|&nbsp;&nbsp; "
    f"🎯 REGIME: {regime_val} &nbsp;&nbsp;|&nbsp;&nbsp; "
    f"🧠 AI PICKS: {picks_label} &nbsp;&nbsp;|&nbsp;&nbsp; "
    f"🛡️ MAX DD: {max_dd:.2f}% &nbsp;&nbsp;|&nbsp;&nbsp; "
    f"🏆 WIN RATE: {win_rate:.1f}% &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"
)

st.markdown(
    f"<div class='ticker-wrap'><div class='ticker-track'>{ticker_text}{ticker_text}</div></div>",
    unsafe_allow_html=True,
)

h_col1, h_col2, h_col3 = st.columns([3.2, 0.65, 0.65])
with h_col1:
    st.markdown(
        f"<div style='display:flex; align-items:center; gap:10px;'>"
        f"<span class='live-dot'></span>"
        f"<span style='font-size:1.75rem; font-weight:900; color:{T['text']};'>AI Bot Trading</span>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.caption(f"Broker: **{broker}** | EA Status: **{ea_status}** | Last MT5 Sync: `{telemetry.get('updated_utc', '--')}`")
with h_col2:
    top_dark = st.toggle("🌙 Dark / Light", value=st.session_state.dark_mode, key="top_theme_toggle")
    if top_dark != st.session_state.dark_mode:
        st.session_state.dark_mode = top_dark
        st.rerun()
with h_col3:
    st.markdown(
        f"<div style='text-align:right; padding-top:6px;'>"
        f"<span class='badge' style='background:linear-gradient(90deg, {T['cyan']}, {T['gold']}); font-size:0.84rem; padding:7px 15px;'>"
        f"REGIME: {regime_val}</span></div>",
        unsafe_allow_html=True,
    )


# ==============================================================================
# 7. LIVE KPI CARDS FRAGMENT (2s AUTO-REFRESH)
# ==============================================================================
@st.fragment(run_every=2 if auto_refresh else None)
def render_live_kpis():
    live_tel = fb_get("mt5_telemetry") or telemetry
    live_sig = fb_get("daily_signal") or signal_data
    currency = live_tel.get("currency", "USD")
    balance = float(live_tel.get("balance", 0.0))
    equity = float(live_tel.get("equity", 0.0))
    free_margin = float(live_tel.get("free_margin", 0.0))
    float_pnl = float(live_tel.get("floating_pnl", 0.0))
    realized_today = float(live_tel.get("realized_pnl_today", 0.0))
    realized_total = float(live_tel.get("realized_pnl_total", 0.0))
    curr_dd = float(live_tel.get("current_dd_pct", 0.0))
    max_dd = float(live_tel.get("max_dd_pct", 0.0))
    win_rate = float(live_tel.get("win_rate_pct", 0.0))
    total_closed = int(live_tel.get("total_closed", 0))
    open_trades = live_tel.get("open_trades") or []
    updated_str = live_tel.get("updated_utc", "--")
    age_s = sync_age_seconds(updated_str)
    is_offline = age_s > 120
    open_count = 0 if is_offline else len(open_trades)
    shown_float_pnl = 0.0 if (is_offline or open_count == 0) else float_pnl

    if is_offline:
        st.warning(
            f"⚠️ **MT5 EA Offline / Stale Sync** — Last update was `{updated_str}` UTC. "
            "Open MT5, ensure **Algo Trading** is green, and attach `CombinedTop3_Universal_EA` (v1.10) to a chart for live updates."
        )
    else:
        st.caption(f"🟢 Live MT5 Sync: `{updated_str} UTC` ({age_s}s ago) | Open: **{open_count}** | Closed: **{total_closed}**")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-bar' style='background:linear-gradient(90deg,{T['cyan']},{T['gold']});'></div>"
            f"<div class='kpi-label'>💳 Balance</div>"
            f"<div class='kpi-value'>{balance:,.2f} <span style='font-size:0.95rem;color:{T['muted']};'>{currency}</span></div>"
            f"<div class='kpi-sub'>Leverage 1:{live_tel.get('leverage', '--')}</div></div>",
            unsafe_allow_html=True,
        )
    with k2:
        eq_val = balance if is_offline else equity
        eq_col = T["profit"] if eq_val >= balance else T["red"]
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-bar' style='background:linear-gradient(90deg,{eq_col},{T['cyan']});'></div>"
            f"<div class='kpi-label'>💎 Live Equity</div>"
            f"<div class='kpi-value' style='color:{eq_col};'>{eq_val:,.2f} <span style='font-size:0.95rem;'>{currency}</span></div>"
            f"<div class='kpi-sub'>Peak: {float(live_tel.get('peak_equity', 0.0)):,.2f} {currency}</div></div>",
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-bar' style='background:linear-gradient(90deg,{T['cyan']},#3b82f6);'></div>"
            f"<div class='kpi-label'>🛡️ Free Margin</div>"
            f"<div class='kpi-value'>{free_margin:,.2f} <span style='font-size:0.95rem;color:{T['muted']};'>{currency}</span></div>"
            f"<div class='kpi-sub'>Open Trades: <b>{open_count}</b></div></div>",
            unsafe_allow_html=True,
        )
    with k4:
        fp_col = T["profit"] if shown_float_pnl >= 0 else T["red"]
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-bar' style='background:linear-gradient(90deg,{fp_col},{T['gold']});'></div>"
            f"<div class='kpi-label'>⚡ Floating P&amp;L</div>"
            f"<div class='kpi-value' style='color:{fp_col};'>{shown_float_pnl:+,.2f} <span style='font-size:0.95rem;'>{currency}</span></div>"
            f"<div class='kpi-sub'>Real-time unrealized</div></div>",
            unsafe_allow_html=True,
        )

    k5, k6, k7, k8 = st.columns(4)
    with k5:
        rt_col = T["profit"] if realized_today >= 0 else T["red"]
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-bar' style='background:linear-gradient(90deg,{rt_col},{T['cyan']});'></div>"
            f"<div class='kpi-label'>💰 Realized P&amp;L (Today)</div>"
            f"<div class='kpi-value' style='color:{rt_col};'>{realized_today:+,.2f} <span style='font-size:0.95rem;'>{currency}</span></div>"
            f"<div class='kpi-sub'>All-Time: <b>{realized_total:+,.2f} {currency}</b></div></div>",
            unsafe_allow_html=True,
        )
    with k6:
        dd_limit = float(live_sig.get("max_daily_loss_pct", 4.0))
        dd_pct_bar = min(100.0, (curr_dd / max(dd_limit, 0.1)) * 100.0)
        dd_col = T["red"] if curr_dd >= 3.0 else (T["gold"] if curr_dd >= 1.5 else T["cyan"])
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-bar' style='background:linear-gradient(90deg,{dd_col},{T['red']});'></div>"
            f"<div class='kpi-label'>📉 Current Drawdown</div>"
            f"<div class='kpi-value' style='color:{dd_col};'>{curr_dd:.2f}%</div>"
            f"<div class='prog-bg'><div class='prog-fill' style='width:{dd_pct_bar:.1f}%; background:{dd_col};'></div></div>"
            f"<div class='kpi-sub'>Daily Guard: {dd_limit:.1f}%</div></div>",
            unsafe_allow_html=True,
        )
    with k7:
        mdd_bar = min(100.0, (max_dd / 10.0) * 100.0)
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-bar' style='background:linear-gradient(90deg,{T['gold']},{T['red']});'></div>"
            f"<div class='kpi-label'>🏔️ Max Drawdown</div>"
            f"<div class='kpi-value'>{max_dd:.2f}%</div>"
            f"<div class='prog-bg'><div class='prog-fill' style='width:{mdd_bar:.1f}%; background:linear-gradient(90deg,{T['gold']},{T['red']});'></div></div>"
            f"<div class='kpi-sub'>Account peak-to-trough</div></div>",
            unsafe_allow_html=True,
        )
    with k8:
        wr_col = T["profit"] if win_rate >= 43.0 else T["gold"]
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-bar' style='background:linear-gradient(90deg,{T['cyan']},{T['gold']});'></div>"
            f"<div class='kpi-label'>🏆 Win Rate</div>"
            f"<div class='kpi-value' style='color:{wr_col};'>{win_rate:.1f}%</div>"
            f"<div class='prog-bg'><div class='prog-fill' style='width:{min(100.0, win_rate):.1f}%; background:linear-gradient(90deg,{T['cyan']},{T['gold']});'></div></div>"
            f"<div class='kpi-sub'>{live_tel.get('winning_trades', 0)} / {total_closed} closed trades</div></div>",
            unsafe_allow_html=True,
        )


render_live_kpis()


# ==============================================================================
# 8. HOLOGRAPHIC AI BRAIN & SIGNAL BUBBLES VISUALIZER
# ==============================================================================
components.html(render_ai_brain_visualizer(brain_state, signal_data, T), height=445)


# ==============================================================================
# 9. TODAY'S AI-SELECTED PAIRS, STRATEGY & REASONING
# ==============================================================================
st.markdown("<div class='section-title'>🎯 Today's AI-Selected Pairs &amp; Strategies</div>", unsafe_allow_html=True)

ai_summary = signal_data.get("ai_summary", "Waiting for the AI Scanner to publish the first live scan...")
st.markdown(
    f"<div class='ai-reason-box'><b>🧠 AI Market Reasoning:</b> {ai_summary}</div>",
    unsafe_allow_html=True,
)

if selected_pairs:
    p_cols = st.columns(len(selected_pairs))
    for idx, p in enumerate(selected_pairs):
        conf = float(p.get("confidence", 75))
        s_bg = T["gold"] if idx == 0 else T["cyan"]
        raw_strat = str(p.get("strategy", "")).upper().strip()
        if not raw_strat:
            raw_strat = "LONDON_BREAKOUT" if str(p.get("broker_symbol", "")).upper().startswith(("XAU", "XAG")) else "SMC_FVG"
        strat_label, strat_why = STRATEGY_META.get(
            raw_strat,
            (raw_strat or "Adaptive Directional", "Selected based on live volatility regime and spread efficiency."),
        )
        pair_reason = p.get("reasoning", "")
        with p_cols[idx]:
            st.markdown(
                f"<div class='pair-card' style='border-left: 5px solid {s_bg};'>"
                f"<div style='display:flex; justify-content:space-between; align-items:center;'>"
                f"<span style='font-size:1.2rem; font-weight:800;'>{p.get('broker_symbol', '--')}</span>"
                f"<span class='badge' style='background:{s_bg};'>PICK #{idx + 1}</span>"
                f"</div>"
                f"<div style='margin:8px 0 6px 0;'>"
                f"<span class='badge' style='background:rgba(0,212,255,0.16); color:{T['cyan']}; border:1px solid {T['border']}; font-size:0.74rem; padding:3px 9px;'>"
                f"⚙️ {strat_label}</span>"
                f"</div>"
                f"<div style='font-size:0.84rem; color:{T['muted']}; margin:6px 0 4px 0;'>"
                f"Risk: <b style='color:{T['text']};'>{p.get('risk_pct', 1.0)}%</b> &nbsp;|&nbsp; "
                f"AI Confidence: <b style='color:{T['cyan']};'>{conf:.0f}%</b></div>"
                f"<div class='prog-bg' style='margin-bottom:8px;'>"
                f"<div class='prog-fill' style='width:{min(100.0, conf):.0f}%; background:linear-gradient(90deg,{T['cyan']},{T['gold']});'></div>"
                f"</div>"
                f"<div style='font-size:0.86rem; margin-bottom:6px;'><b>Why Selected:</b> {pair_reason}</div>"
                f"<div style='font-size:0.78rem; color:{T['muted']};'><b>Strategy Fit:</b> {strat_why}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
else:
    st.warning("No active pairs selected right now (either standing aside for Low-Volatility Chop or waiting for scan).")


# ==============================================================================
# 10. LIVE OPEN TRADES & INDIVIDUAL CLOSED TRADES (BELOW AI PAIRS, 2s REFRESH)
# ==============================================================================
@st.fragment(run_every=2 if auto_refresh else None)
def render_live_trades():
    live_tel = fb_get("mt5_telemetry") or telemetry
    currency = live_tel.get("currency", "USD")
    updated_str = live_tel.get("updated_utc", "--")
    is_offline = sync_age_seconds(updated_str) > 120
    open_trades = [] if is_offline else (live_tel.get("open_trades") or [])
    closed_trades = live_tel.get("recent_closed") or []

    t_col1, t_col2 = st.columns([1.3, 1])

    with t_col1:
        st.markdown("<div class='section-title'>📈 Current Open Trades</div>", unsafe_allow_html=True)
        if open_trades:
            for tr in open_trades:
                prof = float(tr.get("profit", 0.0))
                p_col = T["profit"] if prof >= 0 else T["red"]
                d_col = T["profit"] if tr.get("direction") == "BUY" else T["red"]
                tp_val = tr.get("tp", 0)
                tp_txt = "Trailing (1R)" if str(tp_val) in ("0", "0.0", "0.00", "0.000", "0.0000", "0.00000") else str(tp_val)
                st.markdown(
                    f"<div class='trade-row'>"
                    f"<div><b>{tr.get('symbol')}</b> "
                    f"<span class='badge' style='background:{d_col}; padding:2px 8px; font-size:0.7rem;'>{tr.get('direction')}</span> "
                    f"<span style='color:{T['muted']};'>{tr.get('lots')} lots</span><br>"
                    f"<span style='font-size:0.78rem; color:{T['muted']};'>Entry: {tr.get('entry')} | "
                    f"<b style='color:{T['cyan']};'>Live: {tr.get('current', '--')}</b> | "
                    f"SL: {tr.get('sl')} | TP: {tp_txt}</span></div>"
                    f"<div style='text-align:right; font-weight:800; font-size:1.05rem; color:{p_col};'>{prof:+,.2f} {currency}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        elif is_offline:
            st.caption("No live open trades shown (MT5 EA sync is currently offline).")
        else:
            st.caption("No open positions on MT5 right now.")

    with t_col2:
        st.markdown(
            f"<div class='section-title'>🧾 Individual Closed Trades ({len(closed_trades)})</div>",
            unsafe_allow_html=True,
        )
        if closed_trades:
            with st.container(height=380):
                for cl in closed_trades:
                    prof = float(cl.get("profit", 0.0))
                    p_col = T["profit"] if prof >= 0 else T["red"]
                    d_col = T["profit"] if cl.get("direction") == "BUY" else T["red"]
                    tkt = cl.get("ticket", "")
                    prc = cl.get("price", "")
                    tkt_txt = f"#{tkt} · " if tkt else ""
                    prc_txt = f" · @ {prc}" if prc != "" else ""
                    st.markdown(
                        f"<div class='trade-row'>"
                        f"<div><b>{cl.get('symbol')}</b> "
                        f"<span class='badge' style='background:{d_col}; padding:2px 8px; font-size:0.7rem;'>{cl.get('direction')}</span> "
                        f"<span style='color:{T['muted']};'>{cl.get('lots')} lots</span><br>"
                        f"<span style='font-size:0.75rem; color:{T['muted']};'>{tkt_txt}{cl.get('time', '')}{prc_txt}</span></div>"
                        f"<div style='text-align:right; font-weight:800; color:{p_col};'>{prof:+,.2f} {currency}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
        else:
            st.caption("No closed trade history recorded yet.")


render_live_trades()


# ==============================================================================
# 11. SCANNER PREVIEW & ECONOMIC NEWS CALENDAR
# ==============================================================================
with st.expander("🔍 Top Scanned Metals & Forex Pairs + Economic News Calendar", expanded=False):
    c_scan, c_news = st.columns(2)
    with c_scan:
        st.markdown("**Top Broker Pairs Passing Volatility & Spread Filters**")
        scanned = signal_data.get("top_scanned_preview") or []
        if scanned:
            st.dataframe(
                pd.DataFrame(scanned)[["broker_symbol", "vol_regime", "vol_ratio", "spread_to_atr", "trend_m15", "quant_score"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No scan preview available yet.")
    with c_news:
        st.markdown("**Today's High & Medium Impact Economic News**")
        news = signal_data.get("news_events") or []
        if news:
            st.dataframe(pd.DataFrame(news), use_container_width=True, hide_index=True)
        else:
            st.caption("No High/Medium impact news events loaded.")
