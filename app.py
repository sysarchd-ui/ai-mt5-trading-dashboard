"""
Combined Top-3 Directional Strategy — 24/7 Live Streamlit Dashboard
Step 4 of 4 | Dark/Light Mode + Live Telemetry + Animated AI Brain & Signal Bubbles
Firebase Project: ai-mt5-trading
"""

import json
import time
from datetime import datetime, timezone
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
FIREBASE_DB_URL = "https://ai-mt5-trading-default-rtdb.asia-southeast1.firebasedatabase.app"
FIREBASE_BASE = FIREBASE_DB_URL.rstrip("/")

st.set_page_config(
    page_title="AI-MT5-Trading | Combined Top-3 Live Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==============================================================================
# 2. FIREBASE DATA FETCHER
# ==============================================================================
def fb_get(path: str) -> dict:
    """Fetches a JSON node from Firebase Realtime Database."""
    url = f"{FIREBASE_BASE}/{path.lstrip('/')}.json"
    try:
        resp = requests.get(url, timeout=8)
        if resp.status_code == 200 and resp.text and resp.text != "null":
            data = resp.json()
            return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}


# ==============================================================================
# 3. THEME STATE & DARK / LIGHT MODE CSS
# ==============================================================================
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

with st.sidebar:
    st.markdown("### ⚙️ Dashboard Controls")
    dark_mode = st.toggle("🌙 Dark Mode", value=st.session_state.dark_mode)
    st.session_state.dark_mode = dark_mode
    auto_refresh = st.toggle("🔄 Auto-Refresh (15s)", value=True)
    if st.button("⚡ Refresh Now", use_container_width=True):
        st.rerun()

    st.divider()
    st.markdown("**System Architecture**")
    st.caption("• AI Engine: Gemini 2.5 Flash\n• Bridge: Firebase (`ai-mt5-trading`)\n• Execution: Universal MQL5 EA\n• Strategy: London BO + SMC FVG (1:2 RR)")

if dark_mode:
    T = {
        "bg": "#0b101b",
        "card": "#131b2e",
        "card_alt": "#182238",
        "border": "#24324f",
        "text": "#f1f5f9",
        "muted": "#94a3b8",
        "accent": "#38bdf8",
        "accent_glow": "rgba(56, 189, 248, 0.45)",
        "green": "#22c55e",
        "red": "#ef4444",
        "amber": "#f59e0b",
        "svg_bg": "#0f172a",
        "node_idle": "#1e293b",
        "node_done": "#064e3b",
        "node_done_stroke": "#10b981",
    }
else:
    T = {
        "bg": "#f4f7fb",
        "card": "#ffffff",
        "card_alt": "#f8fafc",
        "border": "#dbe3ef",
        "text": "#0f172a",
        "muted": "#475569",
        "accent": "#0284c7",
        "accent_glow": "rgba(2, 132, 199, 0.35)",
        "green": "#16a34a",
        "red": "#dc2626",
        "amber": "#d97706",
        "svg_bg": "#f8fafc",
        "node_idle": "#e2e8f0",
        "node_done": "#dcfce7",
        "node_done_stroke": "#16a34a",
    }

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {T['bg']};
        color: {T['text']};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {T['card']};
        border-right: 1px solid {T['border']};
    }}
    section[data-testid="stSidebar"] * {{
        color: {T['text']} !important;
    }}
    .kpi-card {{
        background: {T['card']};
        border: 1px solid {T['border']};
        border-radius: 14px;
        padding: 16px 18px;
        margin-bottom: 10px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.08);
    }}
    .kpi-label {{
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {T['muted']};
        margin-bottom: 6px;
    }}
    .kpi-value {{
        font-size: 1.55rem;
        font-weight: 700;
        color: {T['text']};
        line-height: 1.2;
    }}
    .kpi-sub {{
        font-size: 0.80rem;
        color: {T['muted']};
        margin-top: 4px;
    }}
    .pair-card {{
        background: {T['card']};
        border: 1px solid {T['border']};
        border-left: 4px solid {T['accent']};
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }}
    .badge {{
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }}
    .section-title {{
        font-size: 1.1rem;
        font-weight: 700;
        color: {T['text']};
        margin: 14px 0 8px 0;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 4. ANIMATED "AI BRAIN & SIGNAL BUBBLES" VISUALIZER
# ==============================================================================
def render_ai_brain_visualizer(brain_state: dict, signal_data: dict, theme: dict) -> str:
    active = str(brain_state.get("active_stage", "standby")).lower()
    completed = [str(s).lower() for s in (brain_state.get("completed_stages") or [])]
    status_msg = str(brain_state.get("status_message", "Waiting for AI Scanner..."))
    stats = brain_state.get("stats") or {}
    regime = str(signal_data.get("market_regime", "WAITING"))
    updated = str(brain_state.get("updated_utc", "--"))

    stages = [
        {"id": "scanner",    "label": "Metal & FX",    "sub": "Scanner",   "x": 165, "y": 82},
        {"id": "volatility", "label": "Volatility",    "sub": "Filter",    "x": 460, "y": 55},
        {"id": "news",       "label": "News Guard",    "sub": "Calendar",  "x": 755, "y": 82},
        {"id": "selector",   "label": "Pair Selector", "sub": "Gemini AI", "x": 755, "y": 278},
        {"id": "risk",       "label": "Risk Engine",   "sub": "1:2 RR",    "x": 460, "y": 305},
        {"id": "executor",   "label": "MT5 Executor",  "sub": "Live EA",   "x": 165, "y": 278},
    ]

    cx, cy = 460, 180
    nodes_svg = []
    paths_svg = []

    for idx, s in enumerate(stages):
        sid = s["id"]
        is_active = (active == sid)
        is_done = (sid in completed)
        is_standby = (active == "standby")

        if is_active:
            fill = theme["accent"]
            stroke = "#ffffff"
            txt_col = "#ffffff"
            sub_col = "#e0f2fe"
            pulse_class = "pulse-node"
            line_col = theme["accent"]
            line_opacity = "0.95"
        elif is_done:
            fill = theme["node_done"]
            stroke = theme["node_done_stroke"]
            txt_col = theme["text"]
            sub_col = theme["muted"]
            pulse_class = ""
            line_col = theme["node_done_stroke"]
            line_opacity = "0.7"
        else:
            fill = theme["node_idle"]
            stroke = theme["border"]
            txt_col = theme["text"]
            sub_col = theme["muted"]
            pulse_class = "standby-breathe" if is_standby else ""
            line_col = theme["border"]
            line_opacity = "0.45"

        pid = f"sigPath_{idx}"
        paths_svg.append(
            f'<path id="{pid}" d="M {cx} {cy} L {s["x"]} {s["y"]}" '
            f'stroke="{line_col}" stroke-width="2.2" stroke-dasharray="6 6" '
            f'stroke-opacity="{line_opacity}" fill="none" class="flow-line"/>'
        )

        # Animated glowing signal bubble traveling along the path
        dot_color = theme["accent"] if (is_active or is_standby) else theme["node_done_stroke"]
        if is_active or is_done or is_standby:
            dur = "1.4s" if is_active else ("3.8s" if is_standby else "2.6s")
            begin = f"{idx * 0.25:.2f}s"
            paths_svg.append(
                f'<circle r="5" fill="{dot_color}" filter="url(#glow)">'
                f'<animateMotion dur="{dur}" begin="{begin}" repeatCount="indefinite">'
                f'<mpath href="#{pid}"/>'
                f'</animateMotion>'
                f'</circle>'
            )

        nodes_svg.append(
            f'<g class="{pulse_class}">'
            f'<rect x="{s["x"] - 72}" y="{s["y"] - 30}" width="144" height="60" rx="30" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="2" />'
            f'<text x="{s["x"]}" y="{s["y"] - 6}" text-anchor="middle" '
            f'font-size="13.5" font-weight="700" fill="{txt_col}">{s["label"]}</text>'
            f'<text x="{s["x"]}" y="{s["y"] + 13}" text-anchor="middle" '
            f'font-size="11.5" fill="{sub_col}">{s["sub"]}</text>'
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
      .brain-wrap {{
        background: {theme['svg_bg']};
        border: 1px solid {theme['border']};
        border-radius: 16px;
        padding: 14px 16px 10px 16px;
        color: {theme['text']};
      }}
      .brain-hdr {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 6px;
      }}
      .brain-title {{
        font-size: 15px;
        font-weight: 700;
      }}
      .brain-meta {{
        font-size: 12px;
        color: {theme['muted']};
      }}
      .status-bar {{
        background: {theme['card_alt']};
        border: 1px solid {theme['border']};
        border-radius: 10px;
        padding: 8px 12px;
        font-size: 13px;
        margin-top: 6px;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
      }}
      @keyframes dashFlow {{
        to {{ stroke-dashoffset: -24; }}
      }}
      .flow-line {{
        animation: dashFlow 1.4s linear infinite;
      }}
      @keyframes brainPulse {{
        0%, 100% {{ transform: scale(1); }}
        50% {{ transform: scale(1.045); }}
      }}
      .brain-core {{
        transform-origin: {cx}px {cy}px;
        animation: brainPulse 2.4s ease-in-out infinite;
      }}
      .pulse-node {{
        filter: drop-shadow(0 0 10px {theme['accent_glow']});
      }}
      @keyframes breathe {{
        0%, 100% {{ opacity: 0.85; }}
        50% {{ opacity: 1; }}
      }}
      .standby-breathe {{
        animation: breathe 3s ease-in-out infinite;
      }}
    </style>
    </head>
    <body>
      <div class="brain-wrap">
        <div class="brain-hdr">
          <div class="brain-title">🧠 AI Brain &amp; Signal Bubbles — Live Pipeline</div>
          <div class="brain-meta">Regime: <b>{regime}</b> &nbsp;|&nbsp; {scanned_txt} &nbsp;|&nbsp; Sync: {updated}</div>
        </div>
        <svg viewBox="0 0 920 360" width="100%" height="310" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
              <feGaussianBlur stdDeviation="3.5" result="coloredBlur"/>
              <feMerge>
                <feMergeNode in="coloredBlur"/>
                <feMergeNode in="SourceGraphic"/>
              </feMerge>
            </filter>
            <radialGradient id="brainGrad" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stop-color="{theme['accent']}" stop-opacity="0.95"/>
              <stop offset="100%" stop-color="#1d4ed8" stop-opacity="0.95"/>
            </radialGradient>
          </defs>

          {''.join(paths_svg)}

          <!-- Central AI Brain Node -->
          <g class="brain-core">
            <circle cx="{cx}" cy="{cy}" r="64" fill="{theme['accent']}" fill-opacity="0.16" />
            <circle cx="{cx}" cy="{cy}" r="52" fill="url(#brainGrad)" stroke="#ffffff" stroke-width="2.5" filter="url(#glow)" />
            <text x="{cx}" y="{cy - 6}" text-anchor="middle" font-size="16" font-weight="800" fill="#ffffff">AI BRAIN</text>
            <text x="{cx}" y="{cy + 14}" text-anchor="middle" font-size="11.5" fill="#e0f2fe">{active.upper()}</text>
          </g>

          {''.join(nodes_svg)}
        </svg>
        <div class="status-bar">
          <span><b>Live Status:</b> {status_msg}</span>
          <span style="color:{theme['muted']};">Stage: <b>{active.upper()}</b></span>
        </div>
      </div>
    </body>
    </html>
    """
    return html


# ==============================================================================
# 5. LOAD LIVE DATA FROM FIREBASE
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

# ==============================================================================
# 6. HEADER & KPI TELEMETRY GRID
# ==============================================================================
h_col1, h_col2 = st.columns([3, 1])
with h_col1:
    st.markdown(f"## 🤖 Combined Top-3 Directional AI — Live Terminal")
    st.caption(f"Broker: **{broker}** | EA Status: **{ea_status}** | Last MT5 Sync: `{telemetry.get('updated_utc', '--')}`")
with h_col2:
    regime_val = signal_data.get("market_regime", "WAITING")
    badge_bg = T["green"] if regime_val == "HIGH_VOL" else (T["accent"] if regime_val == "NORMAL" else T["amber"])
    st.markdown(
        f"<div style='text-align:right; padding-top:12px;'>"
        f"<span class='badge' style='background:{badge_bg}; color:#fff; font-size:0.85rem; padding:6px 14px;'>"
        f"REGIME: {regime_val}</span></div>",
        unsafe_allow_html=True,
    )

# Row 1 KPIs: Balance, Equity, Free Margin, Floating P&L
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Balance</div>"
        f"<div class='kpi-value'>{balance:,.2f} {currency}</div>"
        f"<div class='kpi-sub'>Leverage 1:{telemetry.get('leverage', '--')}</div></div>",
        unsafe_allow_html=True,
    )
with k2:
    eq_col = T["green"] if equity >= balance else T["red"]
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Equity</div>"
        f"<div class='kpi-value' style='color:{eq_col};'>{equity:,.2f} {currency}</div>"
        f"<div class='kpi-sub'>Peak: {float(telemetry.get('peak_equity', 0.0)):,.2f} {currency}</div></div>",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Free Margin</div>"
        f"<div class='kpi-value'>{free_margin:,.2f} {currency}</div>"
        f"<div class='kpi-sub'>Open Trades: {open_count}</div></div>",
        unsafe_allow_html=True,
    )
with k4:
    fp_col = T["green"] if float_pnl >= 0 else T["red"]
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Floating P&amp;L</div>"
        f"<div class='kpi-value' style='color:{fp_col};'>{float_pnl:+,.2f} {currency}</div>"
        f"<div class='kpi-sub'>Live unrealized</div></div>",
        unsafe_allow_html=True,
    )

# Row 2 KPIs: Realized P&L (Today / Total), Current DD, Max DD, Win Rate
k5, k6, k7, k8 = st.columns(4)
with k5:
    rt_col = T["green"] if realized_today >= 0 else T["red"]
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Realized P&amp;L (Today)</div>"
        f"<div class='kpi-value' style='color:{rt_col};'>{realized_today:+,.2f} {currency}</div>"
        f"<div class='kpi-sub'>All-Time: {realized_total:+,.2f} {currency}</div></div>",
        unsafe_allow_html=True,
    )
with k6:
    dd_col = T["red"] if curr_dd >= 3.0 else (T["amber"] if curr_dd >= 1.5 else T["green"])
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Current Drawdown</div>"
        f"<div class='kpi-value' style='color:{dd_col};'>{curr_dd:.2f}%</div>"
        f"<div class='kpi-sub'>Daily Guard: {signal_data.get('max_daily_loss_pct', 4.0)}%</div></div>",
        unsafe_allow_html=True,
    )
with k7:
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Max Drawdown</div>"
        f"<div class='kpi-value'>{max_dd:.2f}%</div>"
        f"<div class='kpi-sub'>Session peak-to-trough</div></div>",
        unsafe_allow_html=True,
    )
with k8:
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Win Rate</div>"
        f"<div class='kpi-value'>{win_rate:.1f}%</div>"
        f"<div class='kpi-sub'>{telemetry.get('winning_trades', 0)} / {total_closed} closed trades</div></div>",
        unsafe_allow_html=True,
    )


# ==============================================================================
# 7. ANIMATED AI BRAIN & SIGNAL BUBBLES VISUALIZER
# ==============================================================================
components.html(render_ai_brain_visualizer(brain_state, signal_data, T), height=405)


# ==============================================================================
# 8. TODAY'S AI-SELECTED PAIRS & REASONING
# ==============================================================================
st.markdown("<div class='section-title'>🎯 Today's AI-Selected Pairs &amp; Strategy Plan</div>", unsafe_allow_html=True)

ai_summary = signal_data.get("ai_summary", "Waiting for ai_scanner.py to publish the first scan...")
st.info(f"**Gemini AI Reasoning:** {ai_summary}")

selected_pairs = signal_data.get("selected_pairs") or []
if selected_pairs:
    p_cols = st.columns(len(selected_pairs))
    for idx, p in enumerate(selected_pairs):
        with p_cols[idx]:
            st.markdown(
                f"<div class='pair-card'>"
                f"<div style='display:flex; justify-content:space-between; align-items:center;'>"
                f"<span style='font-size:1.15rem; font-weight:700;'>{p.get('broker_symbol', '--')}</span>"
                f"<span class='badge' style='background:{T['accent']}; color:#fff;'>{p.get('strategy', '--')}</span>"
                f"</div>"
                f"<div style='font-size:0.85rem; color:{T['muted']}; margin:6px 0;'>"
                f"Risk: <b>{p.get('risk_pct', 1.0)}%</b> &nbsp;|&nbsp; Confidence: <b>{p.get('confidence', '--')}%</b></div>"
                f"<div style='font-size:0.88rem;'>{p.get('reasoning', '')}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
else:
    st.warning("No active pairs selected right now (either standing aside for Low-Volatility Chop or waiting for scan).")


# ==============================================================================
# 9. LIVE OPEN TRADES & RECENT CLOSED HISTORY
# ==============================================================================
t_col1, t_col2 = st.columns([1.3, 1])

with t_col1:
    st.markdown("<div class='section-title'>📈 Current Open Trades</div>", unsafe_allow_html=True)
    open_trades = telemetry.get("open_trades") or []
    if open_trades:
        df_open = pd.DataFrame(open_trades)
        st.dataframe(df_open, use_container_width=True, hide_index=True)
    else:
        st.caption("No open positions on MT5 right now.")

with t_col2:
    st.markdown("<div class='section-title'>🧾 Recent Closed Trades</div>", unsafe_allow_html=True)
    closed_trades = telemetry.get("recent_closed") or []
    if closed_trades:
        df_closed = pd.DataFrame(closed_trades)
        st.dataframe(df_closed, use_container_width=True, hide_index=True)
    else:
        st.caption("No closed trade history recorded yet.")


# ==============================================================================
# 10. SCANNER PREVIEW & FOREXFACTORY NEWS CALENDAR
# ==============================================================================
with st.expander("🔍 Top Scanned Metals & Forex Pairs + Today's ForexFactory News", expanded=False):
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
        st.markdown("**Today's High & Medium Impact News (ForexFactory)**")
        news = signal_data.get("news_events") or []
        if news:
            st.dataframe(pd.DataFrame(news), use_container_width=True, hide_index=True)
        else:
            st.caption("No High/Medium impact news events loaded.")


# ==============================================================================
# 11. LIGHTWEIGHT AUTO-REFRESH LOOP
# ==============================================================================
if auto_refresh:
    time.sleep(15)
    st.rerun()