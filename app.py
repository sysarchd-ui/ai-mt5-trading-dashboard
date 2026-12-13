"""
Combined Top-3 Directional Strategy — 24/7 Live Streamlit Dashboard (Kinetic Edition)
Step 4 of 4 | Dark/Light Mode + Neon Telemetry + Animated Neural AI Brain Canvas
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
    page_title="AI-MT5-Trading | Combined Top-3 Live Terminal",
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
# 3. THEME STATE & VIBRANT DARK / LIGHT PALETTES
# ==============================================================================
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

with st.sidebar:
    st.markdown("## ⚡ Control Center")
    dark_mode = st.toggle("🌙 Dark Mode", value=st.session_state.dark_mode)
    st.session_state.dark_mode = dark_mode
    auto_refresh = st.toggle("🔄 Live Auto-Refresh (15s)", value=True)
    if st.button("🚀 Force Sync Now", use_container_width=True):
        st.rerun()

    st.divider()
    st.markdown("**Active Engine**")
    st.caption(
        "• **AI Brain:** Gemini 2.5 Flash\n"
        "• **Cloud Bridge:** `ai-mt5-trading`\n"
        "• **Executor:** Universal MQL5 EA\n"
        "• **Strategies:** London BO + SMC FVG (1:2 RR)"
    )

if dark_mode:
    T = {
        "bg": "#060913",
        "bg_grad": "radial-gradient(circle at 15% 10%, #111c3a 0%, #060913 55%, #090d1a 100%)",
        "card": "rgba(17, 25, 46, 0.88)",
        "card_solid": "#11192e",
        "card_alt": "#16223f",
        "border": "rgba(56, 189, 248, 0.22)",
        "text": "#f8fafc",
        "muted": "#94a3b8",
        "accent": "#38bdf8",
        "purple": "#a855f7",
        "green": "#10b981",
        "red": "#f43f5e",
        "amber": "#f59e0b",
        "pink": "#ec4899",
        "svg_bg": "#080d1a",
        "ticker_bg": "linear-gradient(90deg, rgba(16,185,129,0.14), rgba(56,189,248,0.16), rgba(168,85,247,0.14))",
    }
else:
    T = {
        "bg": "#eef4fc",
        "bg_grad": "radial-gradient(circle at 15% 10%, #dbeafe 0%, #eef4fc 55%, #f5f3ff 100%)",
        "card": "rgba(255, 255, 255, 0.92)",
        "card_solid": "#ffffff",
        "card_alt": "#f1f5f9",
        "border": "rgba(14, 165, 233, 0.24)",
        "text": "#0f172a",
        "muted": "#475569",
        "accent": "#0284c7",
        "purple": "#7c3aed",
        "green": "#059669",
        "red": "#e11d48",
        "amber": "#d97706",
        "pink": "#db2777",
        "svg_bg": "#f8fafc",
        "ticker_bg": "linear-gradient(90deg, rgba(5,150,105,0.10), rgba(2,132,199,0.12), rgba(124,58,237,0.10))",
    }

st.markdown(
    f"""
    <style>
    .stApp {{
        background: {T['bg_grad']};
        color: {T['text']};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {T['card_solid']};
        border-right: 1px solid {T['border']};
    }}
    section[data-testid="stSidebar"] * {{
        color: {T['text']} !important;
    }}
    @keyframes pulseBeacon {{
        0%, 100% {{ transform: scale(1); opacity: 1; box-shadow: 0 0 0 0 rgba(16,185,129,0.7); }}
        50% {{ transform: scale(1.2); opacity: 0.85; box-shadow: 0 0 0 8px rgba(16,185,129,0); }}
    }}
    @keyframes tickerScroll {{
        0% {{ transform: translateX(0%); }}
        100% {{ transform: translateX(-50%); }}
    }}
    @keyframes gradientShift {{
        0% {{ background-position: 0% 50%; }}
        50% {{ background-position: 100% 50%; }}
        100% {{ background-position: 0% 50%; }}
    }}
    .live-dot {{
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: {T['green']};
        margin-right: 8px;
        animation: pulseBeacon 1.6s infinite;
    }}
    .ticker-wrap {{
        width: 100%;
        overflow: hidden;
        background: {T['ticker_bg']};
        border: 1px solid {T['border']};
        border-radius: 12px;
        padding: 8px 0;
        margin-bottom: 14px;
        white-space: nowrap;
    }}
    .ticker-track {{
        display: inline-block;
        animation: tickerScroll 26s linear infinite;
        font-size: 0.86rem;
        font-weight: 600;
        color: {T['text']};
    }}
    .ticker-wrap:hover .ticker-track {{
        animation-play-state: paused;
    }}
    .kpi-card {{
        position: relative;
        background: {T['card']};
        backdrop-filter: blur(10px);
        border: 1px solid {T['border']};
        border-radius: 16px;
        padding: 16px 18px;
        margin-bottom: 12px;
        overflow: hidden;
        transition: transform 0.22s ease, box-shadow 0.22s ease;
        box-shadow: 0 6px 20px rgba(0,0,0,0.12);
    }}
    .kpi-card:hover {{
        transform: translateY(-3px);
        box-shadow: 0 10px 26px rgba(56, 189, 248, 0.18);
    }}
    .kpi-bar {{
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 4px;
        background-size: 200% 200%;
        animation: gradientShift 4s ease infinite;
    }}
    .kpi-label {{
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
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
        background: {T['card_alt']};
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
        border: 1px solid {T['border']};
        border-radius: 14px;
        padding: 15px 17px;
        margin-bottom: 10px;
        box-shadow: 0 6px 18px rgba(0,0,0,0.1);
        transition: transform 0.2s ease;
    }}
    .pair-card:hover {{
        transform: translateY(-2px);
    }}
    .badge {{
        display: inline-block;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        color: #ffffff;
    }}
    .section-title {{
        font-size: 1.15rem;
        font-weight: 800;
        color: {T['text']};
        margin: 16px 0 10px 0;
        letter-spacing: 0.01em;
    }}
    .trade-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: {T['card']};
        border: 1px solid {T['border']};
        border-radius: 12px;
        padding: 10px 14px;
        margin-bottom: 8px;
        font-size: 0.86rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 4. KINETIC NEURAL "AI BRAIN & SIGNAL BUBBLES" VISUALIZER (CANVAS + SVG)
# ==============================================================================
def render_ai_brain_visualizer(brain_state: dict, signal_data: dict, theme: dict) -> str:
    active = str(brain_state.get("active_stage", "standby")).lower()
    completed = [str(s).lower() for s in (brain_state.get("completed_stages") or [])]
    status_msg = str(brain_state.get("status_message", "Waiting for AI Scanner..."))
    stats = brain_state.get("stats") or {}
    regime = str(signal_data.get("market_regime", "WAITING"))
    updated = str(brain_state.get("updated_utc", "--"))

    # Each stage bubble has its own vibrant signature color
    stages = [
        {"id": "scanner",    "label": "Metal & FX",    "sub": "Scanner",   "x": 165, "y": 84,  "col": "#06b6d4"},
        {"id": "volatility", "label": "Volatility",    "sub": "Filter",    "x": 460, "y": 54,  "col": "#a855f7"},
        {"id": "news",       "label": "News Guard",    "sub": "Calendar",  "x": 755, "y": 84,  "col": "#f59e0b"},
        {"id": "selector",   "label": "Pair Selector", "sub": "Gemini AI", "x": 755, "y": 278, "col": "#10b981"},
        {"id": "risk",       "label": "Risk Engine",   "sub": "1:2 RR",    "x": 460, "y": 308, "col": "#f43f5e"},
        {"id": "executor",   "label": "MT5 Executor",  "sub": "Live EA",   "x": 165, "y": 278, "col": "#3b82f6"},
    ]

    cx, cy = 460, 181
    paths_svg = []
    nodes_svg = []

    # Outer ring connections between sequential agent bubbles (handoff arcs)
    for idx in range(len(stages)):
        a = stages[idx]
        b = stages[(idx + 1) % len(stages)]
        ring_id = f"ringPath_{idx}"
        paths_svg.append(
            f'<path id="{ring_id}" d="M {a["x"]} {a["y"]} Q {(a["x"]+b["x"])//2} {(a["y"]+b["y"])//2 - 12} {b["x"]} {b["y"]}" '
            f'stroke="{a["col"]}" stroke-opacity="0.28" stroke-width="1.6" stroke-dasharray="4 6" fill="none" class="flow-line"/>'
        )
        paths_svg.append(
            f'<circle r="3.5" fill="{b["col"]}" filter="url(#glow)">'
            f'<animateMotion dur="3.2s" begin="{idx * 0.45:.2f}s" repeatCount="indefinite">'
            f'<mpath href="#{ring_id}"/>'
            f'</animateMotion>'
            f'</circle>'
        )

    for idx, s in enumerate(stages):
        sid = s["id"]
        scol = s["col"]
        is_active = (active == sid)
        is_done = (sid in completed)
        is_standby = (active == "standby")

        if is_active:
            fill = scol
            stroke = "#ffffff"
            txt_col = "#ffffff"
            sub_col = "rgba(255,255,255,0.9)"
            cls = "active-bubble"
            line_opacity = "0.95"
            line_w = "2.8"
            dur = "1.1s"
        elif is_done:
            fill = theme["card_alt"]
            stroke = scol
            txt_col = theme["text"]
            sub_col = scol
            cls = "done-bubble"
            line_opacity = "0.75"
            line_w = "2.2"
            dur = "2.0s"
        else:
            fill = theme["card_solid"]
            stroke = scol
            txt_col = theme["text"]
            sub_col = theme["muted"]
            cls = "idle-bubble"
            line_opacity = "0.42"
            line_w = "1.6"
            dur = "3.4s"

        pid = f"sigPath_{idx}"
        paths_svg.append(
            f'<path id="{pid}" d="M {cx} {cy} L {s["x"]} {s["y"]}" '
            f'stroke="{scol}" stroke-width="{line_w}" stroke-dasharray="6 6" '
            f'stroke-opacity="{line_opacity}" fill="none" class="flow-line"/>'
        )
        # Dual signal pulses (outbound + return pulse)
        paths_svg.append(
            f'<circle r="5.5" fill="{scol}" filter="url(#glow)">'
            f'<animateMotion dur="{dur}" begin="{idx * 0.2:.2f}s" repeatCount="indefinite">'
            f'<mpath href="#{pid}"/>'
            f'</animateMotion>'
            f'</circle>'
        )
        if is_active or is_done:
            paths_svg.append(
                f'<circle r="3.5" fill="#ffffff" filter="url(#glow)">'
                f'<animateMotion dur="{dur}" begin="{idx * 0.2 + 0.55:.2f}s" repeatCount="indefinite" keyPoints="1;0" keyTimes="0;1">'
                f'<mpath href="#{pid}"/>'
                f'</animateMotion>'
                f'</circle>'
            )

        nodes_svg.append(
            f'<g class="{cls}" style="--glow:{scol};">'
            f'<rect x="{s["x"] - 76}" y="{s["y"] - 31}" width="152" height="62" rx="31" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="2.2" />'
            f'<circle cx="{s["x"] - 54}" cy="{s["y"]}" r="5" fill="{"#ffffff" if is_active else scol}" />'
            f'<text x="{s["x"] + 6}" y="{s["y"] - 6}" text-anchor="middle" '
            f'font-size="13.5" font-weight="800" fill="{txt_col}">{s["label"]}</text>'
            f'<text x="{s["x"] + 6}" y="{s["y"] + 14}" text-anchor="middle" '
            f'font-size="11.5" font-weight="600" fill="{sub_col}">{s["sub"]}</text>'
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
        position: relative;
        background: {theme['svg_bg']};
        border: 1px solid {theme['border']};
        border-radius: 18px;
        padding: 14px 16px 12px 16px;
        color: {theme['text']};
        overflow: hidden;
        box-shadow: 0 10px 30px rgba(0,0,0,0.18);
      }}
      #neuralBg {{
        position: absolute;
        top: 0; left: 0;
        width: 100%; height: 100%;
        z-index: 0;
        opacity: 0.48;
        pointer-events: none;
      }}
      .brain-content {{
        position: relative;
        z-index: 1;
      }}
      .brain-hdr {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 4px;
      }}
      .brain-title {{
        font-size: 16px;
        font-weight: 800;
        background: linear-gradient(90deg, {theme['accent']}, {theme['purple']}, {theme['green']});
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
      }}
      .brain-meta {{
        font-size: 12px;
        color: {theme['muted']};
      }}
      .status-bar {{
        background: {theme['card_alt']};
        border: 1px solid {theme['border']};
        border-radius: 10px;
        padding: 8px 14px;
        font-size: 13px;
        margin-top: 4px;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
      }}
      @keyframes dashFlow {{
        to {{ stroke-dashoffset: -24; }}
      }}
      .flow-line {{
        animation: dashFlow 1.1s linear infinite;
      }}
      @keyframes spinSlow {{
        from {{ transform: rotate(0deg); }}
        to {{ transform: rotate(360deg); }}
      }}
      @keyframes spinRev {{
        from {{ transform: rotate(360deg); }}
        to {{ transform: rotate(0deg); }}
      }}
      @keyframes brainPulse {{
        0%, 100% {{ transform: scale(1); }}
        50% {{ transform: scale(1.06); }}
      }}
      .orbit-1 {{
        transform-origin: {cx}px {cy}px;
        animation: spinSlow 14s linear infinite;
      }}
      .orbit-2 {{
        transform-origin: {cx}px {cy}px;
        animation: spinRev 9s linear infinite;
      }}
      .brain-core {{
        transform-origin: {cx}px {cy}px;
        animation: brainPulse 2.2s ease-in-out infinite;
      }}
      @keyframes activeFloat {{
        0%, 100% {{ transform: translateY(0px); }}
        50% {{ transform: translateY(-4px); }}
      }}
      .active-bubble {{
        filter: drop-shadow(0 0 12px var(--glow));
        animation: activeFloat 1.8s ease-in-out infinite;
      }}
      .done-bubble {{
        filter: drop-shadow(0 0 6px var(--glow));
      }}
      .idle-bubble {{
        opacity: 0.92;
      }}
    </style>
    </head>
    <body>
      <div class="brain-wrap">
        <canvas id="neuralBg"></canvas>
        <div class="brain-content">
          <div class="brain-hdr">
            <div class="brain-title">🧠 AI Brain &amp; Signal Bubbles — Live Neural Pipeline</div>
            <div class="brain-meta">Regime: <b>{regime}</b> &nbsp;|&nbsp; {scanned_txt} &nbsp;|&nbsp; Sync: {updated}</div>
          </div>

          <svg viewBox="0 0 920 362" width="100%" height="316" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <filter id="glow" x="-60%" y="-60%" width="220%" height="220%">
                <feGaussianBlur stdDeviation="3.5" result="coloredBlur"/>
                <feMerge>
                  <feMergeNode in="coloredBlur"/>
                  <feMergeNode in="SourceGraphic"/>
                </feMerge>
              </filter>
              <linearGradient id="brainGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stop-color="#06b6d4"/>
                <stop offset="50%" stop-color="#6366f1"/>
                <stop offset="100%" stop-color="#a855f7"/>
              </linearGradient>
            </defs>

            {''.join(paths_svg)}

            <!-- Rotating Holographic Orbital Rings -->
            <circle cx="{cx}" cy="{cy}" r="76" fill="none" stroke="{theme['accent']}" stroke-width="1.5" stroke-dasharray="10 8" stroke-opacity="0.55" class="orbit-1"/>
            <circle cx="{cx}" cy="{cy}" r="65" fill="none" stroke="{theme['purple']}" stroke-width="1.8" stroke-dasharray="5 7" stroke-opacity="0.7" class="orbit-2"/>

            <!-- Central AI Brain Core -->
            <g class="brain-core">
              <circle cx="{cx}" cy="{cy}" r="54" fill="url(#brainGrad)" stroke="#ffffff" stroke-width="2.5" filter="url(#glow)" />
              <text x="{cx}" y="{cy - 6}" text-anchor="middle" font-size="16" font-weight="900" fill="#ffffff">AI BRAIN</text>
              <text x="{cx}" y="{cy + 14}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#e0f2fe">{active.upper()}</text>
            </g>

            {''.join(nodes_svg)}
          </svg>

          <div class="status-bar">
            <span>⚡ <b>Live Neural Status:</b> {status_msg}</span>
            <span style="color:{theme['accent']}; font-weight:700;">Active Node: {active.upper()}</span>
          </div>
        </div>
      </div>

      <script>
        (function() {{
          const canvas = document.getElementById('neuralBg');
          const ctx = canvas.getContext('2d');
          let w, h, pts = [];
          const colors = ['#06b6d4', '#a855f7', '#10b981', '#f59e0b', '#3b82f6'];

          function resize() {{
            w = canvas.width = canvas.offsetWidth;
            h = canvas.height = canvas.offsetHeight;
          }}
          window.addEventListener('resize', resize);
          resize();

          for (let i = 0; i < 34; i++) {{
            pts.push({{
              x: Math.random() * w,
              y: Math.random() * h,
              vx: (Math.random() - 0.5) * 0.7,
              vy: (Math.random() - 0.5) * 0.7,
              r: Math.random() * 2.2 + 1.2,
              c: colors[i % colors.length]
            }});
          }}

          function draw() {{
            ctx.clearRect(0, 0, w, h);
            for (let i = 0; i < pts.length; i++) {{
              const p = pts[i];
              p.x += p.vx; p.y += p.vy;
              if (p.x < 0 || p.x > w) p.vx *= -1;
              if (p.y < 0 || p.y > h) p.vy *= -1;

              ctx.beginPath();
              ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
              ctx.fillStyle = p.c;
              ctx.fill();

              for (let j = i + 1; j < pts.length; j++) {{
                const q = pts[j];
                const dist = Math.hypot(p.x - q.x, p.y - q.y);
                if (dist < 110) {{
                  ctx.beginPath();
                  ctx.moveTo(p.x, p.y);
                  ctx.lineTo(q.x, q.y);
                  ctx.strokeStyle = p.c;
                  ctx.globalAlpha = (1 - dist / 110) * 0.25;
                  ctx.lineWidth = 1;
                  ctx.stroke();
                  ctx.globalAlpha = 1;
                }}
              }}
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
regime_val = signal_data.get("market_regime", "WAITING")
selected_pairs = signal_data.get("selected_pairs") or []

# ==============================================================================
# 6. LIVE SCROLLING TICKER & HEADER
# ==============================================================================
picks_label = ", ".join(p.get("broker_symbol", "") for p in selected_pairs) if selected_pairs else "Scanning / Standby"
ticker_text = (
    f"🟢 LIVE TERMINAL: {broker} &nbsp;&nbsp;|&nbsp;&nbsp; "
    f"💰 BALANCE: {balance:,.2f} {currency} &nbsp;&nbsp;|&nbsp;&nbsp; "
    f"📈 EQUITY: {equity:,.2f} {currency} &nbsp;&nbsp;|&nbsp;&nbsp; "
    f"⚡ FLOATING P&amp;L: {float_pnl:+,.2f} {currency} &nbsp;&nbsp;|&nbsp;&nbsp; "
    f"🎯 REGIME: {regime_val} &nbsp;&nbsp;|&nbsp;&nbsp; "
    f"🤖 AI PICKS: {picks_label} &nbsp;&nbsp;|&nbsp;&nbsp; "
    f"🛡️ MAX DD: {max_dd:.2f}% &nbsp;&nbsp;|&nbsp;&nbsp; "
    f"🏆 WIN RATE: {win_rate:.1f}% &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"
)

st.markdown(
    f"<div class='ticker-wrap'><div class='ticker-track'>{ticker_text}{ticker_text}</div></div>",
    unsafe_allow_html=True,
)

h_col1, h_col2 = st.columns([3, 1])
with h_col1:
    st.markdown(
        f"<div style='display:flex; align-items:center; gap:10px;'>"
        f"<span class='live-dot'></span>"
        f"<span style='font-size:1.75rem; font-weight:900; color:{T['text']};'>Combined Top-3 Directional AI</span>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.caption(f"Broker: **{broker}** | EA Status: **{ea_status}** | Last MT5 Sync: `{telemetry.get('updated_utc', '--')}`")
with h_col2:
    badge_bg = T["green"] if regime_val == "HIGH_VOL" else (T["accent"] if regime_val == "NORMAL" else T["amber"])
    st.markdown(
        f"<div style='text-align:right; padding-top:8px;'>"
        f"<span class='badge' style='background:linear-gradient(90deg, {badge_bg}, {T['purple']}); font-size:0.86rem; padding:7px 16px;'>"
        f"REGIME: {regime_val}</span></div>",
        unsafe_allow_html=True,
    )


# ==============================================================================
# 7. COLORFUL KPI CARDS WITH ANIMATED ACCENT BARS & PROGRESS GAUGES
# ==============================================================================
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-bar' style='background:linear-gradient(90deg,{T['accent']},{T['purple']});'></div>"
        f"<div class='kpi-label'>💳 Balance</div>"
        f"<div class='kpi-value'>{balance:,.2f} <span style='font-size:0.95rem;color:{T['muted']};'>{currency}</span></div>"
        f"<div class='kpi-sub'>Leverage 1:{telemetry.get('leverage', '--')}</div></div>",
        unsafe_allow_html=True,
    )
with k2:
    eq_col = T["green"] if equity >= balance else T["red"]
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-bar' style='background:linear-gradient(90deg,{eq_col},{T['accent']});'></div>"
        f"<div class='kpi-label'>💎 Live Equity</div>"
        f"<div class='kpi-value' style='color:{eq_col};'>{equity:,.2f} <span style='font-size:0.95rem;'>{currency}</span></div>"
        f"<div class='kpi-sub'>Peak: {float(telemetry.get('peak_equity', 0.0)):,.2f} {currency}</div></div>",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-bar' style='background:linear-gradient(90deg,{T['purple']},{T['pink']});'></div>"
        f"<div class='kpi-label'>🛡️ Free Margin</div>"
        f"<div class='kpi-value'>{free_margin:,.2f} <span style='font-size:0.95rem;color:{T['muted']};'>{currency}</span></div>"
        f"<div class='kpi-sub'>Open Trades: <b>{open_count}</b></div></div>",
        unsafe_allow_html=True,
    )
with k4:
    fp_col = T["green"] if float_pnl >= 0 else T["red"]
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-bar' style='background:linear-gradient(90deg,{fp_col},{T['amber']});'></div>"
        f"<div class='kpi-label'>⚡ Floating P&amp;L</div>"
        f"<div class='kpi-value' style='color:{fp_col};'>{float_pnl:+,.2f} <span style='font-size:0.95rem;'>{currency}</span></div>"
        f"<div class='kpi-sub'>Real-time unrealized</div></div>",
        unsafe_allow_html=True,
    )

k5, k6, k7, k8 = st.columns(4)
with k5:
    rt_col = T["green"] if realized_today >= 0 else T["red"]
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-bar' style='background:linear-gradient(90deg,{rt_col},{T['green']});'></div>"
        f"<div class='kpi-label'>💰 Realized P&amp;L (Today)</div>"
        f"<div class='kpi-value' style='color:{rt_col};'>{realized_today:+,.2f} <span style='font-size:0.95rem;'>{currency}</span></div>"
        f"<div class='kpi-sub'>All-Time: <b>{realized_total:+,.2f} {currency}</b></div></div>",
        unsafe_allow_html=True,
    )
with k6:
    dd_limit = float(signal_data.get("max_daily_loss_pct", 4.0))
    dd_pct_bar = min(100.0, (curr_dd / max(dd_limit, 0.1)) * 100.0)
    dd_col = T["red"] if curr_dd >= 3.0 else (T["amber"] if curr_dd >= 1.5 else T["green"])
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
        f"<div class='kpi-card'><div class='kpi-bar' style='background:linear-gradient(90deg,{T['amber']},{T['red']});'></div>"
        f"<div class='kpi-label'>🏔️ Max Drawdown</div>"
        f"<div class='kpi-value'>{max_dd:.2f}%</div>"
        f"<div class='prog-bg'><div class='prog-fill' style='width:{mdd_bar:.1f}%; background:linear-gradient(90deg,{T['amber']},{T['red']});'></div></div>"
        f"<div class='kpi-sub'>Session peak-to-trough</div></div>",
        unsafe_allow_html=True,
    )
with k8:
    wr_col = T["green"] if win_rate >= 43.0 else T["amber"]
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-bar' style='background:linear-gradient(90deg,{T['green']},{T['accent']});'></div>"
        f"<div class='kpi-label'>🏆 Win Rate</div>"
        f"<div class='kpi-value' style='color:{wr_col};'>{win_rate:.1f}%</div>"
        f"<div class='prog-bg'><div class='prog-fill' style='width:{min(100.0, win_rate):.1f}%; background:linear-gradient(90deg,{T['accent']},{T['green']});'></div></div>"
        f"<div class='kpi-sub'>{telemetry.get('winning_trades', 0)} / {total_closed} closed trades</div></div>",
        unsafe_allow_html=True,
    )


# ==============================================================================
# 8. KINETIC NEURAL "AI BRAIN & SIGNAL BUBBLES" VISUALIZER
# ==============================================================================
components.html(render_ai_brain_visualizer(brain_state, signal_data, T), height=420)


# ==============================================================================
# 9. TODAY'S AI-SELECTED PAIRS & COLORFUL CONFIDENCE METERS
# ==============================================================================
st.markdown("<div class='section-title'>🎯 Today's AI-Selected Pairs &amp; Gemini Reasoning</div>", unsafe_allow_html=True)

ai_summary = signal_data.get("ai_summary", "Waiting for ai_scanner.py to publish the first scan...")
st.info(f"**Gemini AI Reasoning:** {ai_summary}")

if selected_pairs:
    p_cols = st.columns(len(selected_pairs))
    for idx, p in enumerate(selected_pairs):
        strat = p.get("strategy", "--")
        s_bg = T["amber"] if strat == "LONDON_BREAKOUT" else T["accent"]
        conf = float(p.get("confidence", 75))
        with p_cols[idx]:
            st.markdown(
                f"<div class='pair-card' style='border-left: 5px solid {s_bg};'>"
                f"<div style='display:flex; justify-content:space-between; align-items:center;'>"
                f"<span style='font-size:1.2rem; font-weight:800;'>{p.get('broker_symbol', '--')}</span>"
                f"<span class='badge' style='background:{s_bg};'>{strat}</span>"
                f"</div>"
                f"<div style='font-size:0.84rem; color:{T['muted']}; margin:8px 0 4px 0;'>"
                f"Risk: <b style='color:{T['text']};'>{p.get('risk_pct', 1.0)}%</b> &nbsp;|&nbsp; "
                f"AI Confidence: <b style='color:{T['green']};'>{conf:.0f}%</b></div>"
                f"<div class='prog-bg' style='margin-bottom:8px;'>"
                f"<div class='prog-fill' style='width:{min(100.0, conf):.0f}%; background:linear-gradient(90deg,{s_bg},{T['green']});'></div>"
                f"</div>"
                f"<div style='font-size:0.87rem;'>{p.get('reasoning', '')}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
else:
    st.warning("No active pairs selected right now (either standing aside for Low-Volatility Chop or waiting for scan).")


# ==============================================================================
# 10. COLOR-CODED OPEN TRADES & RECENT CLOSED HISTORY
# ==============================================================================
t_col1, t_col2 = st.columns([1.3, 1])

with t_col1:
    st.markdown("<div class='section-title'>📈 Current Open Trades</div>", unsafe_allow_html=True)
    open_trades = telemetry.get("open_trades") or []
    if open_trades:
        for tr in open_trades:
            prof = float(tr.get("profit", 0.0))
            p_col = T["green"] if prof >= 0 else T["red"]
            d_col = T["green"] if tr.get("direction") == "BUY" else T["red"]
            st.markdown(
                f"<div class='trade-row'>"
                f"<div><b>{tr.get('symbol')}</b> "
                f"<span class='badge' style='background:{d_col}; padding:2px 8px; font-size:0.7rem;'>{tr.get('direction')}</span> "
                f"<span style='color:{T['muted']};'>{tr.get('lots')} lots</span><br>"
                f"<span style='font-size:0.78rem; color:{T['muted']};'>Entry: {tr.get('entry')} | SL: {tr.get('sl')} | TP: {tr.get('tp')}</span></div>"
                f"<div style='text-align:right; font-weight:800; font-size:1.05rem; color:{p_col};'>{prof:+,.2f} {currency}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
    else:
        st.caption("No open positions on MT5 right now.")

with t_col2:
    st.markdown("<div class='section-title'>🧾 Recent Closed Trades</div>", unsafe_allow_html=True)
    closed_trades = telemetry.get("recent_closed") or []
    if closed_trades:
        for cl in closed_trades[:6]:
            prof = float(cl.get("profit", 0.0))
            p_col = T["green"] if prof >= 0 else T["red"]
            d_col = T["green"] if cl.get("direction") == "BUY" else T["red"]
            st.markdown(
                f"<div class='trade-row'>"
                f"<div><b>{cl.get('symbol')}</b> "
                f"<span class='badge' style='background:{d_col}; padding:2px 8px; font-size:0.7rem;'>{cl.get('direction')}</span> "
                f"<span style='color:{T['muted']};'>{cl.get('lots')} lots</span><br>"
                f"<span style='font-size:0.76rem; color:{T['muted']};'>{cl.get('time', '')}</span></div>"
                f"<div style='text-align:right; font-weight:800; color:{p_col};'>{prof:+,.2f} {currency}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
    else:
        st.caption("No closed trade history recorded yet.")


# ==============================================================================
# 11. SCANNER PREVIEW & FOREXFACTORY NEWS CALENDAR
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
# 12. AUTO-REFRESH LOOP
# ==============================================================================
if auto_refresh:
    time.sleep(15)
    st.rerun()
