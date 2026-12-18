"""
AI Strategy Creator Module
6-Step User Flow:
1. User logs into account
2. Navigates to Strategy Creator section
3. Describes strategy in AI chatbox
4. AI previews both Bullish & Bearish scenarios with visual setup diagrams
5. User clicks Build & names the strategy
6. Strategy is generated with MT5 (.mq5) & TradingView (.pine) code + step-by-step guides
"""

import html
import json
import re
import time
import uuid
from datetime import datetime, timezone
import requests
import streamlit as st


# ==============================================================================
# 1. SECRETS & BACKEND HELPERS (ZERO BRANDING IN UI)
# ==============================================================================
DAILY_BUILD_LIMIT = 5
_AUTH_ENDPOINT = "https://identitytoolkit.googleapis.com/v1/accounts"
_AI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_DEFAULT_AI_MODEL = "gemini-2.5-flash"


def _get_secret(keys: tuple[str, ...], default: str = "") -> str:
    for k in keys:
        try:
            val = st.secrets.get(k, "")
            if val:
                return str(val).strip()
        except Exception:
            pass
    return default


def _get_ai_api_key() -> str:
    return _get_secret(("AI_API_KEY", "GEMINI_API_KEY"))


def _get_ai_model() -> str:
    return _get_secret(("AI_MODEL",), _DEFAULT_AI_MODEL)


def _get_auth_api_key() -> str:
    return _get_secret(("AUTH_API_KEY", "FIREBASE_WEB_API_KEY"))


def _discover_available_model(api_key: str) -> str:
    """Queries available models on the API key and picks the fastest active flash model."""
    cached = st.session_state.get("_resolved_ai_model")
    if cached:
        return cached
    try:
        resp = requests.get(f"{_AI_API_BASE}?key={api_key}", timeout=(8, 15))
        if resp.status_code == 200:
            models = resp.json().get("models") or []
            supported = []
            for m in models:
                methods = m.get("supportedGenerationMethods") or []
                name = str(m.get("name", "")).replace("models/", "")
                low = name.lower()
                if (
                    "generateContent" in methods
                    and name
                    and not any(bad in low for bad in ("tts", "image", "audio", "embedding", "aqa", "vision", "thinking"))
                ):
                    supported.append(name)
            # Prefer fast flash-lite / flash models first to prevent timeouts
            for pref in (
                "2.5-flash-lite",
                "3.5-flash-lite",
                "2.0-flash-lite",
                "2.5-flash",
                "2.0-flash",
                "flash-latest",
                "flash",
            ):
                matches = [n for n in supported if pref in n.lower()]
                if matches:
                    chosen = matches[0]
                    st.session_state["_resolved_ai_model"] = chosen
                    return chosen
            if supported:
                st.session_state["_resolved_ai_model"] = supported[0]
                return supported[0]
    except Exception:
        pass
    return _DEFAULT_AI_MODEL


def _build_clean_contents(messages: list[dict]) -> list[dict]:
    """Ensures contents always start with a user turn and merge consecutive same-role turns."""
    cleaned = []
    for msg in messages:
        text = str(msg.get("content", "")).strip()
        if not text:
            continue
        # Skip previous transient error strings so they never pollute context
        if text.startswith("AI engine ") or text.startswith("Could not reach the AI engine"):
            continue
        role = "user" if msg.get("role") == "user" else "model"
        if not cleaned and role != "user":
            continue
        if cleaned and cleaned[-1]["role"] == role:
            cleaned[-1]["parts"][0]["text"] += "\n\n" + text
        else:
            cleaned.append({"role": role, "parts": [{"text": text}]})
    return cleaned


def _call_ai_engine(
    system_prompt: str,
    messages: list[dict],
    expect_json: bool = False,
    max_tokens: int = 2048,
) -> tuple[bool, str]:
    """Calls the configured AI backend via REST with fast response tuning and automatic model fallback."""
    api_key = _get_ai_api_key()
    if not api_key:
        return (
            False,
            "AI engine key is not configured yet. Add `AI_API_KEY` in your app Secrets to enable AI responses.",
        )

    contents = _build_clean_contents(messages)
    if not contents:
        return False, "Please enter a strategy description first."

    override = _get_secret(("AI_MODEL",), "")
    candidates_to_try = []
    if override:
        candidates_to_try.append(override)
    if st.session_state.get("_resolved_ai_model"):
        candidates_to_try.append(st.session_state["_resolved_ai_model"])
    # Try fastest lite models first, then standard flash
    candidates_to_try.extend(["gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"])

    seen = set()
    ordered_models = [m for m in candidates_to_try if m and not (m in seen or seen.add(m))]

    last_err = "AI engine timed out. Please try again."
    discovered_tried = False

    idx = 0
    while idx < len(ordered_models):
        model = ordered_models[idx]
        idx += 1
        url = f"{_AI_API_BASE}/{model}:generateContent?key={api_key}"

        gen_cfg = {
            "temperature": 0.25 if expect_json else 0.2,
            "maxOutputTokens": max_tokens,
        }
        if expect_json:
            gen_cfg["responseMimeType"] = "application/json"
        # Disable slow internal reasoning overhead on 2.5-flash for snappy UI responses
        if "2.5-flash" in model.lower() and max_tokens <= 4096:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": gen_cfg,
        }

        try:
            resp = requests.post(url, json=payload, timeout=(10, 90))
            # If thinkingConfig is rejected by a specific model variant, retry once without it
            if resp.status_code == 400 and "thinkingConfig" in gen_cfg:
                gen_cfg.pop("thinkingConfig", None)
                resp = requests.post(url, json=payload, timeout=(10, 90))

            if resp.status_code == 404:
                last_err = "AI model not found on this API key."
                if not discovered_tried:
                    discovered_tried = True
                    st.session_state.pop("_resolved_ai_model", None)
                    found = _discover_available_model(api_key)
                    if found and found not in seen:
                        seen.add(found)
                        ordered_models.insert(idx, found)
                continue

            if resp.status_code == 429:
                last_err = "AI rate limit reached (429). Wait a few seconds and try again."
                continue

            if resp.status_code != 200:
                return False, f"AI engine returned status {resp.status_code}. Please check your API key and quota."

            st.session_state["_resolved_ai_model"] = model
            data = resp.json()
            cands = data.get("candidates") or []
            if not cands:
                return False, "AI engine returned an empty response. Please rephrase and try again."
            parts = cands[0].get("content", {}).get("parts") or []
            text = "".join(str(p.get("text", "")) for p in parts).strip()
            return (True, text) if text else (False, "AI engine returned no text. Please try again.")
        except requests.Timeout:
            last_err = "AI engine took too long to respond. Try a shorter prompt or try again."
            continue
        except Exception:
            last_err = "Could not reach the AI engine. Please check your network connection and try again."
            continue

    return False, last_err


# ==============================================================================
# 2. ACCOUNT AUTH & PER-USER CLOUD STORAGE
# ==============================================================================
def _auth_request(mode: str, email: str, password: str) -> tuple[bool, dict | str]:
    """Signs in or creates a user account via cloud Auth REST API."""
    auth_key = _get_auth_api_key()
    if not auth_key:
        return False, "Cloud account authentication key is not configured."

    action = "signInWithPassword" if mode == "login" else "signUp"
    url = f"{_AUTH_ENDPOINT}:{action}?key={auth_key}"
    try:
        resp = requests.post(
            url,
            json={"email": email.strip(), "password": password, "returnSecureToken": True},
            timeout=12,
        )
        data = resp.json()
        if resp.status_code == 200 and data.get("localId"):
            return True, {
                "uid": data["localId"],
                "email": data.get("email", email.strip()),
                "id_token": data.get("idToken", ""),
                "mode": "cloud",
            }
        err_code = str(data.get("error", {}).get("message", "UNKNOWN_ERROR"))
        friendly_map = {
            "EMAIL_NOT_FOUND": "No account found with that email.",
            "INVALID_PASSWORD": "Incorrect password.",
            "INVALID_LOGIN_CREDENTIALS": "Invalid email or password.",
            "EMAIL_EXISTS": "An account with this email already exists. Try signing in instead.",
            "WEAK_PASSWORD : Password should be at least 6 characters": "Password must be at least 6 characters.",
            "INVALID_EMAIL": "Please enter a valid email address.",
            "CONFIGURATION_NOT_FOUND": "Email/Password sign-up is not enabled yet in your Authentication console.",
            "OPERATION_NOT_ALLOWED": "Email/Password sign-in provider is disabled. Enable it in your Authentication settings.",
            "ADMIN_ONLY_OPERATION": "New user sign-ups are currently restricted in your Authentication settings.",
        }
        if err_code in friendly_map:
            return False, friendly_map[err_code]
        if "API key not valid" in err_code or "API_KEY_INVALID" in err_code:
            return False, "AUTH_API_KEY is invalid. Make sure you pasted the project Web API Key (not the AI API Key)."
        return False, f"Authentication failed ({err_code})."
    except Exception:
        return False, "Could not connect to the account service. Please try again."


def _db_url(db_base: str, path: str, id_token: str = "") -> str:
    clean = f"{db_base.rstrip('/')}/{path.lstrip('/')}.json"
    params = [f"_={int(time.time() * 1000)}"]
    if id_token:
        params.append(f"auth={id_token}")
    return f"{clean}?{'&'.join(params)}"


def _load_user_strategies(db_base: str, user: dict) -> list[dict]:
    if user.get("mode") != "cloud":
        return list(st.session_state.get("local_strategies", []))

    url = _db_url(db_base, f"users/{user['uid']}/strategies", user.get("id_token", ""))
    try:
        resp = requests.get(url, timeout=8, headers={"Cache-Control": "no-cache"})
        if resp.status_code == 200 and resp.text and resp.text != "null":
            raw = resp.json()
            if isinstance(raw, dict):
                items = list(raw.values())
                items.sort(key=lambda x: x.get("created_utc", ""), reverse=True)
                return items
    except Exception:
        pass
    return list(st.session_state.get("local_strategies", []))


def _save_user_strategy(db_base: str, user: dict, strategy: dict) -> bool:
    local_list = [s for s in st.session_state.get("local_strategies", []) if s.get("id") != strategy["id"]]
    local_list.insert(0, strategy)
    st.session_state["local_strategies"] = local_list

    if user.get("mode") != "cloud":
        return True

    url = _db_url(db_base, f"users/{user['uid']}/strategies/{strategy['id']}", user.get("id_token", ""))
    try:
        resp = requests.put(url, json=strategy, timeout=10)
        return resp.status_code == 200
    except Exception:
        return False


def _delete_user_strategy(db_base: str, user: dict, strategy_id: str) -> None:
    st.session_state["local_strategies"] = [
        s for s in st.session_state.get("local_strategies", []) if s.get("id") != strategy_id
    ]
    if user.get("mode") == "cloud":
        url = _db_url(db_base, f"users/{user['uid']}/strategies/{strategy_id}", user.get("id_token", ""))
        try:
            requests.delete(url, timeout=8)
        except Exception:
            pass


def _builds_used_today(strategies: list[dict]) -> int:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return sum(1 for s in strategies if str(s.get("created_utc", "")).startswith(today))


# ==============================================================================
# 3. PROMPTS (BLUEPRINT PREVIEW + CODE BUILDER + ERROR FIXER)
# ==============================================================================
_BLUEPRINT_SYSTEM_PROMPT = """
You are an expert quantitative trading strategy architect inside an AI Trading Dashboard.
Never mention any third-party AI model or company brand names; refer to yourself only as "AI".

The user is describing a trading strategy they want to build for MetaTrader 5 (MT5) and/or TradingView.
Every time the user sends a message, you MUST return a single valid JSON object with this exact schema:
{
  "assistant_reply": "Concise, helpful reply (2-4 sentences) confirming what you updated and asking about any missing risk/entry detail.",
  "ready_to_build": true or false,
  "missing_details": ["list of any missing critical rules, empty if ready"],
  "blueprint": {
    "summary": "1-2 sentence overview of the strategy logic.",
    "instruments": "e.g., XAUUSD, EURUSD, GBPUSD",
    "timeframe": "e.g., M15 (with H1 trend filter)",
    "session_window": "e.g., London & NY Overlap (08:00-14:00 UTC) or All Sessions",
    "risk_pct": 1.0,
    "max_daily_dd_pct": 4.0,
    "indicators": ["e.g., H1 EMA(50)", "M15 ADX(14)", "ATR(14)"],
    "bullish_scenario": {
      "trend_filter": "Exact condition confirming bullish bias",
      "entry_trigger": "Exact candle/indicator trigger to open BUY",
      "stop_loss": "Exact Stop Loss rule (mandatory, never empty)",
      "take_profit": "Exact Take Profit and/or trailing stop rule",
      "invalidation": "When to cancel or skip the long setup",
      "example_walkthrough": "Concrete 1-2 sentence numerical price example of a winning long trade"
    },
    "bearish_scenario": {
      "trend_filter": "Exact mirrored condition confirming bearish bias",
      "entry_trigger": "Exact mirrored candle/indicator trigger to open SELL",
      "stop_loss": "Exact Stop Loss rule (mandatory, never empty)",
      "take_profit": "Exact Take Profit and/or trailing stop rule",
      "invalidation": "When to cancel or skip the short setup",
      "example_walkthrough": "Concrete 1-2 sentence numerical price example of a winning short trade"
    }
  }
}

Rules:
- Always populate BOTH bullish_scenario and bearish_scenario cleanly (mirror the rules automatically if the user only describes one side).
- Enforce safe defaults when omitted (risk_pct <= 3.0, default 1.0; max_daily_dd_pct default 4.0; mandatory Stop Loss).
- Keep all rules clear, concrete, and directly codable in MQL5 and Pine Script v6.
- Return ONLY raw JSON with no markdown code fences.
""".strip()


_BUILD_SYSTEM_PROMPT = """
You are a senior MQL5 and TradingView Pine Script v6 trading systems engineer.
Never mention any third-party AI model or company brand names in code comments or strings; refer only to "AI Strategy Creator".

Given a Strategy Name, Target Platform, and validated JSON Strategy Blueprint, return ONLY a valid JSON object:
{
  "mq5_code": "Complete, compilable MQL5 Expert Advisor source code (or empty string if platform is TradingView only)",
  "pine_code": "Complete, valid TradingView Pine Script v6 strategy() source code (or empty string if platform is MT5 only)",
  "strategy_notes": ["3-5 concise bullet strings noting key inputs, recommended timeframe, and backtesting tips"]
}

Strict MQL5 Requirements (when mq5_code is requested):
- Start with `#property copyright "AI Strategy Creator"` and `#property strict`.
- Use `#include <Trade\\Trade.mqh>` and `CTrade trade;`.
- Include clean `input` parameters for Risk Percent (capped at 3.0%), Max Daily Drawdown %, Stop Loss / Take Profit / Trailing settings, Session Start/End UTC hours, and Magic Number.
- Create all indicator handles in `OnInit()` and release them in `OnDeinit()`; check `INVALID_HANDLE`.
- Check for new bar on the configured timeframe before evaluating entries so it does not spam orders every tick.
- Enforce a mandatory Stop Loss on every position and a daily equity drawdown circuit breaker.
- Normalize lot sizes against `SYMBOL_VOLUME_MIN`, `SYMBOL_VOLUME_MAX`, `SYMBOL_VOLUME_STEP`, and `SYMBOL_TRADE_TICK_VALUE`.
- Must compile cleanly with zero undeclared identifiers.

Strict Pine Script v6 Requirements (when pine_code is requested):
- Start with `//@version=6` and `strategy("<Strategy Name>", overlay=true, initial_capital=1500, default_qty_type=strategy.percent_of_equity, default_qty_value=10)`.
- Include clean `input.*()` parameters matching the blueprint (indicators, risk/SL/TP, session filter).
- Plot key indicators and clean Buy/Sell labels on the chart.
- Implement both `strategy.entry("Long", strategy.long)` and `strategy.entry("Short", strategy.short)` with `strategy.exit(...)` for Stop Loss and Take Profit / Trailing Stop.

Return ONLY raw JSON with no markdown fences.
""".strip()


_FIX_ERROR_PROMPT = """
You are an expert MQL5 and TradingView Pine Script v6 debugger.
Never mention any third-party AI model or company brand names.
You will receive source code and a compiler/editor error message.
Return ONLY the complete, corrected source code with zero markdown fences and zero commentary.
""".strip()


def _parse_json_safe(raw: str) -> dict | None:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except Exception:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(cleaned[start : end + 1])
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def _strip_code_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _safe_filename(name: str, ext: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name.strip()).strip("_")
    if not slug:
        slug = "AI_Custom_Strategy"
    return f"{slug}.{ext}"


# ==============================================================================
# 4. VISUAL SCENARIO SCHEMATICS (INLINE SVG FOR BULLISH & BEARISH PREVIEW)
# ==============================================================================
def _scenario_svg(direction: str, theme: dict) -> str:
    is_bull = direction == "bullish"
    accent = theme["profit"] if is_bull else theme["red"]
    opp = theme["red"] if is_bull else theme["profit"]
    text_col = theme["text"]
    muted = theme["muted"]
    cyan = theme["cyan"]

    if is_bull:
        return f"""
        <svg viewBox="0 0 360 120" width="100%" height="110" xmlns="http://www.w3.org/2000/svg">
          <rect x="0" y="0" width="360" height="120" rx="10" fill="rgba(2,12,30,0.35)" stroke="{theme['border']}" stroke-width="1"/>
          <line x1="20" y1="24" x2="340" y2="24" stroke="{accent}" stroke-width="1.2" stroke-dasharray="4 3"/>
          <text x="336" y="19" text-anchor="end" fill="{accent}" font-size="10" font-family="sans-serif">Take Profit / Trail</text>
          <line x1="20" y1="68" x2="340" y2="68" stroke="{cyan}" stroke-width="1.2" stroke-dasharray="3 3"/>
          <text x="336" y="63" text-anchor="end" fill="{cyan}" font-size="10" font-family="sans-serif">BUY Trigger</text>
          <line x1="20" y1="98" x2="340" y2="98" stroke="{opp}" stroke-width="1.2" stroke-dasharray="4 3"/>
          <text x="336" y="111" text-anchor="end" fill="{opp}" font-size="10" font-family="sans-serif">Stop Loss</text>
          <path d="M 24 94 Q 110 86 190 66 T 320 34" fill="none" stroke="{muted}" stroke-width="1.4" opacity="0.65"/>
          <rect x="48" y="76" width="10" height="14" rx="2" fill="{opp}"/>
          <rect x="76" y="80" width="10" height="12" rx="2" fill="{opp}"/>
          <rect x="104" y="74" width="10" height="16" rx="2" fill="{accent}"/>
          <rect x="132" y="60" width="12" height="22" rx="2" fill="{accent}"/>
          <circle cx="138" cy="68" r="4" fill="{cyan}" stroke="{text_col}" stroke-width="1"/>
          <rect x="164" y="48" width="10" height="18" rx="2" fill="{accent}"/>
          <rect x="192" y="34" width="10" height="20" rx="2" fill="{accent}"/>
          <rect x="220" y="24" width="10" height="16" rx="2" fill="{accent}"/>
        </svg>
        """
    return f"""
    <svg viewBox="0 0 360 120" width="100%" height="110" xmlns="http://www.w3.org/2000/svg">
      <rect x="0" y="0" width="360" height="120" rx="10" fill="rgba(2,12,30,0.35)" stroke="{theme['border']}" stroke-width="1"/>
      <line x1="20" y1="22" x2="340" y2="22" stroke="{opp}" stroke-width="1.2" stroke-dasharray="4 3"/>
      <text x="336" y="17" text-anchor="end" fill="{opp}" font-size="10" font-family="sans-serif">Stop Loss</text>
      <line x1="20" y1="54" x2="340" y2="54" stroke="{cyan}" stroke-width="1.2" stroke-dasharray="3 3"/>
      <text x="336" y="49" text-anchor="end" fill="{cyan}" font-size="10" font-family="sans-serif">SELL Trigger</text>
      <line x1="20" y1="98" x2="340" y2="98" stroke="{accent}" stroke-width="1.2" stroke-dasharray="4 3"/>
      <text x="336" y="111" text-anchor="end" fill="{accent}" font-size="10" font-family="sans-serif">Take Profit / Trail</text>
      <path d="M 24 28 Q 110 36 190 56 T 320 88" fill="none" stroke="{muted}" stroke-width="1.4" opacity="0.65"/>
      <rect x="48" y="30" width="10" height="14" rx="2" fill="{opp}"/>
      <rect x="76" y="28" width="10" height="12" rx="2" fill="{opp}"/>
      <rect x="104" y="32" width="10" height="16" rx="2" fill="{accent}"/>
      <rect x="132" y="42" width="12" height="22" rx="2" fill="{accent}"/>
      <circle cx="138" cy="54" r="4" fill="{cyan}" stroke="{text_col}" stroke-width="1"/>
      <rect x="164" y="56" width="10" height="18" rx="2" fill="{accent}"/>
      <rect x="192" y="68" width="10" height="20" rx="2" fill="{accent}"/>
      <rect x="220" y="82" width="10" height="16" rx="2" fill="{accent}"/>
    </svg>
    """


def _render_scenario_card(title: str, direction: str, data: dict, theme: dict) -> None:
    is_bull = direction == "bullish"
    accent = theme["profit"] if is_bull else theme["red"]
    badge = "LONG / BUY" if is_bull else "SHORT / SELL"

    def _esc(key: str) -> str:
        return html.escape(str(data.get(key, "Not specified yet.")))

    svg = _scenario_svg(direction, theme)
    st.markdown(
        f"""
        <div style="background:{theme['card']}; border:1px solid {accent}; border-radius:16px; padding:16px; margin-bottom:12px;">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
            <span style="font-size:1.05rem; font-weight:800; color:{theme['text']};">{title}</span>
            <span style="background:{accent}; color:#020712; font-weight:800; font-size:0.72rem; padding:3px 10px; border-radius:999px;">{badge}</span>
          </div>
          {svg}
          <div style="margin-top:10px; font-size:0.84rem; line-height:1.55; color:{theme['text']};">
            <div style="margin-bottom:6px;"><b style="color:{theme['cyan']};">Trend Filter:</b> {_esc('trend_filter')}</div>
            <div style="margin-bottom:6px;"><b style="color:{accent};">Entry Trigger:</b> {_esc('entry_trigger')}</div>
            <div style="margin-bottom:6px;"><b style="color:{theme['red']};">Stop Loss:</b> {_esc('stop_loss')}</div>
            <div style="margin-bottom:6px;"><b style="color:{theme['gold']};">Take Profit / Exit:</b> {_esc('take_profit')}</div>
            <div style="margin-bottom:6px;"><b style="color:{theme['muted']};">Invalidation:</b> {_esc('invalidation')}</div>
            <div style="padding:8px 10px; border-radius:10px; background:rgba(0,212,255,0.08); border-left:3px solid {accent}; margin-top:8px;">
              <b>Example Walkthrough:</b> {_esc('example_walkthrough')}
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# 5. SETUP GUIDES & STRATEGY OUTPUT RENDERER (STEP 6)
# ==============================================================================
def _render_built_strategy_card(strategy: dict, theme: dict, db_base: str, user: dict, key_prefix: str) -> None:
    name = strategy.get("name", "Custom Strategy")
    platform = strategy.get("platform", "Both MT5 & TradingView")
    mq5_code = strategy.get("mq5_code", "")
    pine_code = strategy.get("pine_code", "")
    notes = strategy.get("strategy_notes") or []
    created = strategy.get("created_utc", "")

    st.markdown(
        f"""
        <div style="background:{theme['card']}; border:1px solid {theme['border_gold']}; border-radius:16px; padding:16px; margin-bottom:14px;">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
            <div>
              <div style="font-size:1.15rem; font-weight:800; color:{theme['text']};">🤖 {html.escape(name)}</div>
              <div style="font-size:0.8rem; color:{theme['muted']};">Target: {html.escape(platform)} · Built: {html.escape(created)}</div>
            </div>
            <span style="background:rgba(52,211,153,0.18); color:{theme['profit']}; border:1px solid {theme['profit']}; padding:4px 12px; border-radius:999px; font-size:0.75rem; font-weight:700;">READY TO DEPLOY</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.warning(
        "Always test newly built strategies in **MT5 Strategy Tester** or **TradingView Strategy Tester** on a **Demo account** before risking live capital."
    )

    if notes:
        st.markdown("**Key Strategy Notes**")
        for n in notes:
            st.markdown(f"- {n}")

    # Download & Code Viewers
    dl_cols = st.columns(2)
    if mq5_code:
        with dl_cols[0]:
            st.download_button(
                label=f"⬇️ Download MT5 EA ({_safe_filename(name, 'mq5')})",
                data=mq5_code,
                file_name=_safe_filename(name, "mq5"),
                mime="text/plain",
                use_container_width=True,
                key=f"{key_prefix}_dl_mq5",
            )
    if pine_code:
        with dl_cols[1 if mq5_code else 0]:
            st.download_button(
                label=f"⬇️ Download TradingView Script ({_safe_filename(name, 'pine')})",
                data=pine_code,
                file_name=_safe_filename(name, "pine"),
                mime="text/plain",
                use_container_width=True,
                key=f"{key_prefix}_dl_pine",
            )

    code_tabs = []
    if mq5_code:
        code_tabs.append("MT5 (.mq5) Code & Guide")
    if pine_code:
        code_tabs.append("TradingView (.pine) Code & Guide")

    if code_tabs:
        tabs = st.tabs(code_tabs)
        idx = 0
        if mq5_code:
            with tabs[idx]:
                st.markdown(
                    f"""
                    **How to Apply `{_safe_filename(name, 'mq5')}` to MetaTrader 5**
                    1. Click **Download MT5 EA** above to save `{_safe_filename(name, 'mq5')}`.
                    2. Open **MetaTrader 5** → press **`F4`** (or click **Tools → MetaQuotes Language Editor**).
                    3. In MT5, click **File → Open Data Folder** → open **`MQL5/Experts/`** and move the downloaded `.mq5` file inside.
                    4. Back in MetaEditor, open the file and press **`F7`** (**Compile**) — confirm **0 errors** in the bottom log.
                    5. In MT5, right-click **Expert Advisors** in the Navigator → **Refresh**, then drag **`{name}`** onto your chosen chart and enable **Algo Trading**.
                    6. Run a quick backtest in **View → Strategy Tester (`Ctrl+R`)** on Demo first.
                    """
                )
                with st.expander("View / Copy MQL5 Source Code", expanded=False):
                    st.code(mq5_code, language="cpp")

                with st.expander("🛠️ Got a MetaEditor Compile Error? Fix with AI", expanded=False):
                    err_txt = st.text_area(
                        "Paste the MetaEditor error line(s) here",
                        key=f"{key_prefix}_mq5_err",
                        height=90,
                        placeholder="e.g. 'OnTick' - undeclared identifier (line 142, col 12)",
                    )
                    if st.button("Auto-Fix MT5 Code with AI", key=f"{key_prefix}_fix_mq5"):
                        if err_txt.strip():
                            with st.spinner("AI is patching your MT5 code..."):
                                ok, fixed = _call_ai_engine(
                                    _FIX_ERROR_PROMPT,
                                    [
                                        {
                                            "role": "user",
                                            "content": f"Platform: MQL5\nError:\n{err_txt}\n\nCode:\n{mq5_code}",
                                        }
                                    ],
                                    expect_json=False,
                                    max_tokens=8192,
                                )
                            if ok:
                                strategy["mq5_code"] = _strip_code_fences(fixed)
                                _save_user_strategy(db_base, user, strategy)
                                st.success("MT5 code patched and saved! Re-download the updated `.mq5` file above.")
                                st.rerun()
                            else:
                                st.error(fixed)
                        else:
                            st.info("Paste the compiler error text first.")
            idx += 1

        if pine_code:
            with tabs[idx]:
                st.markdown(
                    f"""
                    **How to Apply `{name}` to TradingView**
                    1. Copy the Pine Script v6 code below (or click **Download TradingView Script**).
                    2. Open any chart on **TradingView** and click **Pine Editor** at the bottom of the screen.
                    3. Select all existing text in the editor, delete it, and **paste** your new strategy code.
                    4. Click **Save**, name it **`{name}`**, and click **Add to Chart**.
                    5. Open the **Strategy Tester** tab at the bottom to inspect net profit, win rate, profit factor, and drawdown across historical bars.
                    6. To receive live alerts, click the **Alerts (⏰)** icon → select **`{name}`** as the condition.
                    """
                )
                with st.expander("View / Copy Pine Script v6 Code", expanded=False):
                    st.code(pine_code, language="javascript")

                with st.expander("🛠️ Got a Pine Editor Error? Fix with AI", expanded=False):
                    p_err = st.text_area(
                        "Paste the TradingView Pine Editor error here",
                        key=f"{key_prefix}_pine_err",
                        height=90,
                        placeholder="e.g. Line 48: Cannot call 'ta.ema' with argument...",
                    )
                    if st.button("Auto-Fix Pine Script with AI", key=f"{key_prefix}_fix_pine"):
                        if p_err.strip():
                            with st.spinner("AI is patching your Pine Script..."):
                                ok, fixed = _call_ai_engine(
                                    _FIX_ERROR_PROMPT,
                                    [
                                        {
                                            "role": "user",
                                            "content": f"Platform: TradingView Pine Script v6\nError:\n{p_err}\n\nCode:\n{pine_code}",
                                        }
                                    ],
                                    expect_json=False,
                                    max_tokens=8192,
                                )
                            if ok:
                                strategy["pine_code"] = _strip_code_fences(fixed)
                                _save_user_strategy(db_base, user, strategy)
                                st.success("Pine Script patched and saved! Copy or download the updated code above.")
                                st.rerun()
                            else:
                                st.error(fixed)
                        else:
                            st.info("Paste the Pine Editor error text first.")


# ==============================================================================
# 6. STEP 1: ACCOUNT LOGIN GATE
# ==============================================================================
def ensure_authenticated(theme: dict) -> dict | None:
    user = st.session_state.get("auth_user")
    if user:
        return user

    st.markdown(
        f"""
        <div style="background:{theme['card']}; border:1px solid {theme['border']}; border-radius:18px; padding:22px; max-width:540px; margin:16px auto;">
          <div style="font-size:1.35rem; font-weight:800; color:{theme['text']}; margin-bottom:4px;">🔐 Account Sign In</div>
          <div style="font-size:0.86rem; color:{theme['muted']};">Sign in once to access both your Live Terminal and AI Strategy Creator.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, center, _ = st.columns([1, 2, 1])
    with center:
        has_auth = bool(_get_auth_api_key())
        if has_auth:
            t_in, t_up = st.tabs(["Sign In", "Create Account"])
            with t_in:
                with st.form("sc_login_form"):
                    email = st.text_input("Email", placeholder="you@example.com")
                    pwd = st.text_input("Password", type="password", placeholder="••••••••")
                    if st.form_submit_button("Sign In", use_container_width=True, type="primary"):
                        if not email.strip() or not pwd:
                            st.error("Please enter both email and password.")
                        else:
                            ok, res = _auth_request("login", email, pwd)
                            if ok and isinstance(res, dict):
                                st.session_state["auth_user"] = res
                                st.rerun()
                            else:
                                st.error(str(res))

            with t_up:
                with st.form("sc_signup_form"):
                    new_email = st.text_input("Email", placeholder="you@example.com", key="su_email")
                    new_pwd = st.text_input("Password (min 6 chars)", type="password", key="su_pwd")
                    confirm_pwd = st.text_input("Confirm Password", type="password", key="su_pwd2")
                    if st.form_submit_button("Create Account", use_container_width=True, type="primary"):
                        if not new_email.strip() or len(new_pwd) < 6:
                            st.error("Enter a valid email and a password of at least 6 characters.")
                        elif new_pwd != confirm_pwd:
                            st.error("Passwords do not match.")
                        else:
                            ok, res = _auth_request("signup", new_email, new_pwd)
                            if ok and isinstance(res, dict):
                                st.session_state["auth_user"] = res
                                st.success("Account created! Loading your Strategy Creator...")
                                st.rerun()
                            else:
                                st.error(str(res))
        else:
            st.info(
                "Cloud account authentication (`AUTH_API_KEY`) is not yet configured in App Secrets. "
                "You can enter a workspace email below to use **Local Session Mode** right now."
            )
            with st.form("sc_local_login"):
                local_email = st.text_input("Your Email / Username", value="trader@local")
                if st.form_submit_button("Continue to Dashboard", use_container_width=True, type="primary"):
                    st.session_state["auth_user"] = {
                        "uid": "local_" + re.sub(r"[^a-z0-9]", "", local_email.lower())[:16],
                        "email": local_email.strip() or "trader@local",
                        "id_token": "",
                        "mode": "local",
                    }
                    st.rerun()

    return None


# ==============================================================================
# 7. MAIN ENTRY POINT CALLED BY app.py
# ==============================================================================
def sign_out_user() -> None:
    for k in ("auth_user", "sc_messages", "sc_blueprint", "sc_missing", "sc_ready", "sc_last_built", "local_strategies"):
        st.session_state.pop(k, None)
    st.session_state["active_page"] = "📡 Live Terminal"
    st.rerun()


def render_strategy_creator(theme: dict, db_base: str, user: dict | None = None) -> None:
    if not user:
        user = ensure_authenticated(theme)
        if not user:
            return

    st.markdown(
        f"<div style='font-size:1.8rem; font-weight:800; color:{theme['text']};'>🛠️ AI Strategy Creator</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Describe your strategy → Preview Bullish & Bearish scenarios → Build for MT5 & TradingView"
    )

    # Initialize chat & blueprint state
    if "sc_messages" not in st.session_state:
        st.session_state["sc_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Tell me how you want your trading strategy to work — include your preferred pair(s), "
                    "timeframe, entry indicators or price-action rules, and how you want to manage Stop Loss & Take Profit. "
                    "I will preview both the **Bullish** and **Bearish** scenarios before you build it."
                ),
            }
        ]
    if "sc_blueprint" not in st.session_state:
        st.session_state["sc_blueprint"] = None
    if "sc_missing" not in st.session_state:
        st.session_state["sc_missing"] = []
    if "sc_ready" not in st.session_state:
        st.session_state["sc_ready"] = False

    saved_strategies = _load_user_strategies(db_base, user)
    builds_today = _builds_used_today(saved_strategies)

    tab_create, tab_saved = st.tabs(
        [f"✨ Create Strategy ({DAILY_BUILD_LIMIT - builds_today} builds left today)", f"📚 My Strategies ({len(saved_strategies)})"]
    )

    # ------------------------------------------------------------------
    # TAB 1: CHAT -> PREVIEW -> BUILD -> EXPORT & GUIDE
    # ------------------------------------------------------------------
    with tab_create:
        # Quick starter templates for beginners
        st.markdown(
            f"<div style='font-size:0.82rem; color:{theme['muted']}; margin-bottom:6px;'>Quick-start ideas (or type your own below):</div>",
            unsafe_allow_html=True,
        )
        q1, q2, q3, q4 = st.columns([2, 2, 2, 1])
        starter_prompt = None
        if q1.button("Gold London Breakout", use_container_width=True):
            starter_prompt = (
                "Create an M15 London Asian-Range Breakout strategy for XAUUSD during 08:00-14:00 UTC. "
                "Only trade with H1 EMA(50) trend and ADX(14) > 20. Risk 1% per trade, Stop Loss at opposite range edge, "
                "move SL to breakeven at 1:1 and trail by 1R."
            )
        if q2.button("EMA Pullback + RSI", use_container_width=True):
            starter_prompt = (
                "Create an M15 trend-pullback strategy for EURUSD and GBPUSD using EMA(50) and EMA(200) for trend, "
                "entering when price pulls back to EMA(50) with RSI(14) crossing back above 45 for longs (below 55 for shorts). "
                "Risk 1% per trade, Stop Loss 1.5x ATR, Take Profit 2.5x ATR."
            )
        if q3.button("SMC Sweep + FVG", use_container_width=True):
            starter_prompt = (
                "Create an M15 Smart Money Concepts strategy for GBPCHF and GBPCAD that waits for a liquidity sweep "
                "of the previous swing high/low followed by a Fair Value Gap in the H1 EMA(50) trend direction. "
                "Risk 1% per trade, Stop Loss beyond the sweep wick, 1:2.5 Risk-to-Reward."
            )
        if q4.button("Reset Chat", use_container_width=True):
            st.session_state["sc_messages"] = st.session_state["sc_messages"][:1]
            st.session_state["sc_blueprint"] = None
            st.session_state["sc_missing"] = []
            st.session_state["sc_ready"] = False
            st.session_state.pop("sc_last_built", None)
            st.rerun()

        # Chat history container
        chat_box = st.container(height=340)
        with chat_box:
            for msg in st.session_state["sc_messages"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        user_input = st.chat_input("Describe your trading strategy or request changes to the preview...")
        prompt_to_send = starter_prompt or user_input

        if prompt_to_send:
            st.session_state["sc_messages"].append({"role": "user", "content": prompt_to_send})
            with st.spinner("AI is analyzing your rules and updating Bullish & Bearish previews..."):
                ok, raw_resp = _call_ai_engine(
                    _BLUEPRINT_SYSTEM_PROMPT,
                    st.session_state["sc_messages"],
                    expect_json=True,
                )
            if ok:
                parsed = _parse_json_safe(raw_resp)
                if parsed and isinstance(parsed.get("blueprint"), dict):
                    st.session_state["sc_messages"].append(
                        {"role": "assistant", "content": parsed.get("assistant_reply", "Strategy preview updated below.")}
                    )
                    st.session_state["sc_blueprint"] = parsed["blueprint"]
                    st.session_state["sc_missing"] = parsed.get("missing_details") or []
                    st.session_state["sc_ready"] = bool(parsed.get("ready_to_build", True))
                else:
                    st.session_state["sc_messages"].append(
                        {"role": "assistant", "content": raw_resp}
                    )
            else:
                st.session_state["sc_messages"].append({"role": "assistant", "content": raw_resp})
            st.rerun()

        # STEP 4: BULLISH & BEARISH SCENARIO PREVIEW
        bp = st.session_state.get("sc_blueprint")
        if bp:
            st.divider()
            st.markdown(
                f"<div style='font-size:1.25rem; font-weight:800; color:{theme['text']}; margin-bottom:6px;'>"
                f"👁️ Strategy Preview — Bullish &amp; Bearish Scenarios</div>",
                unsafe_allow_html=True,
            )
            st.caption(bp.get("summary", ""))

            # Metadata strip
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Instruments", str(bp.get("instruments", "--")))
            m2.metric("Timeframe", str(bp.get("timeframe", "--")))
            m3.metric("Risk / Trade", f"{min(float(bp.get('risk_pct', 1.0)), 3.0):.2f}%")
            m4.metric("Daily DD Cap", f"{float(bp.get('max_daily_dd_pct', 4.0)):.1f}%")

            ind_list = bp.get("indicators") or []
            if ind_list:
                st.caption(f"**Indicators:** {', '.join(str(i) for i in ind_list)} · **Session:** {bp.get('session_window', 'All Sessions')}")

            missing = st.session_state.get("sc_missing") or []
            if missing:
                st.info("Optional refinements you can mention in the chat before building: " + " · ".join(missing))

            col_bull, col_bear = st.columns(2)
            with col_bull:
                _render_scenario_card("📈 Bullish Scenario", "bullish", bp.get("bullish_scenario") or {}, theme)
            with col_bear:
                _render_scenario_card("📉 Bearish Scenario", "bearish", bp.get("bearish_scenario") or {}, theme)

            # STEP 5: BUILD & NAME THE STRATEGY
            st.markdown(
                f"<div style='font-size:1.15rem; font-weight:800; color:{theme['text']}; margin-top:8px; margin-bottom:6px;'>"
                f"🔨 Satisfied with the Preview? Build Your Strategy</div>",
                unsafe_allow_html=True,
            )
            with st.form("sc_build_form"):
                b1, b2 = st.columns([2, 2])
                strat_name = b1.text_input("Strategy Name", placeholder="e.g., London Gold Trend Breakout v1")
                platform = b2.selectbox(
                    "Target Platform",
                    ["Both MT5 & TradingView", "MT5 (.mq5) Only", "TradingView (Pine Script v6) Only"],
                )
                build_clicked = st.form_submit_button("🔨 Build Strategy", type="primary", use_container_width=True)

            if build_clicked:
                if builds_today >= DAILY_BUILD_LIMIT:
                    st.error(f"Daily build limit reached ({DAILY_BUILD_LIMIT}/day). Please try again tomorrow.")
                elif not strat_name.strip():
                    st.error("Please enter a name for your strategy before building.")
                else:
                    # Enforce hard-coded safety caps on blueprint copy
                    safe_bp = dict(bp)
                    safe_bp["risk_pct"] = min(max(float(safe_bp.get("risk_pct", 1.0)), 0.1), 3.0)
                    safe_bp["max_daily_dd_pct"] = min(max(float(safe_bp.get("max_daily_dd_pct", 4.0)), 1.0), 10.0)

                    build_prompt = (
                        f"Strategy Name: {strat_name.strip()}\n"
                        f"Target Platform: {platform}\n"
                        f"Validated Blueprint JSON:\n{json.dumps(safe_bp, indent=2)}"
                    )
                    with st.spinner(f"AI is building '{strat_name.strip()}' for {platform}..."):
                        ok, raw_code = _call_ai_engine(
                            _BUILD_SYSTEM_PROMPT,
                            [{"role": "user", "content": build_prompt}],
                            expect_json=True,
                            max_tokens=8192,
                        )
                    if ok:
                        built_json = _parse_json_safe(raw_code)
                        if built_json and (built_json.get("mq5_code") or built_json.get("pine_code")):
                            new_strat = {
                                "id": f"strat_{uuid.uuid4().hex[:10]}",
                                "name": strat_name.strip(),
                                "platform": platform,
                                "blueprint": safe_bp,
                                "mq5_code": _strip_code_fences(str(built_json.get("mq5_code", ""))),
                                "pine_code": _strip_code_fences(str(built_json.get("pine_code", ""))),
                                "strategy_notes": built_json.get("strategy_notes") or [],
                                "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                            }
                            _save_user_strategy(db_base, user, new_strat)
                            st.session_state["sc_last_built"] = new_strat
                            st.success(f"Strategy '{strat_name.strip()}' built and saved to your account!")
                            st.rerun()
                        else:
                            st.error("AI returned an unexpected format while building. Please click Build Strategy again.")
                    else:
                        st.error(raw_code)

        # STEP 6: RENDER NEWLY BUILT STRATEGY + GUIDES
        last_built = st.session_state.get("sc_last_built")
        if last_built:
            st.divider()
            _render_built_strategy_card(last_built, theme, db_base, user, key_prefix="latest_built")

    # ------------------------------------------------------------------
    # TAB 2: USER'S SAVED STRATEGIES LIBRARY
    # ------------------------------------------------------------------
    with tab_saved:
        if not saved_strategies:
            st.info("You haven't built any strategies yet. Use the **Create Strategy** tab to build your first bot.")
        else:
            for strat in saved_strategies:
                sid = strat.get("id", "unknown")
                with st.expander(
                    f"🤖 {strat.get('name', 'Unnamed')} — {strat.get('platform', '')} ({strat.get('created_utc', '')})",
                    expanded=False,
                ):
                    _render_built_strategy_card(strat, theme, db_base, user, key_prefix=f"saved_{sid}")
                    if st.button("🗑️ Delete Strategy", key=f"del_{sid}"):
                        _delete_user_strategy(db_base, user, sid)
                        if st.session_state.get("sc_last_built", {}).get("id") == sid:
                            st.session_state.pop("sc_last_built", None)
                        st.rerun()
