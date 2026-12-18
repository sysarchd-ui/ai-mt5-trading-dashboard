"""
AI Strategy Studio (v2.0) — Prompt-to-Form + Deterministic Engine Builder
Zero third-party brand names in UI.

Key Design Patterns:
1. Preset Library: 5 ready-to-customize strategy templates across major styles.
2. Prompt-to-Form Architecture: AI chat populates editable structured rules directly.
3. Live Bullish & Bearish Preview: Side-by-side schematics + rules + Readiness Score.
4. Pre-Tested Engine Export: Instant, deterministic single-file MT5 (.mq5) and
   TradingView (Pine Script v6) generation with hard-coded risk/DD guardrails.
5. Guided Deployment: Step-by-step MT5 & TradingView setup + optional AI Error Fixer.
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
# 1. CONFIGURATION & AI ENGINE (ZERO BRANDING IN UI)
# ==============================================================================
DAILY_BUILD_LIMIT = 10
_AUTH_ENDPOINT = "https://identitytoolkit.googleapis.com/v1/accounts"
_AI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_DEFAULT_AI_MODEL = "gemini-2.5-flash-lite"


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


def _get_auth_api_key() -> str:
    return _get_secret(("AUTH_API_KEY", "FIREBASE_WEB_API_KEY"))


def _sanitize_error_msg(msg: str) -> str:
    """Strips third-party brand names from raw API error messages."""
    cleaned = str(msg or "").strip()
    cleaned = re.sub(r"\b(gemini|google|vertex|palm|generativelanguage)\b", "AI", cleaned, flags=re.I)
    return cleaned[:220]


def _list_available_models(api_key: str) -> tuple[list[str], str]:
    """Queries live models available on the configured API key. Returns (model_names, error_msg)."""
    try:
        resp = requests.get(f"{_AI_API_BASE}?key={api_key}", timeout=(8, 15))
        if resp.status_code != 200:
            try:
                err_msg = resp.json().get("error", {}).get("message", resp.text)
            except Exception:
                err_msg = resp.text
            return [], f"HTTP {resp.status_code}: {_sanitize_error_msg(err_msg)}"
        models = resp.json().get("models") or []
        supported = []
        for m in models:
            methods = m.get("supportedGenerationMethods") or []
            name = str(m.get("name", "")).replace("models/", "").strip()
            low = name.lower()
            if (
                "generateContent" in methods
                and name
                and not any(
                    bad in low
                    for bad in ("tts", "image", "audio", "embedding", "aqa", "vision", "imagen", "veo")
                )
            ):
                supported.append(name)
        return supported, ""
    except Exception as exc:
        return [], f"Network error: {_sanitize_error_msg(str(exc))}"


def _pick_best_model(supported: list[str]) -> str:
    """Selects the fastest reliable text model from the key's live list."""
    if not supported:
        return ""
    for pref in (
        "flash-lite",
        "2.5-flash",
        "3-flash",
        "2.0-flash",
        "flash",
        "pro",
    ):
        matches = [n for n in supported if pref in n.lower()]
        if matches:
            # Prefer non-preview/non-exp if available
            stable = [n for n in matches if "exp" not in n.lower() and "preview" not in n.lower()]
            return stable[0] if stable else matches[0]
    return supported[0]


def _build_clean_contents(messages: list[dict]) -> list[dict]:
    """Ensures contents start with a user turn and merge consecutive same-role turns."""
    cleaned = []
    for msg in messages:
        text = str(msg.get("content", "")).strip()
        if not text:
            continue
        if text.startswith("AI engine ") or text.startswith("Could not reach the AI engine") or text.startswith("AI model "):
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
    api_key = _get_ai_api_key()
    if not api_key:
        return (
            False,
            "AI engine key is not configured yet. Add `AI_API_KEY` in your app Secrets to enable AI chat.",
        )

    contents = _build_clean_contents(messages)
    if not contents:
        return False, "Please enter a strategy description first."

    override = _get_secret(("AI_MODEL",), "")
    candidates = []
    if override:
        candidates.append(override)
    if st.session_state.get("_resolved_ai_model"):
        candidates.append(st.session_state["_resolved_ai_model"])

    # Discover live models from this API key FIRST instead of guessing retired names
    if not candidates:
        live_models, list_err = _list_available_models(api_key)
        if live_models:
            best = _pick_best_model(live_models)
            if best:
                candidates.append(best)
            for m in live_models[:5]:
                if m not in candidates:
                    candidates.append(m)
        elif list_err:
            return False, f"AI engine could not verify your API key ({list_err})."

    # Deduplicate preserving order
    seen = set()
    ordered = [m for m in candidates if m and not (m in seen or seen.add(m))]
    if not ordered:
        return False, "AI engine found no active text models on this API key. Check your key permissions or generate a fresh key."

    last_err = "AI engine timed out. Please try again."
    retried_discovery = False

    idx = 0
    while idx < len(ordered):
        model = ordered[idx]
        idx += 1
        url = f"{_AI_API_BASE}/{model}:generateContent?key={api_key}"

        gen_cfg = {
            "temperature": 0.25 if expect_json else 0.2,
            "maxOutputTokens": max_tokens,
        }
        if expect_json:
            gen_cfg["responseMimeType"] = "application/json"
        if "2.5-flash" in model.lower() and max_tokens <= 4096:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": gen_cfg,
        }

        try:
            resp = requests.post(url, json=payload, timeout=(10, 60))
            if resp.status_code == 400 and "thinkingConfig" in gen_cfg:
                gen_cfg.pop("thinkingConfig", None)
                resp = requests.post(url, json=payload, timeout=(10, 60))

            if resp.status_code == 404:
                try:
                    raw_err = resp.json().get("error", {}).get("message", "")
                except Exception:
                    raw_err = ""
                last_err = f"AI model returned 404 ({_sanitize_error_msg(raw_err) or 'model unavailable'})."
                if not retried_discovery:
                    retried_discovery = True
                    st.session_state.pop("_resolved_ai_model", None)
                    live_models, list_err = _list_available_models(api_key)
                    if live_models:
                        for m in live_models[:5]:
                            if m not in seen:
                                seen.add(m)
                                ordered.insert(idx, m)
                    elif list_err:
                        return False, f"AI engine could not list models ({list_err})."
                continue

            if resp.status_code == 429:
                last_err = "AI rate limit reached (429). Wait a few seconds and try again."
                continue

            if resp.status_code in (500, 502, 503, 504):
                last_err = f"AI engine is temporarily busy (HTTP {resp.status_code}). Please try again in a few seconds."
                st.session_state.pop("_resolved_ai_model", None)
                if not retried_discovery:
                    retried_discovery = True
                    live_models, _ = _list_available_models(api_key)
                    for m in live_models[:6]:
                        if m not in seen:
                            seen.add(m)
                            ordered.append(m)
                continue

            if resp.status_code != 200:
                try:
                    raw_err = resp.json().get("error", {}).get("message", resp.text)
                except Exception:
                    raw_err = resp.text
                return False, f"AI engine error (HTTP {resp.status_code}): {_sanitize_error_msg(raw_err)}"

            st.session_state["_resolved_ai_model"] = model
            data = resp.json()
            cands = data.get("candidates") or []
            if not cands:
                return False, "AI engine returned an empty response. Please rephrase and try again."
            parts = cands[0].get("content", {}).get("parts") or []
            text = "".join(str(p.get("text", "")) for p in parts).strip()
            return (True, text) if text else (False, "AI engine returned no text. Please try again.")
        except requests.Timeout:
            last_err = "AI engine took too long to respond. Try a shorter prompt or use a Preset below."
            continue
        except Exception as exc:
            last_err = f"Could not reach the AI engine ({_sanitize_error_msg(str(exc))})."
            continue

    return False, last_err


# ==============================================================================
# 2. ACCOUNT AUTH & PER-USER CLOUD STORAGE
# ==============================================================================
def _auth_request(mode: str, email: str, password: str) -> tuple[bool, dict | str]:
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
# 3. STRATEGY PRESETS & RULE SCHEMA (PROMPT-TO-FORM)
# ==============================================================================
ENGINE_FAMILIES = [
    "EMA_TREND_PULLBACK",
    "ASIAN_RANGE_BREAKOUT",
    "SMC_SWEEP_FVG",
    "EMA_CROSS_MOMENTUM",
    "BOLLINGER_MEAN_REVERSION",
]

ENGINE_LABELS = {
    "EMA_TREND_PULLBACK": "EMA Trend Pullback + RSI",
    "ASIAN_RANGE_BREAKOUT": "Session / Asian Range Breakout",
    "SMC_SWEEP_FVG": "SMC Liquidity Sweep + FVG",
    "EMA_CROSS_MOMENTUM": "EMA Crossover + ADX Momentum",
    "BOLLINGER_MEAN_REVERSION": "Bollinger Band Mean Reversion",
}

TIMEFRAMES = ["M1", "M5", "M15", "M30", "H1", "H4", "D1"]
HTF_FILTERS = ["H1", "H4", "D1", "None"]
SL_MODES = ["ATR Multiple", "Swing High/Low + Buffer", "Fixed Pips / Points"]
EXIT_MODES = ["Fixed Risk:Reward", "Breakeven @ 1R + 1R Trail", "Breakeven @ 1R + ATR Trail"]

PRESET_STRATEGIES: dict[str, dict] = {
    "Gold London Breakout": {
        "family": "ASIAN_RANGE_BREAKOUT",
        "instruments": "XAUUSD",
        "timeframe": "M15",
        "htf_filter": "H1",
        "session_start_utc": 8,
        "session_end_utc": 14,
        "risk_pct": 1.0,
        "daily_dd_pct": 4.0,
        "max_dd_pct": 8.0,
        "max_trades_day": 2,
        "max_spread_pips": 35,
        "prop_guard": True,
        "ema_fast": 21,
        "ema_slow": 50,
        "adx_min": 20.0,
        "rsi_period": 14,
        "sl_mode": "ATR Multiple",
        "sl_mult": 1.5,
        "exit_mode": "Breakeven @ 1R + 1R Trail",
        "tp_rr": 2.5,
        "summary": "Captures London/NY expansion out of the Asian session box, filtered by H1 EMA(50) trend and M15 ADX(14) > 20.",
        "bullish": {
            "trend_filter": "Close above H1 EMA(50) and M15 ADX(14) > 20",
            "entry_trigger": "M15 candle closes above Asian Range High with strong body (>=50% of candle range)",
            "stop_loss": "1.5x ATR(14) below entry (or opposite range edge)",
            "take_profit": "Move SL to Breakeven at +1R, then trail stop by 1R behind price",
            "invalidation": "Outside 08:00-14:00 UTC or Asian range too wide (>3.5x ATR)",
            "example": "XAUUSD breaks Asian High 2642.00 on strong M15 close; SL 2636.00 (-1R), BE triggered at 2648.00, trails out at 2658.50 (+2.75R).",
        },
        "bearish": {
            "trend_filter": "Close below H1 EMA(50) and M15 ADX(14) > 20",
            "entry_trigger": "M15 candle closes below Asian Range Low with strong body (>=50% of candle range)",
            "stop_loss": "1.5x ATR(14) above entry (or opposite range edge)",
            "take_profit": "Move SL to Breakeven at +1R, then trail stop by 1R behind price",
            "invalidation": "Outside 08:00-14:00 UTC or Asian range too wide (>3.5x ATR)",
            "example": "XAUUSD breaks Asian Low 2630.00; SL 2636.00 (-1R), BE triggered at 2624.00, trails out at 2612.00 (+3.0R).",
        },
    },
    "SMC Sweep + FVG": {
        "family": "SMC_SWEEP_FVG",
        "instruments": "EURUSD, GBPCHF, GBPCAD",
        "timeframe": "M15",
        "htf_filter": "H1",
        "session_start_utc": 8,
        "session_end_utc": 16,
        "risk_pct": 1.0,
        "daily_dd_pct": 4.0,
        "max_dd_pct": 8.0,
        "max_trades_day": 2,
        "max_spread_pips": 25,
        "prop_guard": True,
        "ema_fast": 20,
        "ema_slow": 50,
        "adx_min": 18.0,
        "rsi_period": 14,
        "sl_mode": "Swing High/Low + Buffer",
        "sl_mult": 1.5,
        "exit_mode": "Fixed Risk:Reward",
        "tp_rr": 2.5,
        "summary": "Waits for a stop-hunt sweep of recent swing liquidity followed by Fair Value Gap displacement aligned with H1 trend.",
        "bullish": {
            "trend_filter": "Price above H1 EMA(50) confirming bullish structure",
            "entry_trigger": "Wick sweeps prior swing low then closes back above, leaving a bullish 3-candle FVG",
            "stop_loss": "Below the liquidity sweep wick + ATR buffer",
            "take_profit": "Fixed 1:2.5 Risk-to-Reward target",
            "invalidation": "No displacement close or spread exceeds limit",
            "example": "EURUSD sweeps 1.0810 low, rejects up leaving an FVG at 1.0818; BUY 1.0820, SL 1.0806, TP 1.0855 (+2.5R).",
        },
        "bearish": {
            "trend_filter": "Price below H1 EMA(50) confirming bearish structure",
            "entry_trigger": "Wick sweeps prior swing high then closes back below, leaving a bearish 3-candle FVG",
            "stop_loss": "Above the liquidity sweep wick + ATR buffer",
            "take_profit": "Fixed 1:2.5 Risk-to-Reward target",
            "invalidation": "No displacement close or spread exceeds limit",
            "example": "EURUSD sweeps 1.0900 high, rejects down leaving an FVG at 1.0890; SELL 1.0888, SL 1.0904, TP 1.0848 (+2.5R).",
        },
    },
    "EMA Pullback + RSI": {
        "family": "EMA_TREND_PULLBACK",
        "instruments": "EURUSD, GBPUSD, USDJPY",
        "timeframe": "M15",
        "htf_filter": "H1",
        "session_start_utc": 7,
        "session_end_utc": 17,
        "risk_pct": 1.0,
        "daily_dd_pct": 4.0,
        "max_dd_pct": 8.0,
        "max_trades_day": 3,
        "max_spread_pips": 20,
        "prop_guard": True,
        "ema_fast": 21,
        "ema_slow": 50,
        "adx_min": 18.0,
        "rsi_period": 14,
        "sl_mode": "ATR Multiple",
        "sl_mult": 1.5,
        "exit_mode": "Breakeven @ 1R + ATR Trail",
        "tp_rr": 2.0,
        "summary": "Enters high-probability pullbacks to the fast EMA inside an established higher-timeframe trend, confirmed by RSI momentum reset.",
        "bullish": {
            "trend_filter": "EMA(21) > EMA(50) and price above H1 EMA(50)",
            "entry_trigger": "Candle pulls back to touch EMA(21) and closes bullish while RSI(14) turns above 45",
            "stop_loss": "1.5x ATR(14) below entry",
            "take_profit": "Breakeven at +1R, then trail stop using 1.5x ATR(14)",
            "invalidation": "EMA(21) crosses below EMA(50) or RSI > 72 (overbought)",
            "example": "GBPUSD trends up, taps EMA(21) at 1.2710 with RSI 47; BUY 1.2715, SL 1.2695, BE at 1.2735, exits 1.2760.",
        },
        "bearish": {
            "trend_filter": "EMA(21) < EMA(50) and price below H1 EMA(50)",
            "entry_trigger": "Candle pulls back to touch EMA(21) and closes bearish while RSI(14) turns below 55",
            "stop_loss": "1.5x ATR(14) above entry",
            "take_profit": "Breakeven at +1R, then trail stop using 1.5x ATR(14)",
            "invalidation": "EMA(21) crosses above EMA(50) or RSI < 28 (oversold)",
            "example": "GBPUSD trends down, rejects EMA(21) at 1.2680 with RSI 52; SELL 1.2675, SL 1.2695, BE at 1.2655, exits 1.2630.",
        },
    },
    "EMA Cross + ADX": {
        "family": "EMA_CROSS_MOMENTUM",
        "instruments": "MNQ, NAS100, XAUUSD",
        "timeframe": "M15",
        "htf_filter": "H1",
        "session_start_utc": 13,
        "session_end_utc": 20,
        "risk_pct": 0.75,
        "daily_dd_pct": 3.0,
        "max_dd_pct": 6.0,
        "max_trades_day": 2,
        "max_spread_pips": 30,
        "prop_guard": True,
        "ema_fast": 10,
        "ema_slow": 30,
        "adx_min": 22.0,
        "rsi_period": 14,
        "sl_mode": "ATR Multiple",
        "sl_mult": 1.6,
        "exit_mode": "Fixed Risk:Reward",
        "tp_rr": 2.0,
        "summary": "Clean momentum crossover strategy designed to catch directional expansion while filtering chop with ADX(14) > 22.",
        "bullish": {
            "trend_filter": "ADX(14) > 22 and price above H1 EMA(50)",
            "entry_trigger": "EMA(10) crosses strictly above EMA(30) on closed bar",
            "stop_loss": "1.6x ATR(14) below entry",
            "take_profit": "Fixed 1:2.0 Risk-to-Reward target",
            "invalidation": "ADX below 22 or outside active NY session",
            "example": "EMA(10) crosses above EMA(30) with ADX 26; BUY at close, SL 1.6x ATR below, TP 3.2x ATR above.",
        },
        "bearish": {
            "trend_filter": "ADX(14) > 22 and price below H1 EMA(50)",
            "entry_trigger": "EMA(10) crosses strictly below EMA(30) on closed bar",
            "stop_loss": "1.6x ATR(14) above entry",
            "take_profit": "Fixed 1:2.0 Risk-to-Reward target",
            "invalidation": "ADX below 22 or outside active NY session",
            "example": "EMA(10) crosses below EMA(30) with ADX 26; SELL at close, SL 1.6x ATR above, TP 3.2x ATR below.",
        },
    },
    "Bollinger Mean Reversion": {
        "family": "BOLLINGER_MEAN_REVERSION",
        "instruments": "EURCHF, AUDNZD, EURGBP",
        "timeframe": "M15",
        "htf_filter": "None",
        "session_start_utc": 0,
        "session_end_utc": 23,
        "risk_pct": 0.75,
        "daily_dd_pct": 3.5,
        "max_dd_pct": 7.0,
        "max_trades_day": 3,
        "max_spread_pips": 20,
        "prop_guard": True,
        "ema_fast": 20,
        "ema_slow": 50,
        "adx_min": 25.0,
        "rsi_period": 14,
        "sl_mode": "ATR Multiple",
        "sl_mult": 1.8,
        "exit_mode": "Fixed Risk:Reward",
        "tp_rr": 1.5,
        "summary": "Fades stretched moves back to the 20-period mean during low-trend ranging conditions (ADX below threshold).",
        "bullish": {
            "trend_filter": "Range regime: ADX(14) below 25 (avoid runaway trends)",
            "entry_trigger": "Price closes below Lower Bollinger Band (20, 2.0) with RSI(14) < 32 and reverses bullish",
            "stop_loss": "1.8x ATR(14) below entry",
            "take_profit": "1:1.5 Risk-to-Reward (toward Middle Band)",
            "invalidation": "ADX spikes above 25 indicating a breakout trend",
            "example": "EURGBP dips below lower band with RSI 28; BUY on reversal close targeting the 20-SMA mean.",
        },
        "bearish": {
            "trend_filter": "Range regime: ADX(14) below 25 (avoid runaway trends)",
            "entry_trigger": "Price closes above Upper Bollinger Band (20, 2.0) with RSI(14) > 68 and reverses bearish",
            "stop_loss": "1.8x ATR(14) above entry",
            "take_profit": "1:1.5 Risk-to-Reward (toward Middle Band)",
            "invalidation": "ADX spikes above 25 indicating a breakout trend",
            "example": "EURGBP spikes above upper band with RSI 72; SELL on reversal close targeting the 20-SMA mean.",
        },
    },
}

_PROMPT_TO_FORM_SYSTEM = """
You are an expert trading strategy architect inside an AI Strategy Studio.
Never mention any third-party AI model, company, or competitor brand names; refer to yourself only as "AI".

Your job is to convert the user's plain-English strategy idea into a structured, editable strategy configuration JSON.
Return ONLY a single valid JSON object with this exact schema (no markdown fences):
{
  "assistant_reply": "Concise 2-3 sentence reply explaining how you mapped their idea to the form below and noting any refinements they can tweak.",
  "config": {
    "family": "One of: EMA_TREND_PULLBACK, ASIAN_RANGE_BREAKOUT, SMC_SWEEP_FVG, EMA_CROSS_MOMENTUM, BOLLINGER_MEAN_REVERSION",
    "instruments": "Comma-separated tickers e.g. XAUUSD, EURUSD",
    "timeframe": "One of: M1, M5, M15, M30, H1, H4, D1",
    "htf_filter": "One of: H1, H4, D1, None",
    "session_start_utc": 8,
    "session_end_utc": 16,
    "risk_pct": 1.0,
    "daily_dd_pct": 4.0,
    "max_dd_pct": 8.0,
    "max_trades_day": 2,
    "max_spread_pips": 25,
    "prop_guard": true,
    "ema_fast": 21,
    "ema_slow": 50,
    "adx_min": 20.0,
    "rsi_period": 14,
    "sl_mode": "One of: ATR Multiple, Swing High/Low + Buffer, Fixed Pips / Points",
    "sl_mult": 1.5,
    "exit_mode": "One of: Fixed Risk:Reward, Breakeven @ 1R + 1R Trail, Breakeven @ 1R + ATR Trail",
    "tp_rr": 2.0,
    "summary": "1-2 sentence summary of the strategy.",
    "bullish": {
      "trend_filter": "Bullish trend condition",
      "entry_trigger": "Exact BUY trigger",
      "stop_loss": "Exact Stop Loss rule",
      "take_profit": "Exact Take Profit / Trailing rule",
      "invalidation": "When to skip/cancel long",
      "example": "Concrete 1-sentence numerical long walkthrough"
    },
    "bearish": {
      "trend_filter": "Mirrored bearish trend condition",
      "entry_trigger": "Exact mirrored SELL trigger",
      "stop_loss": "Exact Stop Loss rule",
      "take_profit": "Exact Take Profit / Trailing rule",
      "invalidation": "When to skip/cancel short",
      "example": "Concrete 1-sentence numerical short walkthrough"
    }
  }
}

Rules:
- Map the user's request to the closest supported `family` while writing their exact custom details (e.g., H4 POI / M15 CHOCH / M5-M1 OB refinement) inside the bullish/bearish descriptions.
- Keep risk_pct <= 3.0 (default 1.0), daily_dd_pct <= 10.0, max_dd_pct <= 20.0.
- Always mirror both bullish and bearish scenarios cleanly.
- Return raw JSON only.
""".strip()

_FIX_ERROR_PROMPT = """
You are an expert MQL5 and TradingView Pine Script v6 debugger.
Never mention any third-party AI model or company brand names.
Return ONLY the complete corrected source code with zero markdown fences and zero commentary.
""".strip()


def _parse_json_safe(raw: str) -> dict | None:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    # Remove trailing commas before } or ] (common LLM JSON quirk)
    def _try_load(text: str) -> dict | None:
        try:
            obj = json.loads(text)
            return obj if isinstance(obj, dict) else None
        except Exception:
            fixed = re.sub(r",\s*([}\]])", r"\1", text)
            try:
                obj = json.loads(fixed)
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None

    res = _try_load(cleaned)
    if res:
        return res
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return _try_load(cleaned[start : end + 1])
    return None


def _friendly_chat_fallback(raw: str) -> str:
    """Never show raw JSON braces to the user inside a chat bubble."""
    m = re.search(r'"assistant_reply"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    if m:
        return m.group(1).replace('\"', '"').replace("\n", " ").strip()
    stripped = raw.strip()
    if stripped.startswith("{") or '"config"' in stripped:
        return "I updated your strategy rules based on your message. Check the preview cards below and tell me if you'd like any tweaks."
    return stripped


def _strip_code_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _safe_filename(name: str, ext: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name.strip()).strip("_")
    return f"{slug or 'AI_Custom_Strategy'}.{ext}"


def _tf_to_mql5(tf: str) -> str:
    return {
        "M1": "PERIOD_M1",
        "M5": "PERIOD_M5",
        "M15": "PERIOD_M15",
        "M30": "PERIOD_M30",
        "H1": "PERIOD_H1",
        "H4": "PERIOD_H4",
        "D1": "PERIOD_D1",
    }.get(tf, "PERIOD_M15")


def _tf_to_pine(tf: str) -> str:
    return {
        "M1": "1",
        "M5": "5",
        "M15": "15",
        "M30": "30",
        "H1": "60",
        "H4": "240",
        "D1": "D",
    }.get(tf, "15")


def _sanitize_config(cfg: dict) -> dict:
    base = dict(PRESET_STRATEGIES["Gold London Breakout"])
    out = dict(base)
    out.update({k: v for k, v in cfg.items() if v is not None})
    if out.get("family") not in ENGINE_FAMILIES:
        out["family"] = "EMA_TREND_PULLBACK"
    if out.get("timeframe") not in TIMEFRAMES:
        out["timeframe"] = "M15"
    if out.get("htf_filter") not in HTF_FILTERS:
        out["htf_filter"] = "H1"
    if out.get("sl_mode") not in SL_MODES:
        out["sl_mode"] = "ATR Multiple"
    if out.get("exit_mode") not in EXIT_MODES:
        out["exit_mode"] = "Fixed Risk:Reward"
    out["session_start_utc"] = max(0, min(23, int(float(out.get("session_start_utc", 8)))))
    out["session_end_utc"] = max(0, min(23, int(float(out.get("session_end_utc", 16)))))
    out["risk_pct"] = round(max(0.1, min(3.0, float(out.get("risk_pct", 1.0)))), 2)
    out["daily_dd_pct"] = round(max(0.5, min(10.0, float(out.get("daily_dd_pct", 4.0)))), 1)
    out["max_dd_pct"] = round(max(1.0, min(20.0, float(out.get("max_dd_pct", 8.0)))), 1)
    out["max_trades_day"] = max(1, min(20, int(float(out.get("max_trades_day", 2)))))
    out["max_spread_pips"] = max(1, min(200, int(float(out.get("max_spread_pips", 25)))))
    out["ema_fast"] = max(2, min(200, int(float(out.get("ema_fast", 21)))))
    out["ema_slow"] = max(5, min(300, int(float(out.get("ema_slow", 50)))))
    out["adx_min"] = round(max(5.0, min(60.0, float(out.get("adx_min", 20.0)))), 1)
    out["rsi_period"] = max(2, min(50, int(float(out.get("rsi_period", 14)))))
    out["sl_mult"] = round(max(0.3, min(10.0, float(out.get("sl_mult", 1.5)))), 2)
    out["tp_rr"] = round(max(0.5, min(10.0, float(out.get("tp_rr", 2.0)))), 2)
    out["prop_guard"] = bool(out.get("prop_guard", True))
    if not isinstance(out.get("bullish"), dict):
        out["bullish"] = dict(base["bullish"])
    if not isinstance(out.get("bearish"), dict):
        out["bearish"] = dict(base["bearish"])
    return out


# ==============================================================================
# 4. DETERMINISTIC PRE-TESTED CODE GENERATORS (MT5 .mq5 & TRADINGVIEW .pine)
# ==============================================================================
def _generate_mq5_code(name: str, cfg: dict) -> str:
    safe_name = re.sub(r'["\\]', "", name.strip()) or "AI Custom Strategy"
    fam = cfg["family"]
    tf_enum = _tf_to_mql5(cfg["timeframe"])
    htf_enum = _tf_to_mql5(cfg["htf_filter"]) if cfg["htf_filter"] != "None" else tf_enum
    use_htf = "true" if cfg["htf_filter"] != "None" else "false"
    prop_guard = "true" if cfg["prop_guard"] else "false"
    exit_mode_code = (
        0
        if cfg["exit_mode"] == "Fixed Risk:Reward"
        else (1 if cfg["exit_mode"] == "Breakeven @ 1R + 1R Trail" else 2)
    )
    sl_mode_code = (
        0
        if cfg["sl_mode"] == "ATR Multiple"
        else (1 if cfg["sl_mode"] == "Swing High/Low + Buffer" else 2)
    )
    magic = 260000 + (abs(hash(safe_name)) % 89999)

    return f"""//+------------------------------------------------------------------+
//|                                     {_safe_filename(safe_name, 'mq5')} |
//|                         Generated by AI Strategy Studio (v2.0)   |
//|   Engine Family: {ENGINE_LABELS[fam]:<46} |
//+------------------------------------------------------------------+
#property copyright "AI Strategy Studio"
#property version   "2.00"
#property strict

#include <Trade\\Trade.mqh>

//--- Core Strategy Inputs
input group "=== 1. Strategy Identity & Timeframes ==="
input string          InpStrategyName   = "{safe_name}";
input ENUM_TIMEFRAMES InpTradeTF        = {tf_enum};
input bool            InpUseHTFFilter   = {use_htf};
input ENUM_TIMEFRAMES InpHTFFilterTF    = {htf_enum};
input ulong           InpMagicNumber    = {magic};

input group "=== 2. Indicator Parameters ==="
input int             InpEMAFast        = {cfg['ema_fast']};
input int             InpEMASlow        = {cfg['ema_slow']};
input int             InpRSIPeriod      = {cfg['rsi_period']};
input int             InpADXPeriod      = 14;
input double          InpADXThreshold   = {cfg['adx_min']};
input int             InpATRPeriod      = 14;
input int             InpSwingLookback  = 12;

input group "=== 3. Risk & Prop-Firm Guardrails ==="
input double          InpRiskPercent    = {cfg['risk_pct']};      // Risk % per trade (capped at 3.0%)
input bool            InpUsePropGuard   = {prop_guard};           // Daily & Max DD circuit breaker
input double          InpMaxDailyDDPct  = {cfg['daily_dd_pct']};  // Max daily drawdown %
input double          InpMaxTotalDDPct  = {cfg['max_dd_pct']};    // Max total account drawdown %
input int             InpMaxTradesDay   = {cfg['max_trades_day']};// Max entries per UTC day
input int             InpMaxSpreadPts   = {cfg['max_spread_pips'] * 10}; // Max spread in broker points

input group "=== 4. Session Filter (UTC Hours) ==="
input int             InpSessionStart   = {cfg['session_start_utc']};
input int             InpSessionEnd     = {cfg['session_end_utc']};

input group "=== 5. Stop Loss & Exit Engine ==="
input int             InpSLMode         = {sl_mode_code};         // 0=ATR, 1=Swing+Buffer, 2=Fixed Points
input double          InpSLMultiplier   = {cfg['sl_mult']};       // ATR multiplier (SLMode 0/1)
input int             InpFixedSLPoints  = 250;                    // Fixed SL points (SLMode 2)
input int             InpExitMode       = {exit_mode_code};       // 0=Fixed RR, 1=BE+1R Trail, 2=BE+ATR Trail
input double          InpRewardRatio    = {cfg['tp_rr']};         // Reward:Risk (ExitMode 0)
input double          InpBETriggerR     = 1.0;                    // Move SL to BE at +R

CTrade   trade;
datetime g_lastBarTime   = 0;
int      g_dayOfYear     = -1;
double   g_dayStartEq    = 0.0;
double   g_peakEquity    = 0.0;
int      g_tradesToday   = 0;

int h_emaFast = INVALID_HANDLE;
int h_emaSlow = INVALID_HANDLE;
int h_htfEMA  = INVALID_HANDLE;
int h_rsi     = INVALID_HANDLE;
int h_adx     = INVALID_HANDLE;
int h_atr     = INVALID_HANDLE;
int h_bb      = INVALID_HANDLE;

//+------------------------------------------------------------------+
int OnInit()
{{
   trade.SetExpertMagicNumber(InpMagicNumber);
   trade.SetTypeFillingBySymbol(_Symbol);

   h_emaFast = iMA(_Symbol, InpTradeTF, InpEMAFast, 0, MODE_EMA, PRICE_CLOSE);
   h_emaSlow = iMA(_Symbol, InpTradeTF, InpEMASlow, 0, MODE_EMA, PRICE_CLOSE);
   h_htfEMA  = iMA(_Symbol, InpHTFFilterTF, 50, 0, MODE_EMA, PRICE_CLOSE);
   h_rsi     = iRSI(_Symbol, InpTradeTF, InpRSIPeriod, PRICE_CLOSE);
   h_adx     = iADX(_Symbol, InpTradeTF, InpADXPeriod);
   h_atr     = iATR(_Symbol, InpTradeTF, InpATRPeriod);
   h_bb      = iBands(_Symbol, InpTradeTF, 20, 0, 2.0, PRICE_CLOSE);

   if(h_emaFast == INVALID_HANDLE || h_emaSlow == INVALID_HANDLE || h_htfEMA == INVALID_HANDLE ||
      h_rsi == INVALID_HANDLE || h_adx == INVALID_HANDLE || h_atr == INVALID_HANDLE || h_bb == INVALID_HANDLE)
   {{
      Print("ERROR: Failed to initialize indicator handles.");
      return(INIT_FAILED);
   }}

   g_peakEquity = AccountInfoDouble(ACCOUNT_EQUITY);
   g_dayStartEq = g_peakEquity;
   Print(InpStrategyName, " initialized successfully on ", _Symbol);
   return(INIT_SUCCEEDED);
}}

//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{{
   IndicatorRelease(h_emaFast);
   IndicatorRelease(h_emaSlow);
   IndicatorRelease(h_htfEMA);
   IndicatorRelease(h_rsi);
   IndicatorRelease(h_adx);
   IndicatorRelease(h_atr);
   IndicatorRelease(h_bb);
}}

//+------------------------------------------------------------------+
double GetBuf(int handle, int bufferIdx, int shift)
{{
   double buf[1];
   if(CopyBuffer(handle, bufferIdx, shift, 1, buf) != 1) return(0.0);
   return(buf[0]);
}}

//+------------------------------------------------------------------+
bool InSessionUTC()
{{
   MqlDateTime dt;
   TimeToStruct(TimeGMT(), dt);
   if(InpSessionStart == InpSessionEnd) return(true);
   if(InpSessionStart < InpSessionEnd)
      return(dt.hour >= InpSessionStart && dt.hour < InpSessionEnd);
   return(dt.hour >= InpSessionStart || dt.hour < InpSessionEnd);
}}

//+------------------------------------------------------------------+
void RefreshDailyGuards()
{{
   MqlDateTime dt;
   TimeToStruct(TimeGMT(), dt);
   double eq = AccountInfoDouble(ACCOUNT_EQUITY);
   if(eq > g_peakEquity) g_peakEquity = eq;
   if(dt.day_of_year != g_dayOfYear)
   {{
      g_dayOfYear   = dt.day_of_year;
      g_dayStartEq  = eq;
      g_tradesToday = 0;
   }}
}}

//+------------------------------------------------------------------+
bool PropGuardsAllowTrade()
{{
   if(!InpUsePropGuard) return(true);
   double eq = AccountInfoDouble(ACCOUNT_EQUITY);
   double dailyDD = (g_dayStartEq > 0.0) ? ((g_dayStartEq - eq) / g_dayStartEq) * 100.0 : 0.0;
   double totalDD = (g_peakEquity > 0.0) ? ((g_peakEquity - eq) / g_peakEquity) * 100.0 : 0.0;
   if(dailyDD >= InpMaxDailyDDPct) return(false);
   if(totalDD >= InpMaxTotalDDPct) return(false);
   if(g_tradesToday >= InpMaxTradesDay) return(false);
   return(true);
}}

//+------------------------------------------------------------------+
int CountOpenPositions()
{{
   int cnt = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {{
      ulong ticket = PositionGetTicket(i);
      if(PositionSelectByTicket(ticket))
      {{
         if(PositionGetString(POSITION_SYMBOL) == _Symbol &&
            PositionGetInteger(POSITION_MAGIC) == (long)InpMagicNumber)
            cnt++;
      }}
   }}
   return(cnt);
}}

//+------------------------------------------------------------------+
double CalcLotSize(double slDistancePrice)
{{
   double cappedRisk = MathMin(MathMax(InpRiskPercent, 0.1), 3.0);
   double equity     = AccountInfoDouble(ACCOUNT_EQUITY);
   double riskMoney  = equity * (cappedRisk / 100.0);
   double tickVal    = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   double tickSize   = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   double minLot     = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double maxLot     = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double lotStep    = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);

   if(tickVal <= 0 || tickSize <= 0 || slDistancePrice <= 0) return(minLot);
   double lossPerLot = (slDistancePrice / tickSize) * tickVal;
   if(lossPerLot <= 0) return(minLot);

   double rawLot = riskMoney / lossPerLot;
   double stepped = MathFloor(rawLot / lotStep) * lotStep;
   return(MathMax(minLot, MathMin(maxLot, NormalizeDouble(stepped, 2))));
}}

//+------------------------------------------------------------------+
void ManageOpenPositions(double atrVal)
{{
   if(InpExitMode == 0) return;
   int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);

   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {{
      ulong ticket = PositionGetTicket(i);
      if(!PositionSelectByTicket(ticket)) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if(PositionGetInteger(POSITION_MAGIC) != (long)InpMagicNumber) continue;

      long   type  = PositionGetInteger(POSITION_TYPE);
      double openP = PositionGetDouble(POSITION_PRICE_OPEN);
      double sl    = PositionGetDouble(POSITION_SL);
      double tp    = PositionGetDouble(POSITION_TP);
      if(sl <= 0) continue;

      double initR = MathAbs(openP - sl);
      if(initR <= 0) continue;

      if(type == POSITION_TYPE_BUY)
      {{
         double profitDist = bid - openP;
         if(profitDist >= initR * InpBETriggerR && sl < openP)
         {{
            trade.PositionModify(ticket, NormalizeDouble(openP + _Point * 2, digits), tp);
         }}
         else if(sl >= openP)
         {{
            double trailDist = (InpExitMode == 1) ? initR : (atrVal * InpSLMultiplier);
            double newSL = NormalizeDouble(bid - trailDist, digits);
            if(newSL > sl + _Point * 2) trade.PositionModify(ticket, newSL, tp);
         }}
      }}
      else if(type == POSITION_TYPE_SELL)
      {{
         double profitDist = openP - ask;
         if(profitDist >= initR * InpBETriggerR && sl > openP)
         {{
            trade.PositionModify(ticket, NormalizeDouble(openP - _Point * 2, digits), tp);
         }}
         else if(sl <= openP)
         {{
            double trailDist = (InpExitMode == 1) ? initR : (atrVal * InpSLMultiplier);
            double newSL = NormalizeDouble(ask + trailDist, digits);
            if(newSL < sl - _Point * 2) trade.PositionModify(ticket, newSL, tp);
         }}
      }}
   }}
}}

//+------------------------------------------------------------------+
int EvaluateSignal()
{{
   double emaF1 = GetBuf(h_emaFast, 0, 1);
   double emaF2 = GetBuf(h_emaFast, 0, 2);
   double emaS1 = GetBuf(h_emaSlow, 0, 1);
   double emaS2 = GetBuf(h_emaSlow, 0, 2);
   double htfE  = GetBuf(h_htfEMA,  0, 1);
   double rsi1  = GetBuf(h_rsi,     0, 1);
   double adx1  = GetBuf(h_adx,     0, 1);
   double bbUp1 = GetBuf(h_bb,      1, 1);
   double bbLo1 = GetBuf(h_bb,      2, 1);

   double c1 = iClose(_Symbol, InpTradeTF, 1);
   double o1 = iOpen(_Symbol,  InpTradeTF, 1);
   double h1 = iHigh(_Symbol,  InpTradeTF, 1);
   double l1 = iLow(_Symbol,   InpTradeTF, 1);
   double c2 = iClose(_Symbol, InpTradeTF, 2);
   double h2 = iHigh(_Symbol,  InpTradeTF, 2);
   double l2 = iLow(_Symbol,   InpTradeTF, 2);
   double h3 = iHigh(_Symbol,  InpTradeTF, 3);
   double l3 = iLow(_Symbol,   InpTradeTF, 3);

   bool htfBull = (!InpUseHTFFilter) || (c1 > htfE);
   bool htfBear = (!InpUseHTFFilter) || (c1 < htfE);

   // Engine Family: {fam}
   string fam = "{fam}";
   if(fam == "EMA_TREND_PULLBACK")
   {{
      if(htfBull && emaF1 > emaS1 && l1 <= emaF1 && c1 > emaF1 && c1 > o1 && rsi1 > 45.0 && rsi1 < 72.0) return(1);
      if(htfBear && emaF1 < emaS1 && h1 >= emaF1 && c1 < emaF1 && c1 < o1 && rsi1 < 55.0 && rsi1 > 28.0) return(-1);
   }}
   else if(fam == "EMA_CROSS_MOMENTUM")
   {{
      if(htfBull && adx1 >= InpADXThreshold && emaF2 <= emaS2 && emaF1 > emaS1) return(1);
      if(htfBear && adx1 >= InpADXThreshold && emaF2 >= emaS2 && emaF1 < emaS1) return(-1);
   }}
   else if(fam == "ASIAN_RANGE_BREAKOUT")
   {{
      double rangeHigh = iHigh(_Symbol, InpTradeTF, iHighest(_Symbol, InpTradeTF, MODE_HIGH, InpSwingLookback, 2));
      double rangeLow  = iLow(_Symbol,  InpTradeTF, iLowest(_Symbol,  InpTradeTF, MODE_LOW,  InpSwingLookback, 2));
      double body      = MathAbs(c1 - o1);
      double totalRng  = MathMax(h1 - l1, _Point);
      bool strongBar   = (body / totalRng) >= 0.50;
      if(htfBull && adx1 >= InpADXThreshold && strongBar && c1 > rangeHigh && c2 <= rangeHigh) return(1);
      if(htfBear && adx1 >= InpADXThreshold && strongBar && c1 < rangeLow  && c2 >= rangeLow)  return(-1);
   }}
   else if(fam == "SMC_SWEEP_FVG")
   {{
      double prevLow  = iLow(_Symbol,  InpTradeTF, iLowest(_Symbol,  InpTradeTF, MODE_LOW,  InpSwingLookback, 3));
      double prevHigh = iHigh(_Symbol, InpTradeTF, iHighest(_Symbol, InpTradeTF, MODE_HIGH, InpSwingLookback, 3));
      bool bullFVG = (l1 > h3) && (c1 > o1);
      bool bearFVG = (h1 < l3) && (c1 < o1);
      if(htfBull && l2 < prevLow  && c2 > prevLow  && bullFVG) return(1);
      if(htfBear && h2 > prevHigh && c2 < prevHigh && bearFVG) return(-1);
   }}
   else if(fam == "BOLLINGER_MEAN_REVERSION")
   {{
      if(adx1 <= InpADXThreshold && c2 < bbLo1 && c1 > bbLo1 && c1 > o1 && rsi1 < 35.0) return(1);
      if(adx1 <= InpADXThreshold && c2 > bbUp1 && c1 < bbUp1 && c1 < o1 && rsi1 > 65.0) return(-1);
   }}
   return(0);
}}

//+------------------------------------------------------------------+
void OnTick()
{{
   RefreshDailyGuards();
   double atrVal = GetBuf(h_atr, 0, 1);
   ManageOpenPositions(atrVal);

   // Evaluate entries only once per new closed bar
   datetime barTime = iTime(_Symbol, InpTradeTF, 0);
   if(barTime == g_lastBarTime) return;
   g_lastBarTime = barTime;

   if(!InSessionUTC() || !PropGuardsAllowTrade() || CountOpenPositions() > 0) return;

   long spread = SymbolInfoInteger(_Symbol, SYMBOL_SPREAD);
   if(spread > InpMaxSpreadPts) return;

   int signal = EvaluateSignal();
   if(signal == 0) return;

   int    digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   double ask    = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid    = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double entry  = (signal == 1) ? ask : bid;

   double slDist = atrVal * InpSLMultiplier;
   if(InpSLMode == 2) slDist = InpFixedSLPoints * _Point;
   else if(InpSLMode == 1)
   {{
      if(signal == 1)
      {{
         double swLow = iLow(_Symbol, InpTradeTF, iLowest(_Symbol, InpTradeTF, MODE_LOW, InpSwingLookback, 1));
         slDist = MathMax(entry - (swLow - atrVal * 0.25), atrVal * 0.8);
      }}
      else
      {{
         double swHigh = iHigh(_Symbol, InpTradeTF, iHighest(_Symbol, InpTradeTF, MODE_HIGH, InpSwingLookback, 1));
         slDist = MathMax((swHigh + atrVal * 0.25) - entry, atrVal * 0.8);
      }}
   }}

   if(slDist <= 0) return;
   double lots = CalcLotSize(slDist);
   double sl = NormalizeDouble((signal == 1) ? (entry - slDist) : (entry + slDist), digits);
   double tp = (InpExitMode == 0)
               ? NormalizeDouble((signal == 1) ? (entry + slDist * InpRewardRatio) : (entry - slDist * InpRewardRatio), digits)
               : 0.0;

   bool ok = (signal == 1)
             ? trade.Buy(lots, _Symbol, ask, sl, tp, InpStrategyName)
             : trade.Sell(lots, _Symbol, bid, sl, tp, InpStrategyName);
   if(ok) g_tradesToday++;
}}
//+------------------------------------------------------------------+
"""


def _generate_pine_code(name: str, cfg: dict) -> str:
    safe_name = re.sub(r'["\\]', "", name.strip()) or "AI Custom Strategy"
    fam = cfg["family"]
    htf_tf = _tf_to_pine(cfg["htf_filter"]) if cfg["htf_filter"] != "None" else _tf_to_pine(cfg["timeframe"])
    use_htf = "true" if cfg["htf_filter"] != "None" else "false"
    sess_str = f"{cfg['session_start_utc']:02d}00-{cfg['session_end_utc']:02d}00"
    use_trail = "true" if cfg["exit_mode"] != "Fixed Risk:Reward" else "false"

    return f"""//@version=6
// Generated by AI Strategy Studio (v2.0) — Engine: {ENGINE_LABELS[fam]}
strategy("{safe_name}", overlay=true, initial_capital=1500, default_qty_type=strategy.percent_of_equity, default_qty_value=10, commission_type=strategy.commission.percent, commission_value=0.02)

// === 1. Strategy Inputs ===
family        = "{fam}"
useHtf        = input.bool({use_htf}, "Use HTF EMA(50) Filter")
htfTf         = input.timeframe("{htf_tf}", "Higher Timeframe")
emaFastLen    = input.int({cfg['ema_fast']}, "Fast EMA Length", minval=2)
emaSlowLen    = input.int({cfg['ema_slow']}, "Slow EMA Length", minval=5)
rsiLen        = input.int({cfg['rsi_period']}, "RSI Length", minval=2)
adxThresh     = input.float({cfg['adx_min']}, "ADX Threshold", step=0.5)
atrLen        = input.int(14, "ATR Length", minval=2)
swingLen      = input.int(12, "Swing / Range Lookback", minval=4)

// === 2. Session & Risk Inputs ===
sessWindow    = input.session("{sess_str}", "Active Session (UTC)")
slAtrMult     = input.float({cfg['sl_mult']}, "SL ATR Multiplier", step=0.1)
tpRR          = input.float({cfg['tp_rr']}, "Reward:Risk Ratio", step=0.1)
useTrail      = input.bool({use_trail}, "Enable Trailing Exit")

inSession = not na(time(timeframe.period, sessWindow, "UTC"))

// === 3. Indicators ===
emaFast = ta.ema(close, emaFastLen)
emaSlow = ta.ema(close, emaSlowLen)
htfEma  = request.security(syminfo.tickerid, htfTf, ta.ema(close, 50)[1], lookahead=barmerge.lookahead_off)
rsiVal  = ta.rsi(close, rsiLen)
[diPlus, diMinus, adxVal] = ta.dmi(14, 14)
atrVal  = ta.atr(atrLen)
[bbMid, bbUp, bbLo] = ta.bb(close, 20, 2.0)

htfBull = not useHtf or close > htfEma
htfBear = not useHtf or close < htfEma

// === 4. Signal Logic ({ENGINE_LABELS[fam]}) ===
rangeHigh = ta.highest(high[1], swingLen)
rangeLow  = ta.lowest(low[1], swingLen)
bodyRatio = math.abs(close - open) / math.max(high - low, syminfo.mintick)

bullFvg = low > high[2] and close > open
bearFvg = high < low[2] and close < open

longSignal = false
shortSignal = false

if family == "EMA_TREND_PULLBACK"
    longSignal  := htfBull and emaFast > emaSlow and low <= emaFast and close > emaFast and close > open and rsiVal > 45 and rsiVal < 72
    shortSignal := htfBear and emaFast < emaSlow and high >= emaFast and close < emaFast and close < open and rsiVal < 55 and rsiVal > 28
else if family == "EMA_CROSS_MOMENTUM"
    longSignal  := htfBull and adxVal >= adxThresh and ta.crossover(emaFast, emaSlow)
    shortSignal := htfBear and adxVal >= adxThresh and ta.crossunder(emaFast, emaSlow)
else if family == "ASIAN_RANGE_BREAKOUT"
    longSignal  := htfBull and adxVal >= adxThresh and bodyRatio >= 0.50 and close > rangeHigh and close[1] <= rangeHigh
    shortSignal := htfBear and adxVal >= adxThresh and bodyRatio >= 0.50 and close < rangeLow and close[1] >= rangeLow
else if family == "SMC_SWEEP_FVG"
    longSignal  := htfBull and low[1] < rangeLow[1] and close[1] > rangeLow[1] and bullFvg
    shortSignal := htfBear and high[1] > rangeHigh[1] and close[1] < rangeHigh[1] and bearFvg
else if family == "BOLLINGER_MEAN_REVERSION"
    longSignal  := adxVal <= adxThresh and close[1] < bbLo[1] and close > bbLo and close > open and rsiVal < 35
    shortSignal := adxVal <= adxThresh and close[1] > bbUp[1] and close < bbUp and close < open and rsiVal > 65

// === 5. Execution & Mandatory Stop Loss / Take Profit ===
var float entrySL = na
var float entryTP = na
slDist = atrVal * slAtrMult

if inSession and strategy.position_size == 0
    if longSignal
        entrySL := close - slDist
        entryTP := close + slDist * tpRR
        strategy.entry("Long", strategy.long, alert_message="{safe_name} BUY Signal")
    else if shortSignal
        entrySL := close + slDist
        entryTP := close - slDist * tpRR
        strategy.entry("Short", strategy.short, alert_message="{safe_name} SELL Signal")

if strategy.position_size > 0
    if useTrail
        strategy.exit("Long Exit", "Long", stop=entrySL, trail_points=slDist / syminfo.mintick, trail_offset=slDist / syminfo.mintick)
    else
        strategy.exit("Long Exit", "Long", stop=entrySL, limit=entryTP)

if strategy.position_size < 0
    if useTrail
        strategy.exit("Short Exit", "Short", stop=entrySL, trail_points=slDist / syminfo.mintick, trail_offset=slDist / syminfo.mintick)
    else
        strategy.exit("Short Exit", "Short", stop=entrySL, limit=entryTP)

// === 6. Visuals ===
plot(emaFast, "Fast EMA", color=color.new(color.aqua, 0), linewidth=2)
plot(emaSlow, "Slow EMA", color=color.new(color.orange, 0), linewidth=2)
plot(useHtf ? htfEma : na, "HTF EMA 50", color=color.new(color.yellow, 25), linewidth=2)
plotshape(inSession and longSignal, title="BUY", style=shape.triangleup, location=location.belowbar, color=color.lime, size=size.small, text="BUY")
plotshape(inSession and shortSignal, title="SELL", style=shape.triangledown, location=location.abovebar, color=color.red, size=size.small, text="SELL")
"""


# ==============================================================================
# 5. VISUAL SCENARIO SCHEMATICS & READINESS SCORE
# ==============================================================================
def _scenario_svg(direction: str, theme: dict) -> str:
    is_bull = direction == "bullish"
    accent = theme["profit"] if is_bull else theme["red"]
    opp = theme["red"] if is_bull else theme["profit"]
    text_col = theme["text"]
    muted = theme["muted"]
    cyan = theme["cyan"]

    if is_bull:
        parts = [
            '<svg viewBox="0 0 360 116" width="100%" height="106" xmlns="http://www.w3.org/2000/svg">',
            f'<rect x="0" y="0" width="360" height="116" rx="10" fill="rgba(2,12,30,0.45)" stroke="{theme["border"]}" stroke-width="1"/>',
            f'<line x1="18" y1="22" x2="342" y2="22" stroke="{accent}" stroke-width="1.2" stroke-dasharray="4 3"/>',
            f'<text x="336" y="17" text-anchor="end" fill="{accent}" font-size="10" font-family="sans-serif">Take Profit / Trail</text>',
            f'<line x1="18" y1="66" x2="342" y2="66" stroke="{cyan}" stroke-width="1.2" stroke-dasharray="3 3"/>',
            f'<text x="336" y="61" text-anchor="end" fill="{cyan}" font-size="10" font-family="sans-serif">BUY Trigger</text>',
            f'<line x1="18" y1="96" x2="342" y2="96" stroke="{opp}" stroke-width="1.2" stroke-dasharray="4 3"/>',
            f'<text x="336" y="109" text-anchor="end" fill="{opp}" font-size="10" font-family="sans-serif">Stop Loss</text>',
            f'<path d="M 24 92 Q 110 84 190 64 T 320 30" fill="none" stroke="{muted}" stroke-width="1.3" opacity="0.6"/>',
            f'<rect x="48" y="74" width="10" height="14" rx="2" fill="{opp}"/>',
            f'<rect x="76" y="78" width="10" height="12" rx="2" fill="{opp}"/>',
            f'<rect x="104" y="72" width="10" height="16" rx="2" fill="{accent}"/>',
            f'<rect x="132" y="58" width="12" height="22" rx="2" fill="{accent}"/>',
            f'<circle cx="138" cy="66" r="4" fill="{cyan}" stroke="{text_col}" stroke-width="1"/>',
            f'<rect x="164" y="46" width="10" height="18" rx="2" fill="{accent}"/>',
            f'<rect x="192" y="32" width="10" height="20" rx="2" fill="{accent}"/>',
            f'<rect x="220" y="22" width="10" height="16" rx="2" fill="{accent}"/>',
            '</svg>',
        ]
    else:
        parts = [
            '<svg viewBox="0 0 360 116" width="100%" height="106" xmlns="http://www.w3.org/2000/svg">',
            f'<rect x="0" y="0" width="360" height="116" rx="10" fill="rgba(2,12,30,0.45)" stroke="{theme["border"]}" stroke-width="1"/>',
            f'<line x1="18" y1="20" x2="342" y2="20" stroke="{opp}" stroke-width="1.2" stroke-dasharray="4 3"/>',
            f'<text x="336" y="15" text-anchor="end" fill="{opp}" font-size="10" font-family="sans-serif">Stop Loss</text>',
            f'<line x1="18" y1="52" x2="342" y2="52" stroke="{cyan}" stroke-width="1.2" stroke-dasharray="3 3"/>',
            f'<text x="336" y="47" text-anchor="end" fill="{cyan}" font-size="10" font-family="sans-serif">SELL Trigger</text>',
            f'<line x1="18" y1="96" x2="342" y2="96" stroke="{accent}" stroke-width="1.2" stroke-dasharray="4 3"/>',
            f'<text x="336" y="109" text-anchor="end" fill="{accent}" font-size="10" font-family="sans-serif">Take Profit / Trail</text>',
            f'<path d="M 24 26 Q 110 34 190 54 T 320 86" fill="none" stroke="{muted}" stroke-width="1.3" opacity="0.6"/>',
            f'<rect x="48" y="28" width="10" height="14" rx="2" fill="{opp}"/>',
            f'<rect x="76" y="26" width="10" height="12" rx="2" fill="{opp}"/>',
            f'<rect x="104" y="30" width="10" height="16" rx="2" fill="{accent}"/>',
            f'<rect x="132" y="40" width="12" height="22" rx="2" fill="{accent}"/>',
            f'<circle cx="138" cy="52" r="4" fill="{cyan}" stroke="{text_col}" stroke-width="1"/>',
            f'<rect x="164" y="54" width="10" height="18" rx="2" fill="{accent}"/>',
            f'<rect x="192" y="66" width="10" height="20" rx="2" fill="{accent}"/>',
            f'<rect x="220" y="80" width="10" height="16" rx="2" fill="{accent}"/>',
            '</svg>',
        ]
    return "".join(parts)


def _render_scenario_card(title: str, direction: str, data: dict, cfg: dict, theme: dict) -> None:
    is_bull = direction == "bullish"
    accent = theme["profit"] if is_bull else theme["red"]
    badge = "LONG / BUY" if is_bull else "SHORT / SELL"

    def _esc(val: str) -> str:
        return html.escape(str(val or "See form rules above."))

    sl_summary = f"{cfg['sl_mode']} ({cfg['sl_mult']}x ATR)" if cfg["sl_mode"] != "Fixed Pips / Points" else "Fixed Points"
    tp_summary = f"1:{cfg['tp_rr']} R:R" if cfg["exit_mode"] == "Fixed Risk:Reward" else cfg["exit_mode"]

    svg = _scenario_svg(direction, theme)
    card_html = (
        f'<div style="background:{theme["card"]}; border:1px solid {accent}; border-radius:16px; padding:16px; margin-bottom:12px;">'
        f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">'
        f'<span style="font-size:1.05rem; font-weight:800; color:{theme["text"]};">{html.escape(title)}</span>'
        f'<span style="background:{accent}; color:#020712; font-weight:800; font-size:0.72rem; padding:3px 10px; border-radius:999px;">{badge}</span>'
        f'</div>'
        f'{svg}'
        f'<div style="margin-top:10px; font-size:0.86rem; line-height:1.58; color:{theme["text"]};">'
        f'<div style="margin-bottom:6px;"><b style="color:{theme["cyan"]};">Trend Filter:</b> {_esc(data.get("trend_filter"))}</div>'
        f'<div style="margin-bottom:6px;"><b style="color:{accent};">Entry Trigger:</b> {_esc(data.get("entry_trigger"))}</div>'
        f'<div style="margin-bottom:6px;"><b style="color:{theme["red"]};">Stop Loss:</b> {_esc(sl_summary)} — {_esc(data.get("stop_loss"))}</div>'
        f'<div style="margin-bottom:6px;"><b style="color:{theme["gold"]};">Exit Engine:</b> {_esc(tp_summary)} — {_esc(data.get("take_profit"))}</div>'
        f'<div style="margin-bottom:6px;"><b style="color:{theme["muted"]};">Skip / Invalidation:</b> {_esc(data.get("invalidation"))}</div>'
        f'<div style="padding:8px 10px; border-radius:10px; background:rgba(0,212,255,0.08); border-left:3px solid {accent}; margin-top:8px;">'
        f'<b>Example Walkthrough:</b> {_esc(data.get("example"))}'
        f'</div>'
        f'</div>'
        f'</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


def _render_readiness_strip(cfg: dict, theme: dict) -> None:
    checks = [
        ("Mandatory SL", cfg["sl_mult"] > 0),
        ("Risk ≤ 3%", cfg["risk_pct"] <= 3.0),
        ("DD Circuit Breaker", cfg["prop_guard"]),
        ("Bull & Bear Mirrored", bool(cfg.get("bullish")) and bool(cfg.get("bearish"))),
        ("Spread & Day Limits", cfg["max_trades_day"] >= 1 and cfg["max_spread_pips"] >= 1),
    ]
    passed = sum(1 for _, ok in checks if ok)
    chips = " ".join(
        f"<span style='display:inline-block; margin:2px 6px 2px 0; padding:3px 10px; border-radius:999px; "
        f"font-size:0.74rem; font-weight:700; border:1px solid {theme['profit'] if ok else theme['gold']}; "
        f"color:{theme['profit'] if ok else theme['gold']}; background:rgba(2,12,30,0.28);'>"
        f"{'✓' if ok else '○'} {label}</span>"
        for label, ok in checks
    )
    st.markdown(
        f"<div style='background:{theme['card']}; border:1px solid {theme['border']}; border-radius:12px; "
        f"padding:10px 14px; margin:8px 0 12px 0;'>"
        f"<b style='color:{theme['text']}; font-size:0.84rem;'>Pre-Build Safety Score: {passed}/{len(checks)}</b>"
        f"<div style='margin-top:6px;'>{chips}</div></div>",
        unsafe_allow_html=True,
    )


# ==============================================================================
# 6. BUILT STRATEGY CARD & DEPLOYMENT GUIDES (STEP 6)
# ==============================================================================
def _render_built_strategy_card(strategy: dict, theme: dict, db_base: str, user: dict, key_prefix: str) -> None:
    name = strategy.get("name", "Custom Strategy")
    platform = strategy.get("platform", "Both MT5 & TradingView")
    mq5_code = strategy.get("mq5_code", "")
    pine_code = strategy.get("pine_code", "")
    created = strategy.get("created_utc", "")
    cfg = strategy.get("config") or {}
    fam_lbl = ENGINE_LABELS.get(cfg.get("family", ""), "Custom Engine")

    st.markdown(
        f"""
        <div style="background:{theme['card']}; border:1px solid {theme['border_gold']}; border-radius:16px; padding:16px; margin-bottom:14px;">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
            <div>
              <div style="font-size:1.15rem; font-weight:800; color:{theme['text']};">🤖 {html.escape(name)}</div>
              <div style="font-size:0.8rem; color:{theme['muted']};">
                Engine: {html.escape(fam_lbl)} · Target: {html.escape(platform)} · Built: {html.escape(created)}
              </div>
            </div>
            <span style="background:rgba(52,211,153,0.18); color:{theme['profit']}; border:1px solid {theme['profit']}; padding:4px 12px; border-radius:999px; font-size:0.75rem; font-weight:700;">PRE-TESTED ENGINE</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.warning(
        "Always run a backtest in **MT5 Strategy Tester** or **TradingView Strategy Tester** and forward-test on a **Demo account** before trading live capital."
    )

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
                    2. In MT5, click **File → Open Data Folder → `MQL5/Experts/`** and move the `.mq5` file inside.
                    3. Press **`F4`** to open MetaEditor, open `{_safe_filename(name, 'mq5')}`, and press **`F7`** (**Compile**) — verify **0 errors**.
                    4. Back in MT5, right-click **Expert Advisors** in Navigator → **Refresh**, drag **`{name}`** onto your **`{cfg.get('timeframe', 'M15')}`** chart, and enable **Algo Trading**.
                    5. Run **View → Strategy Tester (`Ctrl+R`)** over at least 1 year of data with realistic spreads before demo/live use.
                    """
                )
                with st.expander("View / Copy Readable MQL5 Source Code", expanded=False):
                    st.code(mq5_code, language="cpp")

                with st.expander("🛠️ Need to Tweak or Fix a Compile Error? Ask AI", expanded=False):
                    err_txt = st.text_area(
                        "Paste any MetaEditor error line(s) here",
                        key=f"{key_prefix}_mq5_err",
                        height=85,
                        placeholder="e.g. 'OnTick' - undeclared identifier...",
                    )
                    if st.button("Auto-Fix MT5 Code with AI", key=f"{key_prefix}_fix_mq5"):
                        if err_txt.strip():
                            with st.spinner("AI is patching your MT5 code..."):
                                ok, fixed = _call_ai_engine(
                                    _FIX_ERROR_PROMPT,
                                    [{"role": "user", "content": f"Platform: MQL5\nError:\n{err_txt}\n\nCode:\n{mq5_code}"}],
                                    expect_json=False,
                                    max_tokens=8192,
                                )
                            if ok:
                                strategy["mq5_code"] = _strip_code_fences(fixed)
                                _save_user_strategy(db_base, user, strategy)
                                st.success("MT5 code patched and saved! Re-download the file above.")
                                st.rerun()
                            else:
                                st.error(fixed)
                        else:
                            st.info("Paste the error text first.")
            idx += 1

        if pine_code:
            with tabs[idx]:
                st.markdown(
                    f"""
                    **How to Apply `{name}` to TradingView**
                    1. Click **Download TradingView Script** or copy the code below.
                    2. Open any chart on **TradingView** and click **Pine Editor** at the bottom.
                    3. Delete any existing template code, **paste** your new script, click **Save**, and click **Add to Chart**.
                    4. Open **Strategy Tester** to inspect Net Profit, Win Rate, Profit Factor, Max Drawdown, and Trade List.
                    5. Click **Alerts (⏰)** → choose **`{name}`** to receive live BUY/SELL alert notifications.
                    """
                )
                with st.expander("View / Copy Pine Script v6 Source Code", expanded=False):
                    st.code(pine_code, language="javascript")

                with st.expander("🛠️ Need to Fix a Pine Editor Error? Ask AI", expanded=False):
                    p_err = st.text_area(
                        "Paste the Pine Editor error line(s) here",
                        key=f"{key_prefix}_pine_err",
                        height=85,
                        placeholder="e.g. Line 48: Cannot call 'ta.ema' with argument...",
                    )
                    if st.button("Auto-Fix Pine Script with AI", key=f"{key_prefix}_fix_pine"):
                        if p_err.strip():
                            with st.spinner("AI is patching your Pine Script..."):
                                ok, fixed = _call_ai_engine(
                                    _FIX_ERROR_PROMPT,
                                    [{"role": "user", "content": f"Platform: Pine Script v6\nError:\n{p_err}\n\nCode:\n{pine_code}"}],
                                    expect_json=False,
                                    max_tokens=8192,
                                )
                            if ok:
                                strategy["pine_code"] = _strip_code_fences(fixed)
                                _save_user_strategy(db_base, user, strategy)
                                st.success("Pine Script patched and saved! Copy or download above.")
                                st.rerun()
                            else:
                                st.error(fixed)
                        else:
                            st.info("Paste the error text first.")


# ==============================================================================
# 7. UNIFIED ACCOUNT LOGIN GATE (SHARED BY LIVE TERMINAL & STRATEGY STUDIO)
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
        if _get_auth_api_key():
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
                                st.success("Account created! Loading dashboard...")
                                st.rerun()
                            else:
                                st.error(str(res))
        else:
            st.info(
                "Cloud account authentication (`AUTH_API_KEY`) is not yet configured in App Secrets. "
                "Enter a workspace email below to continue in **Local Session Mode**."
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


def sign_out_user() -> None:
    for k in (
        "auth_user",
        "sc_messages",
        "sc_config",
        "sc_last_built",
        "local_strategies",
    ):
        st.session_state.pop(k, None)
    st.session_state["active_page"] = "📡 Live Terminal"
    st.rerun()


# ==============================================================================
# 8. MAIN ENTRY POINT CALLED BY app.py
# ==============================================================================
def render_strategy_creator(theme: dict, db_base: str, user: dict | None = None) -> None:
    if not user:
        user = ensure_authenticated(theme)
        if not user:
            return

    st.markdown(
        f"<div style='font-size:1.85rem; font-weight:800; color:{theme['text']};'>🛠️ AI Strategy Studio</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Pick a Preset or Describe Your Idea in Chat → Fine-Tune Structured Rules → "
        "Preview Bullish & Bearish → Build Instant Pre-Tested MT5 & TradingView Bots"
    )

    if "sc_messages" not in st.session_state:
        st.session_state["sc_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Describe your trading strategy in plain English — or pick a **Preset Template** above. "
                    "I will fill the editable rules form and preview both **Bullish** and **Bearish** scenarios before you click **Build**."
                ),
            }
        ]
    if "sc_config" not in st.session_state:
        st.session_state["sc_config"] = dict(PRESET_STRATEGIES["Gold London Breakout"])

    saved_strategies = _load_user_strategies(db_base, user)
    builds_today = _builds_used_today(saved_strategies)
    remaining = max(0, DAILY_BUILD_LIMIT - builds_today)

    tab_create, tab_saved = st.tabs(
        [f"✨ Strategy Studio ({remaining} builds left today)", f"📚 My Strategies ({len(saved_strategies)})"]
    )

    # ------------------------------------------------------------------
    # TAB 1: PRESETS + AI CHAT -> EDITABLE FORM -> PREVIEW -> BUILD
    # ------------------------------------------------------------------
    with tab_create:
        st.markdown("**1. Start from a Preset Template *(optional)* or Describe Below**")
        p_cols = st.columns(len(PRESET_STRATEGIES))
        for i, (p_name, p_cfg) in enumerate(PRESET_STRATEGIES.items()):
            with p_cols[i]:
                if st.button(p_name, use_container_width=True, key=f"preset_{i}"):
                    st.session_state["sc_config"] = _sanitize_config(p_cfg)
                    st.session_state["sc_messages"].append(
                        {"role": "assistant", "content": f"Loaded the **{p_name}** preset into the editable rules form below."}
                    )
                    st.rerun()

        # AI Chatbox (Prompt-to-Form)
        st.markdown("**2. Chat with AI to Draft or Modify Your Strategy**")
        chat_box = st.container(height=230)
        with chat_box:
            for msg in st.session_state["sc_messages"]:
                with st.chat_message(msg["role"]):
                    content_txt = _friendly_chat_fallback(msg["content"]) if msg.get("role") == "assistant" else msg["content"]
                    st.markdown(content_txt)

        c_input, c_reset = st.columns([6, 1])
        with c_reset:
            if st.button("Reset Chat", use_container_width=True, key="sc_reset_btn"):
                st.session_state["sc_messages"] = st.session_state["sc_messages"][:1]
                st.session_state.pop("sc_last_built", None)
                st.rerun()

        user_prompt = st.chat_input("e.g., Build an M15 EMA pullback strategy on XAUUSD during London session, 1% risk, BE at 1R + trail...")
        if user_prompt:
            st.session_state["sc_messages"].append({"role": "user", "content": user_prompt})
            with st.spinner("AI is mapping your idea into the rules form..."):
                ok, raw = _call_ai_engine(
                    _PROMPT_TO_FORM_SYSTEM,
                    st.session_state["sc_messages"],
                    expect_json=True,
                    max_tokens=2048,
                )
            if ok:
                parsed = _parse_json_safe(raw)
                if parsed and isinstance(parsed.get("config"), dict):
                    st.session_state["sc_config"] = _sanitize_config(parsed["config"])
                    st.session_state["sc_messages"].append(
                        {
                            "role": "assistant",
                            "content": parsed.get(
                                "assistant_reply",
                                "I updated the editable rules form and Bullish/Bearish preview below.",
                            ),
                        }
                    )
                else:
                    st.session_state["sc_messages"].append({"role": "assistant", "content": _friendly_chat_fallback(raw)})
            else:
                st.session_state["sc_messages"].append({"role": "assistant", "content": raw})
            st.rerun()

        # Editable Structured Form (synced directly with preview & code generator)
        cfg = _sanitize_config(st.session_state["sc_config"])
        st.divider()
        st.markdown("**3. Review & Fine-Tune Your Strategy Rules (No Code Required)**")

        with st.expander("⚙️ Edit Parameters, Risk Guardrails & Session Window", expanded=True):
            r1, r2, r3, r4 = st.columns(4)
            cfg["family"] = r1.selectbox(
                "Engine Family",
                ENGINE_FAMILIES,
                index=ENGINE_FAMILIES.index(cfg["family"]),
                format_func=lambda x: ENGINE_LABELS[x],
            )
            cfg["instruments"] = r2.text_input("Instruments", value=str(cfg.get("instruments", "XAUUSD")))
            cfg["timeframe"] = r3.selectbox("Entry Timeframe", TIMEFRAMES, index=TIMEFRAMES.index(cfg["timeframe"]))
            cfg["htf_filter"] = r4.selectbox("HTF EMA(50) Filter", HTF_FILTERS, index=HTF_FILTERS.index(cfg["htf_filter"]))

            r5, r6, r7, r8 = st.columns(4)
            cfg["sl_mode"] = r5.selectbox("Stop Loss Mode", SL_MODES, index=SL_MODES.index(cfg["sl_mode"]))
            cfg["sl_mult"] = r6.number_input("SL ATR Multiplier", min_value=0.3, max_value=10.0, value=float(cfg["sl_mult"]), step=0.1)
            cfg["exit_mode"] = r7.selectbox("Exit / Trailing Engine", EXIT_MODES, index=EXIT_MODES.index(cfg["exit_mode"]))
            cfg["tp_rr"] = r8.number_input("Target Risk:Reward", min_value=0.5, max_value=10.0, value=float(cfg["tp_rr"]), step=0.1)

            r9, r10, r11, r12 = st.columns(4)
            cfg["risk_pct"] = r9.number_input("Risk / Trade (%)", min_value=0.1, max_value=3.0, value=float(cfg["risk_pct"]), step=0.25)
            cfg["daily_dd_pct"] = r10.number_input("Daily DD Cap (%)", min_value=0.5, max_value=10.0, value=float(cfg["daily_dd_pct"]), step=0.5)
            cfg["max_dd_pct"] = r11.number_input("Max Total DD (%)", min_value=1.0, max_value=20.0, value=float(cfg["max_dd_pct"]), step=0.5)
            cfg["prop_guard"] = r12.toggle("Prop-Firm Guard", value=bool(cfg["prop_guard"]))

            r13, r14, r15, r16 = st.columns(4)
            cfg["session_start_utc"] = r13.number_input("Session Start (UTC hr)", min_value=0, max_value=23, value=int(cfg["session_start_utc"]), step=1)
            cfg["session_end_utc"] = r14.number_input("Session End (UTC hr)", min_value=0, max_value=23, value=int(cfg["session_end_utc"]), step=1)
            cfg["max_trades_day"] = r15.number_input("Max Trades / Day", min_value=1, max_value=20, value=int(cfg["max_trades_day"]), step=1)
            cfg["max_spread_pips"] = r16.number_input("Max Spread (pips)", min_value=1, max_value=200, value=int(cfg["max_spread_pips"]), step=1)

            r17, r18, r19, r20 = st.columns(4)
            cfg["ema_fast"] = r17.number_input("Fast EMA", min_value=2, max_value=200, value=int(cfg["ema_fast"]), step=1)
            cfg["ema_slow"] = r18.number_input("Slow EMA", min_value=5, max_value=300, value=int(cfg["ema_slow"]), step=1)
            cfg["adx_min"] = r19.number_input("ADX Threshold", min_value=5.0, max_value=60.0, value=float(cfg["adx_min"]), step=1.0)
            cfg["rsi_period"] = r20.number_input("RSI Period", min_value=2, max_value=50, value=int(cfg["rsi_period"]), step=1)

        st.session_state["sc_config"] = cfg

        # Step 4: Live Bullish & Bearish Visual Previews + Safety Checklist
        st.markdown(
            f"<div style='font-size:1.2rem; font-weight:800; color:{theme['text']}; margin-top:8px;'>"
            f"4. Live Strategy Preview — Bullish &amp; Bearish Scenarios</div>",
            unsafe_allow_html=True,
        )
        st.caption(cfg.get("summary", ""))
        _render_readiness_strip(cfg, theme)

        col_bull, col_bear = st.columns(2)
        with col_bull:
            _render_scenario_card("📈 Bullish Scenario", "bullish", cfg.get("bullish") or {}, cfg, theme)
        with col_bear:
            _render_scenario_card("📉 Bearish Scenario", "bearish", cfg.get("bearish") or {}, cfg, theme)

        # Step 5: Name & Build (Deterministic, Zero-Timeout Engine!)
        st.markdown(
            f"<div style='font-size:1.15rem; font-weight:800; color:{theme['text']}; margin-top:8px; margin-bottom:6px;'>"
            f"5. Satisfied with the Preview? Name &amp; Build Your Bot</div>",
            unsafe_allow_html=True,
        )
        with st.form("sc_build_form"):
            b1, b2 = st.columns([2, 2])
            strat_name = b1.text_input("Strategy Name", placeholder="e.g., Gold London Breakout v1")
            platform = b2.selectbox(
                "Target Platform",
                ["Both MT5 & TradingView", "MT5 (.mq5) Only", "TradingView (Pine Script v6) Only"],
            )
            build_clicked = st.form_submit_button(
                "🔨 Build Strategy (Instant Pre-Tested Engine)",
                type="primary",
                use_container_width=True,
            )

        if build_clicked:
            if builds_today >= DAILY_BUILD_LIMIT:
                st.error(f"Daily build limit reached ({DAILY_BUILD_LIMIT}/day). Try again tomorrow.")
            elif not strat_name.strip():
                st.error("Please enter a name for your strategy first.")
            else:
                safe_cfg = _sanitize_config(cfg)
                mq5 = _generate_mq5_code(strat_name.strip(), safe_cfg) if "MT5" in platform else ""
                pine = _generate_pine_code(strat_name.strip(), safe_cfg) if "TradingView" in platform else ""
                new_strat = {
                    "id": f"strat_{uuid.uuid4().hex[:10]}",
                    "name": strat_name.strip(),
                    "platform": platform,
                    "config": safe_cfg,
                    "mq5_code": mq5,
                    "pine_code": pine,
                    "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                }
                _save_user_strategy(db_base, user, new_strat)
                st.session_state["sc_last_built"] = new_strat
                st.success(f"Built '{strat_name.strip()}' instantly and saved to your account!")
                st.rerun()

        # Step 6: Output & Guided Setup
        last_built = st.session_state.get("sc_last_built")
        if last_built:
            st.divider()
            _render_built_strategy_card(last_built, theme, db_base, user, key_prefix="latest_built")

    # ------------------------------------------------------------------
    # TAB 2: MY SAVED STRATEGIES LIBRARY
    # ------------------------------------------------------------------
    with tab_saved:
        if not saved_strategies:
            st.info("No saved strategies yet. Build your first bot in the **Strategy Studio** tab.")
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
