import asyncio
import time
import os
from datetime import date

# ── API Key ────────────────────────────────────────────────────────────────
_api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

# ── SDK Import ─────────────────────────────────────────────────────────────
# Use ONLY the new google-genai SDK (installed via requirements.txt)
try:
    from google import genai as _genai
    from google.genai import types as _types
    _client = _genai.Client(api_key=_api_key)
    print("✅ google.genai SDK loaded")
except Exception as _e:
    print(f"❌ CRITICAL: Failed to load google.genai SDK: {_e}")
    _genai  = None
    _types  = None
    _client = None

if _api_key:
    print(f"✅ Gemini API key loaded (starts with: {_api_key[:8]}...)")
else:
    print("❌ CRITICAL: No Gemini API key found! Set GEMINI_API_KEY in Render environment variables.")

MAX_CALLS_PER_DAY = 200
MAX_CALLS_PER_30S = 10

_calls_today     = 0
_today_date      = date.today()
_request_history = []
_lock            = asyncio.Lock()


def _reset_daily_if_needed():
    global _calls_today, _today_date
    today = date.today()
    if today != _today_date:
        _calls_today = 0
        _today_date  = today


async def ask_gemini(contents, system=None, model_name="gemini-1.5-flash",
                     history=None, safety_settings=None):
    global _calls_today, _request_history

    if not _api_key:
        return "❌ No Gemini API key configured. Set GEMINI_API_KEY in Render environment variables."

    if _client is None:
        return "❌ Gemini SDK failed to initialize. Check Render logs."

    async with _lock:
        _reset_daily_if_needed()

        if _calls_today >= MAX_CALLS_PER_DAY:
            return "⚠️ The daily limit for AI requests has been reached. Please try again tomorrow."

        now = time.time()
        _request_history = [t for t in _request_history if now - t < 30]
        if len(_request_history) >= MAX_CALLS_PER_30S:
            return "⏱️ The system is currently busy. Please try again in a few seconds!"

        _request_history.append(now)
        _calls_today += 1

    try:
        cfg = _types.GenerateContentConfig(
            system_instruction=system or "",
            max_output_tokens=1024,
        )

        all_messages = []

        # Add history
        if history:
            for turn in history:
                role  = turn.get("role", "user")
                parts = turn.get("parts", [])
                text  = parts[0].get("text", "") if parts and isinstance(parts[0], dict) else ""
                if text:
                    all_messages.append(
                        _types.Content(role=role, parts=[_types.Part(text=text)])
                    )

        # Add new message
        new_parts = []
        for item in contents:
            if isinstance(item, str):
                new_parts.append(_types.Part(text=item))
            else:
                # PIL Image
                import io as _io
                buf = _io.BytesIO()
                item.save(buf, format="PNG")
                new_parts.append(_types.Part(
                    inline_data=_types.Blob(mime_type="image/png", data=buf.getvalue())
                ))

        if new_parts:
            all_messages.append(_types.Content(role="user", parts=new_parts))

        response = await asyncio.to_thread(
            _client.models.generate_content,
            model=model_name,
            contents=all_messages,
            config=cfg,
        )

        return response.text.strip()

    except Exception as e:
        print(f"❌ Gemini Guard Core Error ({type(e).__name__}): {e}")
        raise e


def get_stats() -> dict:
    _reset_daily_if_needed()
    now = time.time()
    return {
        "calls_today":    _calls_today,
        "calls_this_30s": len([t for t in _request_history if now - t < 30]),
        "daily_limit":    MAX_CALLS_PER_DAY,
    }
