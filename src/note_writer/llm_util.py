"""
Open-weight model via Nebius Token Factory (OpenAI-compatible chat completions).
Default model: deepseek-ai/DeepSeek-V4.1-Flash-1017 (named on the WSDM Cup registration form as a
<50B-active-parameter example). Prices per 1M tokens come from the Nebius /v1/models listing (12/12).
"""

import json
import os
import re
import threading
import time
from collections import Counter
from typing import Tuple

import requests

BASE_URL = os.getenv("NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1")
MODEL = os.getenv("LLM_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash-1017")
_IN_PER_M = float(os.getenv("LLM_INPUT_USD_PER_M", "0.30"))
_OUT_PER_M = float(os.getenv("LLM_OUTPUT_USD_PER_M", "1.20"))

SERVED: Counter = Counter()  # calls per model id, as named in the responses (saved in the ledger for the audit)
_served_lock = threading.Lock()


def chat_json(system: str, user: str, max_tokens: int = 1500) -> Tuple[dict, float]:
    """
    One chat call that must answer with a JSON object. Returns (parsed JSON, cost in USD).
    The model reasons before answering; if reasoning uses up the token budget the answer comes back
    empty, so retry once with a larger budget.
    """
    total = 0.0
    for budget in (max_tokens, max_tokens * 2, max_tokens * 3):
        out, cost = _chat_json_once(system, user, budget)
        total += cost
        if out is not None:
            return out, total
    raise Exception(f"LLM returned no JSON (cost ${total:.4f})")


def _chat_json_once(system: str, user: str, max_tokens: int):
    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0.2,
        "max_tokens": max_tokens,
        # No "response_format": on 12/26 from about 08:30 UTC the provider's JSON mode turned good answers into
        # {"decision": null, ...} (0 of 16 valid, against 16 of 16 without it). The prompts ask for JSON anyway.
    }
    headers = {"Authorization": f"Bearer {os.getenv('NEBIUS_API_KEY', '')}", "Content-Type": "application/json"}
    for attempt in range(3):
        try:
            r = requests.post(f"{BASE_URL}/chat/completions", headers=headers, json=payload, timeout=180)
        except requests.Timeout:
            if attempt < 1:
                continue  # one retry on a read timeout
            raise Exception("LLM timeout (180s, retried once)")
        if r.status_code in (429, 500, 502, 503, 504, 529) and attempt < 2:
            time.sleep(10 * (attempt + 1))
            continue
        break
    if r.status_code != 200:
        raise Exception(f"LLM error {r.status_code}: {r.text[:300]}")
    data = r.json()
    with _served_lock:
        SERVED[str(data.get("model") or "not named in the response")] += 1
    usage = data.get("usage") or {}
    cost = (usage.get("prompt_tokens", 0) or 0) / 1e6 * _IN_PER_M + (usage.get("completion_tokens", 0) or 0) / 1e6 * _OUT_PER_M
    msg = data["choices"][0]["message"]
    for text in (msg.get("content") or "", msg.get("reasoning_content") or ""):
        parsed = _parse_json(text)
        if parsed is not None:
            return parsed, cost
    return None, cost


def _parse_json(text: str):
    """Lenient JSON extraction: strips code fences, allows raw newlines in strings (strict=False),
    and falls back to the last {...} block."""
    text = re.sub(r"```(?:json)?", "", text)
    candidates = []
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        candidates.append(m.group(0))
    candidates += re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text)[::-1]
    for c in candidates:
        try:
            out = json.loads(c, strict=False)
            if isinstance(out, dict):
                return out
        except json.JSONDecodeError:
            continue
    return None
