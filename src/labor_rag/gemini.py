"""Minimal Gemini API client (REST). Free tier: no billing account means it cannot charge;
over the rate limit it returns 429, which we wait out."""

import json
import os
import re
import time

import httpx

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class GeminiError(RuntimeError):
    pass


def generate_json(
    prompt: str, schema: dict, system: str | None = None, model: str = MODEL, retries: int = 6
) -> tuple[dict, dict]:
    """Returns (parsed JSON, usageMetadata)."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise GeminiError("GEMINI_API_KEY is not set")
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "responseSchema": schema},
    }
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    for attempt in range(retries):
        r = httpx.post(
            URL.format(model=model), headers={"x-goog-api-key": key}, json=body, timeout=120
        )
        if r.status_code in (429, 500, 503):
            m = re.search(r'"retryDelay":\s*"(\d+)', r.text)
            time.sleep(int(m.group(1)) + 1 if m else min(60, 5 * 2**attempt))
            continue
        if r.status_code != 200:
            raise GeminiError(f"{r.status_code}: {r.text[:300]}")
        data = r.json()
        cand = (data.get("candidates") or [{}])[0]
        parts = cand.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if not text:
            raise GeminiError(f"empty response, finishReason={cand.get('finishReason')}")
        return json.loads(text), data.get("usageMetadata", {})
    raise GeminiError(f"still rate-limited after {retries} attempts")
