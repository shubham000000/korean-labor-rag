"""Minimal Gemini API client (REST). Free tier: no billing account means it cannot charge;
over the rate limit it returns 429, which we wait out."""

import json
import math
import os
import re
import time

import httpx

# Free-tier quotas are per model, so when one is used up we move to the next instead of waiting.
# flash-lite first: on the free tier it answers in ~3 s, while gemini-3.5-flash took 30-60 s
# (measured 2026-12-15). Answer quality of this setup: eval/results/answers_gemini.md.
MODELS = os.environ.get(
    "GEMINI_MODELS", "gemini-3.1-flash-lite,gemini-flash-lite-latest,gemini-3.5-flash"
).split(",")
MODEL = MODELS[0]
URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class GeminiError(RuntimeError):
    pass


def generate_json(
    prompt: str,
    schema: dict,
    system: str | None = None,
    models: list[str] | None = None,
    budget_s: float | None = None,
) -> tuple[dict, dict]:
    """Returns (parsed JSON, usageMetadata including the model that answered).

    budget_s: give up after about this long in total, so a chat user is not left waiting."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise GeminiError("GEMINI_API_KEY is not set")
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "responseSchema": schema},
    }
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    errors = []
    deadline = time.monotonic() + (budget_s if budget_s is not None else math.inf)
    for model in models or MODELS:
        for attempt in range(3):
            left = deadline - time.monotonic()
            if left < 1:
                raise GeminiError("; ".join([*errors, "out of time"]))
            try:
                r = httpx.post(
                    URL.format(model=model),
                    headers={"x-goog-api-key": key},
                    json=body,
                    timeout=min(30, left),
                )
            except httpx.TimeoutException:
                errors.append(f"{model}: timed out")
                break  # too slow for a chat page: try the next model
            if r.status_code == 429:
                m = re.search(r'"retryDelay":\s*"(\d+)', r.text)
                delay = int(m.group(1)) if m else None
                if delay is not None and delay <= 15 and delay + 2 < left and attempt < 2:
                    time.sleep(delay + 1)  # per-minute limit: a short wait is enough
                    continue
                errors.append(f"{model}: quota exceeded")
                break  # daily quota used up: try the next model now
            if r.status_code in (500, 503) and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code != 200:
                errors.append(f"{model}: HTTP {r.status_code}")
                break
            data = r.json()
            cand = (data.get("candidates") or [{}])[0]
            parts = cand.get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            if not text:
                errors.append(f"{model}: empty response ({cand.get('finishReason')})")
                break
            usage = data.get("usageMetadata", {})
            usage["model"] = data.get("modelVersion", model)
            return json.loads(text), usage
    raise GeminiError("; ".join(errors) or "no Gemini model available")
