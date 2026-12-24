"""Transcript reformatting through the OpenRouter API."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"


def summarize_with_openrouter(transcript: str, model: str) -> str:
    """Return a concise summary of a transcript using the OpenRouter API."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY must be set when using --summarize.")

    request_body = json.dumps(
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "reformat this text to be easily readable\n\n"
                        f"{transcript}"
                    ),
                }
            ],
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        OPENROUTER_ENDPOINT,
        data=request_body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenRouter API request failed: {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Could not reach the OpenRouter API: {error.reason}") from error

    try:
        summary = payload["choices"][0]["message"]["content"]
    except (IndexError, KeyError, TypeError) as error:
        raise RuntimeError("OpenRouter did not return a text summary.") from error
    if not isinstance(summary, str):
        raise RuntimeError("OpenRouter did not return a text summary.")
    return summary.strip()
