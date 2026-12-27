"""Optional Gemini REST API client using Python standard library only."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


class GeminiClient:
    """Lightweight Gemini generateContent client activated when GEMINI_API_KEY is set."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
        self.model = (model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")).strip()
        self.timeout = timeout

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def generate_reply(self, message: str, history: list[dict[str, Any]]) -> str | None:
        """Call Gemini API with recent session turns; return reply text or None on failure."""
        if not self.enabled:
            return None

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        contents = []
        for turn in history[-8:]:
            role = "model" if turn["role"] == "bot" else "user"
            contents.append({"role": role, "parts": [{"text": turn["text"]}]})
        contents.append({"role": "user", "parts": [{"text": message}]})

        payload = {
            "systemInstruction": {
                "parts": [
                    {
                        "text": (
                            "You are Nova, a concise, accurate, friendly chatbot running inside "
                            "a Python and Flask web & CLI application. Keep answers clear and helpful."
                        )
                    }
                ]
            },
            "contents": contents,
        }

        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError):
            return None

        candidates = data.get("candidates") or []
        if not candidates:
            return None
        parts = candidates[0].get("content", {}).get("parts", [])
        text_parts = [p.get("text", "") for p in parts if p.get("text")]
        reply = "\n".join(text_parts).strip()
        return reply or None
