#!/usr/bin/env python3
"""freetoken_backend.py - Pluggable ModelBackend for FreeToken (`ft serve`, e.g. Qwen4-35B-A3B-NVFP4).

Talks to any running OpenAI-compatible FreeToken server over HTTP (never launches a heavy 44 GB
model silently unless explicitly requested by the user!).
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests

from .base import ModelBackend

DEFAULT_FT_BIN = Path("/home/reneshizzle/.freetoken/venv/bin/ft")


class FreeTokenBackend(ModelBackend):
    name = "freetoken"

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_s: float = 120.0,
    ) -> None:
        env_url = os.environ.get("CATOS_FREETOKEN_URL") or os.environ.get("FREETOKEN_URL") or "http://127.0.0.1:8080/v1"
        self.base_url = (base_url or env_url).rstrip("/")
        self.model = model or os.environ.get("CATOS_FREETOKEN_MODEL") or "Qwen4-35B-A3B-uncensored-NVFP4"
        self.timeout_s = timeout_s
        self.active_lora: Optional[str] = None

    def health(self) -> Dict[str, Any]:
        try:
            r = requests.get(f"{self.base_url}/models", timeout=2.5)
            if r.status_code == 200:
                data = r.json()
                models = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)]
                if models and self.model not in models:
                    self.model = models[0]
                return {
                    "ok": True,
                    "backend": self.name,
                    "base_url": self.base_url,
                    "model": self.model,
                    "available_models": models,
                    "ft_bin_present": DEFAULT_FT_BIN.is_file(),
                }
            return {"ok": False, "backend": self.name, "base_url": self.base_url, "status_code": r.status_code}
        except Exception as ex:
            return {
                "ok": False,
                "backend": self.name,
                "base_url": self.base_url,
                "model": self.model,
                "ft_bin_present": DEFAULT_FT_BIN.is_file(),
                "error": str(ex),
            }

    def generate(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        r = requests.post(f"{self.base_url}/chat/completions", json=payload, timeout=self.timeout_s)
        r.raise_for_status()
        body = r.json()
        txt = body["choices"][0]["message"]["content"]
        return {
            "text": txt.strip(),
            "model": body.get("model", self.model),
            "backend": self.name,
            "usage": body.get("usage", {}),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def attach_lora(self, lora_path: Optional[Path]) -> Dict[str, Any]:
        self.active_lora = str(lora_path) if lora_path is not None else None
        return {
            "ok": True,
            "backend": self.name,
            "active_lora": self.active_lora,
            "note": "FreeToken serves base checkpoints; per-project adaptation runs via EigenBuddy + Torus credits",
        }

    def memory_stats(self) -> Dict[str, Any]:
        return {
            "backend": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "managed_externally_by_freetoken": True,
            "desktop_safe": True,
        }
