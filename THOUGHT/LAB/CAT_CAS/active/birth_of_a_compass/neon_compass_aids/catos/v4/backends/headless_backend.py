#!/usr/bin/env python3
"""headless_backend.py - Zero-GPU Symbolic / Extractive Backend for Standalone EigenBuddy + .holo v4."""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .base import ModelBackend

DEFINE_RE = re.compile(r"^\s*#define\s+([A-Za-z_][A-Za-z0-9_]*)\s+([^\s/*]+)", re.MULTILINE)


class HeadlessBackend(ModelBackend):
    """0% GPU backend that synthesizes grounded extractive answers from retrieved .holo v4 pages."""

    name = "headless"

    def __init__(self) -> None:
        self.active_lora: Optional[str] = None

    def health(self) -> Dict[str, Any]:
        return {"ok": True, "backend": self.name, "model": "eigenbuddy-1m-headless", "gpu_vram_mib": 0.0}

    def generate(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        # Extract Question line & Context block from structured CatOS prompt
        q_m = re.search(r"Question:\s*(.+)", prompt)
        q_txt = q_m.group(1).strip() if q_m else prompt[:200]
        q_low = q_txt.lower()

        # Look for exact #define symbol matches mentioned in the question
        for m in DEFINE_RE.finditer(prompt):
            sym, val = m.group(1), m.group(2)
            if sym.lower() in q_low:
                return {
                    "text": f"{sym} = {val}",
                    "model": "eigenbuddy-1m-headless",
                    "backend": self.name,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }

        # Fallback: return the highest-overlap non-header line from retrieved context
        q_words = {w for w in re.findall(r"[A-Za-z0-9_]{3,}", q_low)}
        best_ln = ""
        best_hits = -1
        for ln in prompt.splitlines():
            s = ln.strip()
            if not s or s.startswith("Question:") or s.startswith("[FILE:") or s.startswith("Context:"):
                continue
            lw = set(re.findall(r"[A-Za-z0-9_]{3,}", s.lower()))
            hits = len(q_words & lw)
            if hits > best_hits:
                best_hits = hits
                best_ln = s
        return {
            "text": best_ln[: max(80, max_tokens * 4)] if best_ln else "No grounded match extracted.",
            "model": "eigenbuddy-1m-headless",
            "backend": self.name,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def attach_lora(self, lora_path: Optional[Path]) -> Dict[str, Any]:
        self.active_lora = str(lora_path) if lora_path is not None else None
        return {"ok": True, "backend": self.name, "active_lora": self.active_lora, "note": "headless tracks metadata only"}

    def memory_stats(self) -> Dict[str, Any]:
        return {"backend": self.name, "gpu_vram_mib": 0.0, "desktop_safe": True}
