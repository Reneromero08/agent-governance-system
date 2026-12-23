#!/usr/bin/env python3
"""base.py - CatOS v4.0 Clean 4-Method Pluggable ModelBackend Contract.

Any LLM runtime (FreeToken Qwen4-35B-A3B, llama-server Qwen3.5/LFM3/27B, OpenAI-compatible API,
frozen CatOS v3.1 kernel, or zero-LLM headless mode) plugs in behind these 4 methods without
touching .holo v4 or EigenBuddy-1M.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional


class ModelBackend(ABC):
    name: str = "base"

    @abstractmethod
    def health(self) -> Dict[str, Any]:
        """Return {'ok': bool, 'backend': str, 'model': str, ...} without altering GPU state."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """Return {'text': str, 'model': str, 'latency_ms': float, 'backend': str}."""

    @abstractmethod
    def attach_lora(self, lora_path: Optional[Path]) -> Dict[str, Any]:
        """Attach or clear a per-workspace LoRA adapter (if supported by backend)."""

    @abstractmethod
    def memory_stats(self) -> Dict[str, Any]:
        """Return desktop-safe memory usage summary (VRAM MiB used/budget, RAM MiB)."""
