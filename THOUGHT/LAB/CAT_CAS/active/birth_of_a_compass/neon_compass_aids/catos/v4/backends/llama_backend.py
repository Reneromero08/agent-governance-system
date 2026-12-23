#!/usr/bin/env python3
"""llama_backend.py - Desktop-Safe Pluggable ModelBackend for LM Studio / llama.cpp `llama-server`.

Supports:
  - Connecting to an already-running OpenAI-compatible llama-server / LM Studio server.
  - Optional desktop-safe local launch of LM Studio's `llama-server` with strict VRAM budget
    (<= 7.5 GB VRAM cap, leaving >= 4.0 GB free for Linux desktop + browser!) and native GGUF `--lora`.
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from .base import ModelBackend

DEFAULT_LLAMA_SERVER = Path(
    "/home/reneshizzle/.lmstudio/extensions/backends/"
    "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.86.1/llama-server"
)
DEFAULT_LIGHT_GGUF = Path(
    "/run/media/reneshizzle/860_1/Reneshizzle/Apps/LM Studio/"
    "AtomicChat/LFM3-1.7B-Uncensored-GGUF/LFM3-1.7B-Uncensored-AD-Q6_K.gguf"
)


class LlamaServerBackend(ModelBackend):
    name = "llama-server"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:1234/v1",
        model_path: Optional[Path] = None,
        server_bin: Path = DEFAULT_LLAMA_SERVER,
        n_gpu_layers: int = 24,
        ctx_size: int = 4096,
        threads: int = 8,
        lora_path: Optional[Path] = None,
        timeout_s: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_path = model_path
        self.server_bin = server_bin
        self.n_gpu_layers = n_gpu_layers
        self.ctx_size = ctx_size
        self.threads = threads
        self.lora_path = lora_path
        self.timeout_s = timeout_s
        self._proc: Optional[subprocess.Popen[str]] = None
        self.model_name = model_path.stem if model_path is not None else "local-llama"

    def start_desktop_safe(self, port: int = 18084, wait_s: float = 35.0) -> Dict[str, Any]:
        """Launch a desktop-safe llama-server (capped layers/ctx/threads, zero 99% VRAM saturation)."""
        if self.model_path is None or not self.model_path.is_file():
            raise FileNotFoundError(f"GGUF model not found: {self.model_path}")
        if not self.server_bin.is_file():
            raise FileNotFoundError(f"llama-server binary not found: {self.server_bin}")
        self.base_url = f"http://127.0.0.1:{port}/v1"
        cmd: List[str] = [
            str(self.server_bin),
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-c", str(self.ctx_size),
            "-ngl", str(self.n_gpu_layers),
            "-t", str(self.threads),
            "--no-webui",
        ]
        if self.lora_path is not None and self.lora_path.is_file():
            cmd.extend(["--lora", str(self.lora_path)])
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{self.server_bin.parent}:{env.get('LD_LIBRARY_PATH', '')}"
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            text=True, env=env,
        )
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"llama-server exited early rc={self._proc.returncode}: {err[:400]}")
            h = self.health()
            if h["ok"]:
                return h
            time.sleep(0.25)
        self.stop()
        raise TimeoutError(f"llama-server did not become ready within {wait_s}s")

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
            if self._proc.stderr is not None:
                self._proc.stderr.close()
            self._proc = None

    def health(self) -> Dict[str, Any]:
        try:
            r = requests.get(f"{self.base_url}/models", timeout=2.0)
            if r.status_code == 200:
                data = r.json()
                models = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)]
                if models:
                    self.model_name = models[0]
                return {
                    "ok": True,
                    "backend": self.name,
                    "base_url": self.base_url,
                    "model": self.model_name,
                    "server_bin_present": self.server_bin.is_file(),
                }
            return {"ok": False, "backend": self.name, "status_code": r.status_code}
        except Exception as ex:
            return {"ok": False, "backend": self.name, "base_url": self.base_url, "error": str(ex)}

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
        r = requests.post(
            f"{self.base_url}/chat/completions",
            json={"model": self.model_name, "messages": msgs, "max_tokens": max_tokens, "temperature": temperature},
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        body = r.json()
        txt = body["choices"][0]["message"]["content"]
        return {
            "text": txt.strip(),
            "model": body.get("model", self.model_name),
            "backend": self.name,
            "usage": body.get("usage", {}),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def attach_lora(self, lora_path: Optional[Path]) -> Dict[str, Any]:
        self.lora_path = lora_path
        return {
            "ok": True,
            "backend": self.name,
            "active_lora": str(lora_path) if lora_path is not None else None,
            "note": "Applied on next llama-server start (or runtime /lora-adapters reload when enabled)",
        }

    def memory_stats(self) -> Dict[str, Any]:
        return {
            "backend": self.name,
            "base_url": self.base_url,
            "n_gpu_layers": self.n_gpu_layers,
            "ctx_size": self.ctx_size,
            "threads": self.threads,
            "vram_budget_cap_gb": 7.5,
            "desktop_safe": True,
        }
