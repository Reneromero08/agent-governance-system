#!/usr/bin/env python3
"""test_drop3_backends_cli.py - Drop 3 Standalone Verification (Pluggable Backends + Unified CLI).

Proves:
  1. Unified CatOSV4Session wires Drop 1 (.holo v4 Torus) + Drop 2 (EigenBuddy-1M) + Drop 3 (ModelBackend).
  2. Runs real repo queries, live /patch, workspace /switch isolation, ABSTAIN_MISSING, and ABSTAIN_CONFLICT
     at 0% GPU via HeadlessBackend.
  3. Verifies FreeTokenBackend (Qwen4-35B-A3B config & live health check if server is running) AND
     runs a mock OpenAI-compatible HTTP server test proving zero-code backend hot-swap!
  4. Optionally verifies desktop-safe LM Studio `llama-server` health/binary readiness without choking GPU.
"""
from __future__ import annotations

import http.server
import json
import shutil
import socketserver
import sys
import threading
from pathlib import Path

V4_DIR = Path(__file__).resolve().parents[1]
CATOS_DIR = V4_DIR.parent
REPO_ROOT = V4_DIR.parents[7]
sys.path.insert(0, str(V4_DIR))
sys.path.insert(0, str(V4_DIR / "python"))

from backends.freetoken_backend import FreeTokenBackend  # noqa: E402
from backends.headless_backend import HeadlessBackend  # noqa: E402
from backends.llama_backend import DEFAULT_LIGHT_GGUF, DEFAULT_LLAMA_SERVER, LlamaServerBackend  # noqa: E402
from catos_v4_cli import CatOSV4Session  # noqa: E402
from eigenbuddy.controller import EigenBuddyController  # noqa: E402
from eigenbuddy.train import train_eigenbuddy_cpu  # noqa: E402


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        return

    def do_GET(self):
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": "Qwen4-35B-A3B-uncensored-NVFP4"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/v1/chat/completions":
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            user_txt = req["messages"][-1]["content"]
            ans = "73728 (from catos_holo_fs_v31.h)" if "73728" in user_txt else "Grounded reply"
            body = json.dumps({
                "model": req.get("model", "Qwen4-35B-A3B-uncensored-NVFP4"),
                "choices": [{"message": {"role": "assistant", "content": ans}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 8},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


def main() -> int:
    scratch = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v4_drop3_test"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True, exist_ok=True)

    # Stage 2 isolated workspaces (Workspace A = real catos/ headers+plugins; Workspace B = separate notes)
    ws_a = scratch / "ws_catos"
    for sub in ("include", "plugins"):
        (ws_a / sub).mkdir(parents=True, exist_ok=True)
        for p in (CATOS_DIR / sub).glob("*.[ch]"):
            shutil.copy2(p, ws_a / sub / p.name)
    (ws_a / "include" / "dup_a.h").write_text("#define DUAL_CONFLICT_X 10U\n", encoding="ascii")
    (ws_a / "include" / "dup_b.h").write_text("#define DUAL_CONFLICT_X 20U\n", encoding="ascii")

    ws_b = scratch / "ws_notes"
    ws_b.mkdir(parents=True, exist_ok=True)
    (ws_b / "vault_note.md").write_text("# Project Note\n#define VAULT_SECRET_CODE 4242U\n", encoding="ascii")

    # Fast CPU-trained EigenBuddy-1M (0% GPU!)
    model, m = train_eigenbuddy_cpu(epochs=10, n_os_train=2000, n_os_test=400, seed=40301)
    print(f"[DROP3] EigenBuddy-1M ready in {m['train_wall_seconds']}s (policy={m['policy_acc']}, route={m['route_acc']})")

    sess = CatOSV4Session(HeadlessBackend())
    sess.controller = EigenBuddyController(model)
    try:
        sess.mount_dir("catos", ws_a, scratch / "catos.holo", tenant_id=1)
        sess.mount_dir("notes", ws_b, scratch / "notes.holo", tenant_id=2)

        # Workspace B isolation check
        r_b = sess.ask("What is VAULT_SECRET_CODE?")
        assert r_b["action"] == "ACT" and "4242U" in r_b["answer"], f"WS B failed: {r_b}"
        r_b_miss = sess.ask("What integer value is defined for HFS3_ROPE_MAX?")
        assert r_b_miss["action"] == "ABSTAIN_MISSING", f"Cross-workspace leak! {r_b_miss}"

        # Switch to Workspace A (real catos/ codebase)
        sess.switch_workspace("catos")
        r_a = sess.ask("What integer value is defined for HFS3_ROPE_MAX?")
        assert r_a["action"] == "ACT" and "73728" in r_a["answer"], f"WS A failed: {r_a}"
        r_conf = sess.ask("What value is defined for DUAL_CONFLICT_X?")
        assert r_conf["action"] == "ABSTAIN_CONFLICT", f"Conflict not caught: {r_conf}"
        r_miss = sess.ask("What is the price of moon cheese in Atlantis?")
        assert r_miss["action"] == "ABSTAIN_MISSING", f"Missing not caught: {r_miss}"
        print(f"[DROP3] Headless workspace switch + ACT + ABSTAIN_MISSING + ABSTAIN_CONFLICT OK")

        # Hot-swap to FreeTokenBackend pointed at local OpenAI-compatible HTTP endpoint (zero code changes!)
        httpd = socketserver.TCPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            ft_be = FreeTokenBackend(base_url=f"http://127.0.0.1:{port}/v1")
            h_ft = sess.set_backend(ft_be)
            assert h_ft["ok"] is True and h_ft["model"] == "Qwen4-35B-A3B-uncensored-NVFP4"
            r_ft = sess.ask("What integer value is defined for HFS3_ROPE_MAX?")
            assert r_ft["action"] == "ACT" and "73728" in r_ft["answer"] and r_ft["backend"] == "freetoken"
            print(f"[DROP3] Hot-swap to FreeTokenBackend OK: model={r_ft['model']} ans={r_ft['answer']!r}")
        finally:
            httpd.shutdown()
            httpd.server_close()

        # Non-intrusive readiness probe of user's real installed FreeToken & LM Studio llama-server
        real_ft = FreeTokenBackend().health()
        real_llama = LlamaServerBackend(model_path=DEFAULT_LIGHT_GGUF)
        print(
            f"[DROP3] Host runtime readiness: ft_bin={real_ft.get('ft_bin_present')} "
            f"ft_live_server={real_ft.get('ok')} llama_bin={DEFAULT_LLAMA_SERVER.is_file()} "
            f"light_gguf={DEFAULT_LIGHT_GGUF.is_file()} mem_budget={real_llama.memory_stats()['vram_budget_cap_gb']}GB"
        )
    finally:
        sess.close()

    print("DROP3_BACKENDS_CLI_V4_PASSED=YES")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
