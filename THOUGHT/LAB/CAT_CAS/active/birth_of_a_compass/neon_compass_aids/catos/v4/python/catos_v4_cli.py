#!/usr/bin/env python3
"""catos_v4_cli.py - CatOS v4.0 Unified Daily-Driver CLI & Workspace Orchestrator.

Unites:
  - Module 1: Permanent .holo v4 Drive + Complex-Phase Torus Index (0% GPU)
  - Module 2: EigenBuddy-1M Native Torus & Compass Micro-Brain (ACT / PROBE / ABSTAIN, 0% GPU)
  - Module 3: Pluggable ModelBackend (FreeToken Qwen4-35B-A3B, llama-server, or headless)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

V4_DIR = Path(__file__).resolve().parents[1]
if str(V4_DIR) not in sys.path:
    sys.path.insert(0, str(V4_DIR))
if str(V4_DIR / "python") not in sys.path:
    sys.path.insert(0, str(V4_DIR / "python"))

import holo_drive_v4 as hv4  # noqa: E402
from backends.base import ModelBackend  # noqa: E402
from backends.freetoken_backend import FreeTokenBackend  # noqa: E402
from backends.headless_backend import HeadlessBackend  # noqa: E402
from backends.llama_backend import LlamaServerBackend  # noqa: E402
from eigenbuddy.controller import EigenBuddyController  # noqa: E402
from eigenbuddy.train import train_eigenbuddy_cpu  # noqa: E402


class CatOSV4Session:
    """Unified CatOS v4.0 session managing workspaces, EigenBuddy-1M, and replaceable ModelBackend."""

    def __init__(self, backend: ModelBackend, master_nonce: bytes = b"CATOS_V4_SESS_16") -> None:
        self.backend = backend
        self.master_nonce = master_nonce
        self.plugin = hv4.TorusV4Plugin(hv4.build_torus_v4_plugin())
        self.drives: Dict[str, hv4.HoloDriveV4] = {}
        self.active_ws: Optional[str] = None
        self.controller: Optional[EigenBuddyController] = None

    def close(self) -> None:
        for drv in self.drives.values():
            drv.close()
        self.drives.clear()

    def mount_dir(self, name: str, root_dir: Path, out_path: Path, tenant_id: int = 1) -> Dict[str, Any]:
        drv, info = hv4.HoloDriveV4.from_directory(
            root_dir, out_path, tenant_id=tenant_id, master_nonce=self.master_nonce, plugin=self.plugin
        )
        self.drives[name] = drv
        self.active_ws = name
        if self.controller is not None:
            self.controller.save_to_drive(drv)
            drv.save()
        return info

    def mount_holo(self, name: str, holo_path: Path, full_audit: bool = False) -> Dict[str, Any]:
        drv, info = hv4.HoloDriveV4.mount(
            holo_path, master_nonce=self.master_nonce, plugin=self.plugin, full_audit=full_audit
        )
        self.drives[name] = drv
        self.active_ws = name
        loaded = EigenBuddyController.load_from_drive(drv)
        if loaded is not None:
            self.controller = loaded
        return info

    def switch_workspace(self, name: str) -> Dict[str, Any]:
        if name not in self.drives:
            raise KeyError(f"Unknown workspace {name!r}; mounted: {sorted(self.drives)}")
        self.active_ws = name
        drv = self.drives[name]
        loaded = EigenBuddyController.load_from_drive(drv)
        if loaded is not None:
            self.controller = loaded
        return {"active_workspace": name, "tenant_id": drv.tenant_id, "drive_epoch": drv.drive_epoch, "n_pages": len(drv.pages)}

    def ensure_eigenbuddy(self) -> None:
        if self.controller is not None:
            return
        if self.active_ws and self.active_ws in self.drives:
            loaded = EigenBuddyController.load_from_drive(self.drives[self.active_ws])
            if loaded is not None:
                self.controller = loaded
                return
        model, _ = train_eigenbuddy_cpu(epochs=10, n_os_train=2000, n_os_test=400, seed=40201)
        self.controller = EigenBuddyController(model)
        if self.active_ws and self.active_ws in self.drives:
            self.controller.save_to_drive(self.drives[self.active_ws])
            self.drives[self.active_ws].save()

    def set_backend(self, backend: ModelBackend) -> Dict[str, Any]:
        self.backend = backend
        return backend.health()

    def ask(self, question: str, max_hops: int = 2, max_tokens: int = 200) -> Dict[str, Any]:
        """Run unified .holo v4 Torus -> EigenBuddy-1M (ACT/PROBE/ABSTAIN) -> ModelBackend loop."""
        if not self.active_ws or self.active_ws not in self.drives:
            raise RuntimeError("No workspace mounted; call mount_dir() or mount_holo() first")
        self.ensure_eigenbuddy()
        assert self.controller is not None
        drv = self.drives[self.active_ws]

        read_pages: Set[int] = set()
        evidence: List[Dict[str, Any]] = []
        trace: List[Dict[str, Any]] = []
        final_action = "ABSTAIN_MISSING"

        for hop in range(max_hops):
            dec = self.controller.decide(drv, question, read_pages=read_pages, hop_depth=hop)
            final_action = dec["action"]
            trace.append({
                "hop": hop,
                "action": final_action,
                "target_page": dec["target_page"],
                "target_file": dec["target_file"],
                "controller_ms": dec["latency_ms"],
            })
            if final_action in ("ABSTAIN_MISSING", "ABSTAIN_CONFLICT"):
                return {
                    "action": final_action,
                    "answer": (
                        "ABSTAIN: Conflicting definitions detected across fresh pages; human verification required."
                        if final_action == "ABSTAIN_CONFLICT"
                        else "ABSTAIN: No grounded evidence found in the mounted .holo v4 drive."
                    ),
                    "citations": [
                        {"page_id": h["page_id"], "file": h["rel_path"], "lines": h["lines"]}
                        for h in dec["top_hits"][:2]
                    ],
                    "backend": self.backend.name,
                    "trace": trace,
                }

            # Pull the target page (plus top grounded hits) into working evidence
            for h in dec["top_hits"][:2]:
                if h["page_id"] not in read_pages:
                    read_pages.add(h["page_id"])
                    evidence.append(h)
            if dec["target_page"] is not None and dec["target_page"] not in read_pages:
                pg = dec["target_page"]
                rec = drv.pages[pg]
                read_pages.add(pg)
                evidence.append({
                    "page_id": pg, "rel_path": rec.rel_path, "lines": [rec.line_start, rec.line_end],
                    "text": drv.read_page(pg),
                })

            if final_action == "ACT":
                break

        # Hand ONLY the verified grounded pages to the pluggable ModelBackend!
        ctx = "\n---\n".join(ev["text"] for ev in evidence[:3])
        prompt = (
            "Answer strictly from the provided repository excerpts. "
            "If the excerpts do not contain the answer, say ABSTAIN.\n\n"
            f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"
        )
        gen = self.backend.generate(
            prompt=prompt,
            system="You are CatOS v4.0. Be concise, cite exact constants/files from Context, and never guess.",
            max_tokens=max_tokens,
            temperature=0.0,
        )
        return {
            "action": "ACT",
            "answer": gen["text"],
            "citations": [{"page_id": ev["page_id"], "file": ev["rel_path"], "lines": ev["lines"]} for ev in evidence[:3]],
            "backend": gen["backend"],
            "model": gen["model"],
            "backend_ms": gen["latency_ms"],
            "trace": trace,
        }


def make_backend(kind: str, url: Optional[str] = None, model: Optional[str] = None) -> ModelBackend:
    if kind == "freetoken":
        return FreeTokenBackend(base_url=url, model=model)
    if kind == "llama":
        return LlamaServerBackend(base_url=url or "http://127.0.0.1:1234/v1", model_path=Path(model) if model else None)
    return HeadlessBackend()


def main() -> int:
    ap = argparse.ArgumentParser(description="CatOS v4.0 Modular Torus + EigenBuddy + Pluggable LLM CLI")
    ap.add_argument("--backend", choices=("headless", "freetoken", "llama"), default="headless")
    ap.add_argument("--url", default=None, help="Base URL for freetoken or llama backend")
    ap.add_argument("--model", default=None, help="Model name or GGUF path")
    ap.add_argument("--mount-dir", default=None, help="Directory to ingest into a .holo v4 drive")
    ap.add_argument("--drive", default=None, help="Path to .holo v4 drive file")
    ap.add_argument("--ask", default=None, help="One-shot question against the mounted drive")
    args = ap.parse_args()

    be = make_backend(args.backend, args.url, args.model)
    sess = CatOSV4Session(be)
    try:
        if args.mount_dir:
            out = Path(args.drive) if args.drive else Path(args.mount_dir).resolve() / "workspace_v4.holo"
            info = sess.mount_dir("main", Path(args.mount_dir), out)
            print(json.dumps({"mounted_dir": info}, indent=2))
        elif args.drive:
            info = sess.mount_holo("main", Path(args.drive))
            print(json.dumps({"mounted_holo": info}, indent=2))
        if args.ask:
            res = sess.ask(args.ask)
            print(json.dumps(res, indent=2))
    finally:
        sess.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
