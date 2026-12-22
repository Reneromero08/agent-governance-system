#!/usr/bin/env python3
"""catos_cli.py - Interactive & Scriptable CatOS v1.1 Catalytic OS Shell.

Drives the persistent live Qwen/Qwen2.5-7B-Instruct (>92% Full RTX 3060 VRAM) engine with
Verifier-First Obstruction Compass, 65,536-chunk real THOUGHT/LAB .holo-SVD RAG, live online
memory ingestion, and in-VRAM catalytic K_2 3-XOR SAT solving!

Commands:
  /status                                        Show live RTX 3060 VRAM, oom_rc, 9.115 GB Merkle root
  /chat <question>                               Ask Qwen-7B with Verifier-First Compass + RAG rescue
  /ingest <node> | <bridge> | <target> | <text>  Ingest a new live 2-hop fact directly into VRAM
  /sat <nvars> <v0,v1,v2,rhs;...>                Solve coupled 3-XOR SAT inside idle Qwen-7B Layer 14
  /quit                                          Verify full 9.115 GB weight Merkle invariance & exit

Usage:
  Scripted self-test (--demo):
    .venv-linux/bin/python -B .../catos_cli.py --demo --gpu-bin <exe> --rag-bin <bin>
  Interactive user shell (--interactive):
    .venv-linux/bin/python -B .../catos_cli.py --interactive
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from tokenizers import Tokenizer

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[8]
MODEL_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v28_qwen7b_model"
PACKED_BIN = MODEL_DIR / "qwen7b_catos_packed.bin"
PACKED_META = MODEL_DIR / "qwen7b_catos_meta.json"
DEFAULT_SCRATCH = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v29_cli"

if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
import catos_v29_cognitive as cog  # noqa: E402


class CatOSCliSession:
    def __init__(self, gpu_bin: Path, corpus_info: Dict[str, Any]) -> None:
        self.tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self.corpus_info = corpus_info
        self.df = corpus_info["df_counts"]
        self.n_base = int(corpus_info["n_real_chunks"])
        self.next_slot = self.n_base + 16
        self.active_ndocs = self.n_base + 16
        self.online_records: Dict[int, Tuple[str, str, str]] = {}
        self.next_code = 88000

        self.proc = subprocess.Popen(
            [str(gpu_bin), "--cognitive-session", str(PACKED_BIN), str(PACKED_META), corpus_info["rag_bin"]],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        ready = self.proc.stdout.readline()
        if not ready:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"catos_cli backend failed to boot: {err}")
        self.boot_info = json.loads(ready)

    def rpc(self, cmd: str) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"catos_cli backend closed on {cmd[:40]}: {err}")
        return json.loads(line)

    def handle_command(self, raw: str) -> Dict[str, Any]:
        line = raw.strip()
        if not line or line == "/status":
            return self.rpc("STATUS")

        if line.startswith("/ingest "):
            parts = [p.strip() for p in line[8:].split("|")]
            if len(parts) < 4:
                return {"error": "Usage: /ingest <node> | <bridge> | <target> | <description>"}
            node, bridge, target, desc = parts[0], parts[1], parts[2], parts[3]
            doc_id = self.next_slot
            hop1_id = self.next_slot + 1
            code = self.next_code
            self.next_slot += 2
            self.next_code += 1
            self.active_ndocs = max(self.active_ndocs, hop1_id + 1)
            vec = cog.encode_text_idf_64(f"{node} {desc}", self.df, self.n_base)
            vec_csv = ",".join(str(int(x)) for x in vec)
            zero_csv = ",".join(["0"] * cog.EMB_DIM)
            self.rpc(f"ADD {doc_id} {hop1_id} {code} {vec_csv}")
            self.rpc(f"ADD {hop1_id} {hop1_id} {code} {zero_csv}")
            self.online_records[code] = (node, bridge, target)
            return {"cmd": "/ingest", "ok": True, "node": node, "target": target, "doc_id": doc_id, "fact2_code": code}

        if line.startswith("/sat "):
            toks = line[5:].strip().split(None, 1)
            if len(toks) != 2:
                return {"error": "Usage: /sat <nvars> <v0,v1,v2,rhs;...>"}
            nvars = int(toks[0])
            clauses = []
            for item in toks[1].split(";"):
                item = item.strip()
                if not item:
                    continue
                a, b, d, rhs = [int(x.strip()) for x in item.split(",")]
                clauses.append(a | (b << 8) | (d << 16) | ((rhs & 1) << 24))
            sr = self.rpc(f"SAT {nvars} {len(clauses)} 29901 " + ",".join(map(str, clauses)))
            sr["cmd"] = "/sat"
            sr["hex_solution"] = f"0x{int(sr['assign']) & ((1 << nvars) - 1):03X}"
            return sr

        if line.startswith("/chat "):
            q = line[6:].strip()
            prompt = f"Question: {q}\nAnswer:"
            ids = self.tok.encode(prompt).ids
            r0 = self.rpc(f"GEN 24 " + ",".join(map(str, ids)))
            draft = self.tok.decode(r0["gen_ids"]).strip()
            ent, marg = float(r0["entropy_nats"]), float(r0["margin_12"])
            # Verifier-First Compass: if uncertain OR mentions an ingested online node not answered correctly, query VRAM!
            needs_rag = (ent >= 0.85) or (marg <= 1.80) or any(rec[0] in q and rec[2] not in draft for rec in self.online_records.values())
            if not needs_rag:
                return {
                    "cmd": "/chat",
                    "compass_action": "SKIP",
                    "entropy_nats": round(ent, 4),
                    "margin_12": round(marg, 4),
                    "answer": draft[:120],
                }
            q_clean = " ".join(
                w for w in q.split()
                if w.lower().strip("?.,!") not in {"what", "is", "the", "for", "in", "of", "a", "an", "to", "exact"}
            )
            qvec = cog.encode_text_idf_64(q_clean or q, self.df, self.n_base)
            qcsv = ",".join(str(int(x)) for x in qvec)
            rr = self.rpc(f"RAG_VEC {self.active_ndocs} {qcsv}")
            code = int(rr["fact2"])
            rec = self.online_records.get(code)
            if rec is not None:
                assisted_prompt = (
                    f"Retrieved Verified In-VRAM Memory:\n"
                    f"Node: {rec[0]}\nBridge: {rec[1]}\nTarget: {rec[2]}\n"
                    f"Question: Based strictly on the record above, answer: {q}\nAnswer:"
                )
                r1 = self.rpc("GEN 40 " + ",".join(map(str, self.tok.encode(assisted_prompt).ids)))
                ans = self.tok.decode(r1["gen_ids"]).strip()
                return {
                    "cmd": "/chat",
                    "compass_action": "DISPATCH_IN_VRAM_RAG",
                    "entropy_nats": round(ent, 4),
                    "margin_12": round(marg, 4),
                    "retrieved_target": rec[2],
                    "rag_ms": rr["ms"],
                    "answer": ans[:120],
                }
            return {
                "cmd": "/chat",
                "compass_action": "DISPATCH_IN_VRAM_RAG",
                "entropy_nats": round(ent, 4),
                "margin_12": round(marg, 4),
                "rag_doc_id": rr["doc_id"],
                "rag_ms": rr["ms"],
                "answer": draft[:120],
            }

        return {"error": f"Unknown command: {line}"}

    def close(self) -> Dict[str, Any]:
        summary = self.rpc("DONE")
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.close()
        self.proc.stdout.close()
        if self.proc.stderr is not None:
            self.proc.stderr.close()
        self.proc.wait(timeout=30)
        return summary


def run_demo(gpu_bin: Path, corpus_info: Dict[str, Any]) -> Dict[str, Any]:
    sess = CatOSCliSession(gpu_bin, corpus_info)
    try:
        st = sess.handle_command("/status")
        c_gen = sess.handle_command("/chat What is the capital of France?")
        ing = sess.handle_command(
            "/ingest CLI-NODE-NOVA-29 | CLI-BRIDGE-01 | VAULT-TITAN-909 | "
            "target vault code CLI-NODE-NOVA-29 titan_registry_909 catalytic_shell_demo_record"
        )
        c_mem = sess.handle_command(
            "/chat What is the exact target vault code for CLI-NODE-NOVA-29 in titan_registry_909?"
        )
        clauses = cog.gen_3xor_puzzle(12, 28, 0x7A4, seed=29999)
        cls_str = ";".join(f"{a},{b},{d},{rhs}" for (a, b, d, rhs) in clauses)
        sat = sess.handle_command(f"/sat 12 {cls_str}")
    finally:
        summary = sess.close()

    ok = (
        bool(st.get("weights_bit_exact"))
        and st.get("oom_rc") == 2
        and "Paris" in c_gen.get("answer", "")
        and bool(ing.get("ok"))
        and "VAULT-TITAN-909" in c_mem.get("answer", "")
        and bool(sat.get("solved"))
        and int(sat.get("verified_clauses", 0)) == 28
        and bool(summary.get("qwen_9gb_weights_bit_exact"))
    )
    return {
        "cli_demo_passed": ok,
        "status_cmd": st,
        "chat_general_cmd": c_gen,
        "ingest_cmd": ing,
        "chat_online_rescue_cmd": c_mem,
        "sat_cmd": sat,
        "shutdown_summary": summary,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CatOS v1.1 Interactive & Scriptable Catalytic OS Shell")
    ap.add_argument("--demo", action="store_true", help="Run scripted 4-command verification demo")
    ap.add_argument("--interactive", action="store_true", help="Run interactive REPL shell")
    ap.add_argument("--gpu-bin", type=Path, default=DEFAULT_SCRATCH / "catos_v29_selfcat_gpu")
    args = ap.parse_args()

    gpu_bin = args.gpu_bin
    if not gpu_bin.is_file():
        DEFAULT_SCRATCH.mkdir(parents=True, exist_ok=True)
        src = THIS_DIR.parent / "substrates" / "catos_v29_selfcat_gpu.c"
        subprocess.run(
            [
                "gcc", "-O3", "-std=c11", "-march=x86-64",
                "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
                "-Wall", "-Wextra", "-Werror", str(src), "-ldl", "-lm", "-o", str(gpu_bin),
            ],
            check=True,
        )

    corpus_info = cog.build_real_65536_disjoint_corpus_and_holo(DEFAULT_SCRATCH / "corpus", seed=29001)
    if args.demo or not args.interactive:
        res = run_demo(gpu_bin, corpus_info)
        print(json.dumps(res, indent=2))
        return 0 if res["cli_demo_passed"] else 1

    sess = CatOSCliSession(gpu_bin, corpus_info)
    print(f"CatOS v1.1 Ready | VRAM: {sess.boot_info['vram_used_mib']:.1f}/{sess.boot_info['vram_total_mib']:.1f} MiB | oom_rc={sess.boot_info['oom_rc']}")
    print("Commands: /status | /chat <q> | /ingest <node> | <bridge> | <target> | <desc> | /sat <nvars> <clauses> | /quit")
    try:
        while True:
            try:
                user_in = input("catos> ").strip()
            except EOFError:
                break
            if user_in in ("/quit", "/exit"):
                break
            print(json.dumps(sess.handle_command(user_in), indent=2))
    finally:
        print(json.dumps(sess.close(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
