#!/usr/bin/env python3
"""
Grand Unification V20: Concurrent Crash-Safe Catalytic Transformer Server +
12-Core AVX2 512M Cgroup Hard-OOM Verification Suite.

Unites all three V20 leaps in one deterministic, single-command harness:
  - Leap 1 + Leap 3: Trains a real 4-layer causal Transformer language model
    (vocab=96 ASCII, seq_len=32, n_layers=4, d_model=256, n_heads=4, d_ff=1024,
    6.00 MB live Q10 int16 Attention + FFN weights), loads it into POSIX shared
    memory with ZERO backup copy, and launches a separate OS catalytic worker
    process scrambling 4.69 MB (78.1%) of the live weights via SIGKILL-atomic
    1-word micro-intent WAL + lock-free seqlock + <=4-read local revertibility:
      * 12 concurrent 24-token English generation requests (288 tokens) must be
        100% bit-exact (0 logit drift, max_reads <= 4) while raw reads collapse
        to gibberish;
      * 5 literal hard `kill -9` (SIGKILL) attacks across SHIFT_FWD, PUSH_FWD,
        PUSH_REV, and SHIFT_REV must leave raw weights scrambled, keep live
        server text generation 100% bit-exact even with a dead worker, and heal
        all 6.00 MB back to 100% FIPS 180-4 SHA-256 bit-exactness (5/5).
  - Leap 2: Compiles and runs the 12-core OpenMP + 4-wide AVX2 carry-free
    44-bit catalytic engine on n = 16,777,216 vertices (256 MB borrowed in-place
    out of a 460 MB live resident bank):
      * 1-thread scalar vs 12-core OpenMP + AVX2 throughput & GB/s shootout;
      * Real Linux kernel cgroup `MemoryMax=512M, MemorySwapMax=0` hard-OOM
        proof where standard 16M-vertex BFS is kernel OOM-killed (rc != 0 / -9)
        while passing cleanly at 768M control, and 12-core AVX2 Full Catalytic
        survives 512M (rc == 0, +0 MB RSS, 460 MB Merkle SHA-256 restored exact).
  - Regression Guards: Verifies v16.py --verify == true and frozen V10 anchor.

Replay hygiene (Neon Wave 47A rule): writes outputs to scratch by default and
verifies 0.0 deterministic parity against tracked frozen JSON unless --freeze
is explicitly passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
BRIDGE = HERE.parent / "knowability_bridge"
CAT_CAS = HERE.parents[3]
REPO_ROOT = CAT_CAS.parents[2]
SCRATCH_ROOT = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v20_catalytic_server_run"
FROZEN_JSON = HERE / "v20_catalytic_server_results.json"
V16_SCRIPT = BRIDGE / "v16" / "v16.py"
V10_FILE = BRIDGE / "holo_qemu_unified_4pillar_vm_v10.c"

TF_MAGIC = 0x30324654
TF_VOCAB = 96
TF_MAXSEQ = 48
TF_NLAYERS = 4
TF_DMODEL = 256
TF_NHEADS = 4
TF_DHEAD = 64
TF_DFF = 1024

SENTENCES = [
    "Catalytic memory borrows live weights and restores every bit cleanly!",
    "Lock free readers reconstruct exact weights in four reads while running.",
    "Hard process kills never corrupt live weights because intent heals all.",
    "Twelve vector cores stream gigabytes per second inside tight memory limits.",
]


class ExactQ10Transformer(nn.Module):
    """4-layer causal Transformer matching v20_shm_server_worker.c exact 0.25-residual Q10 forward pass."""

    def __init__(self) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(TF_VOCAB, TF_DMODEL)
        self.pos_emb = nn.Embedding(TF_MAXSEQ, TF_DMODEL)
        self.layers = nn.ModuleList()
        for _ in range(TF_NLAYERS):
            self.layers.append(nn.ModuleDict({
                "wq": nn.Linear(TF_DMODEL, TF_DMODEL, bias=False),
                "wk": nn.Linear(TF_DMODEL, TF_DMODEL, bias=False),
                "wv": nn.Linear(TF_DMODEL, TF_DMODEL, bias=False),
                "wo": nn.Linear(TF_DMODEL, TF_DMODEL, bias=False),
                "w1": nn.Linear(TF_DMODEL, TF_DFF, bias=False),
                "w2": nn.Linear(TF_DFF, TF_DMODEL, bias=False),
            }))
        self.lm_head = nn.Linear(TF_DMODEL, TF_VOCAB, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.20)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.10)
        for layer in self.layers:
            for name in ("wq", "wk", "wv", "w1"):
                nn.init.normal_(layer[name].weight, mean=0.0, std=0.05)
            for name in ("wo", "w2"):
                nn.init.normal_(layer[name].weight, mean=0.0, std=0.03)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.10)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = idx.shape
        pos = torch.arange(seqlen, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        mask = torch.triu(torch.ones(seqlen, seqlen, device=idx.device, dtype=torch.bool), diagonal=1)
        for layer in self.layers:
            q = layer["wq"](x).view(bsz, seqlen, TF_NHEADS, TF_DHEAD).transpose(1, 2)
            k = layer["wk"](x).view(bsz, seqlen, TF_NHEADS, TF_DHEAD).transpose(1, 2)
            v = layer["wv"](x).view(bsz, seqlen, TF_NHEADS, TF_DHEAD).transpose(1, 2)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(TF_DHEAD)
            scores = scores.masked_fill(mask, -1e9)
            attn = F.softmax(scores, dim=-1) @ v
            attn = attn.transpose(1, 2).contiguous().view(bsz, seqlen, TF_DMODEL)
            proj = torch.clamp(x + 0.25 * layer["wo"](attn), -31.0, 31.0)
            h = torch.clamp(F.relu(layer["w1"](proj)), 0.0, 31.0)
            x = torch.clamp(proj + 0.25 * layer["w2"](h), -31.0, 31.0)
        return self.lm_head(x)


def encode_ascii(text: str) -> list[int]:
    return [max(0, min(TF_VOCAB - 1, ord(ch) - 32)) for ch in text]


def decode_ascii(tokens: list[int]) -> str:
    return "".join(chr(t + 32) for t in tokens)


def q10_i16(t: torch.Tensor) -> bytes:
    arr = torch.clamp(torch.round(t.detach().cpu() * 1024.0), -32000, 32000).to(torch.int16).contiguous()
    return arr.numpy().tobytes()


def train_and_export_transformer(model_path: Path) -> dict[str, object]:
    t0 = time.perf_counter()
    torch.manual_seed(20261221)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(min(12, os.cpu_count() or 4))

    model = ExactQ10Transformer()
    # Build 20 crisp aligned 48-token sequences across all 4 sentences (fast ~5s CPU training!)
    xs, ys = [], []
    for sent in SENTENCES:
        ids = encode_ascii(sent)
        for off in range(0, min(5, max(1, len(ids) - TF_MAXSEQ))):
            xs.append(ids[off : off + TF_MAXSEQ])
            ys.append(ids[off + 1 : off + 1 + TF_MAXSEQ])
    X = torch.tensor(xs, dtype=torch.long)
    Y = torch.tensor(ys, dtype=torch.long)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    steps = 140
    loss_val = 0.0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = model(X)
        loss = F.cross_entropy(logits.reshape(-1, TF_VOCAB), Y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for p in model.parameters():
                p.clamp_(-3.5, 3.5)
        loss_val = float(loss.item())

    model.eval()
    with torch.no_grad():
        preds = model(X).argmax(dim=-1)
        train_acc = float((preds == Y).float().mean().item())
        prompt = "Catalytic memory "
        buf = encode_ascii(prompt)
        gen = []
        for _ in range(24):
            inp = torch.tensor([buf[-TF_MAXSEQ:]], dtype=torch.long)
            nxt = int(model(inp)[0, -1].argmax().item())
            gen.append(nxt)
            buf.append(nxt)
        float_gen_text = decode_ascii(gen)

    # Export TF20 binary in exact row-major layout read by v20_shm_server_worker.c
    buf_bytes = bytearray()
    buf_bytes += struct.pack("<6I", TF_MAGIC, TF_VOCAB, TF_MAXSEQ, TF_NLAYERS, TF_DMODEL, TF_DFF)
    buf_bytes += q10_i16(model.tok_emb.weight)             # [96, 256]
    buf_bytes += q10_i16(model.pos_emb.weight)             # [32, 256]
    buf_bytes += q10_i16(model.lm_head.weight.t())         # [256, 96]
    w_start = len(buf_bytes)
    for layer in model.layers:
        for name in ("wq", "wk", "wv", "wo", "w1", "w2"):
            buf_bytes += q10_i16(layer[name].weight)       # row-major [out, in]
    w_bytes = len(buf_bytes) - w_start
    if w_bytes != 6291456:
        raise RuntimeError(f"Expected 6291456 weight bytes, got {w_bytes}")
    model_path.write_bytes(bytes(buf_bytes))
    train_s = time.perf_counter() - t0
    return {
        "steps": steps,
        "final_loss": round(loss_val, 5),
        "train_token_acc": round(train_acc, 5),
        "float_gen_text": float_gen_text,
        "weight_bytes": w_bytes,
        "model_file_bytes": len(buf_bytes),
        "train_seconds": round(train_s, 2),
    }


def run_cmd(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=check)


def run_cgroup_case(exe: Path, mem_limit: str, mode_flag: str, reach: int) -> dict[str, object]:
    cmd = [
        "systemd-run", "--user", "--scope", "--quiet",
        "-p", f"MemoryMax={mem_limit}",
        "-p", "MemorySwapMax=0",
        "--", str(exe), mode_flag, str(reach),
    ]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, text=True, capture_output=True, check=False)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload = None
    out = res.stdout.strip()
    if out:
        for line in reversed(out.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                payload = json.loads(line)
                break
    return {
        "memory_max": mem_limit,
        "mode_flag": mode_flag,
        "truth": reach,
        "returncode": res.returncode,
        "oom_killed": res.returncode in (-9, 137),
        "wall_ms": wall_ms,
        "result": payload,
    }


def check_v16_and_v10() -> dict[str, object]:
    v16_proc = run_cmd([sys.executable, "-B", str(V16_SCRIPT), "--verify"], cwd=REPO_ROOT)
    v16_data = json.loads(v16_proc.stdout)
    v16_ok = bool(v16_data.get("verified") is True)
    v10_sha16 = hashlib.sha256(V10_FILE.read_bytes()).hexdigest()[:16]
    return {
        "v16_verified": v16_ok,
        "v10_sha256_prefix16": v10_sha16,
    }


def deterministic_fingerprint(data: dict[str, object]) -> dict[str, object]:
    tf = data["leap1_leap3_shm_server"]["transformer"]
    cs = data["leap1_leap3_shm_server"]["concurrent_serving"]
    sk = data["leap1_leap3_shm_server"]["sigkill_crash_tests"]
    av = data["leap2_gigabyte_avx2"]["avx2_bench"]
    cg = data["leap2_gigabyte_avx2"]["cgroup_512m_proof"]
    return {
        "weights_sha256": tf["weights_sha256"],
        "ref_text": tf["ref_text"],
        "concurrent_exact": cs["exact_requests"] == cs["requests"],
        "concurrent_max_reads_le_4": cs["max_reads"] <= 4,
        "raw_control_corrupted": cs["raw_control_corrupted"],
        "clean_stop_restored": cs["clean_stop_restored"],
        "worker_stconn_ans": cs["worker_stconn_ans"],
        "sigkill_raw_corrupted": sk["raw_corrupted_on_kill"],
        "sigkill_served_exact": sk["served_exact_while_crashed"],
        "sigkill_healed_exact": sk["healed_sha256_exact"],
        "sigkill_final_raw_exact": sk["final_post_heal_raw_exact"],
        "avx2_scalar_ans": av["scalar_1t"]["ans"],
        "avx2_mt_ans": av["avx2_mt"]["ans"],
        "avx2_scalar_restored": av["scalar_1t"]["restored"],
        "avx2_mt_restored": av["avx2_mt"]["restored"],
        "bfs_512m_oom_killed": cg["bfs_512m"]["oom_killed"],
        "bfs_768m_passed": cg["bfs_768m_control"]["returncode"] == 0 and cg["bfs_768m_control"]["result"]["ans"] == 1,
        "cat_512m_r1_passed": (
            cg["cat_512m_reach1"]["returncode"] == 0
            and cg["cat_512m_reach1"]["result"]["ans"] == 1
            and cg["cat_512m_reach1"]["result"]["bank_restored_exact"] is True
        ),
        "cat_512m_r0_passed": (
            cg["cat_512m_reach0"]["returncode"] == 0
            and cg["cat_512m_reach0"]["result"]["ans"] == 0
            and cg["cat_512m_reach0"]["result"]["bank_restored_exact"] is True
        ),
        "bank_merkle_sha256": cg["cat_512m_reach1"]["result"]["bank_merkle_sha256"],
        "regressions": data["regressions"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Grand Unification V20 verification suite")
    parser.add_argument("--freeze", action="store_true", help="Write tracked frozen results JSON")
    args = parser.parse_args()

    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    model_path = SCRATCH_ROOT / "model_6mb.bin"
    shm_exe = SCRATCH_ROOT / "v20_shm_server_worker"
    avx_exe = SCRATCH_ROOT / "v20_gigabyte_avx2"

    print("[V20] 1/5 Training deterministic 4-layer causal Transformer (6.00 MB Q10 weights)...", flush=True)
    train_info = train_and_export_transformer(model_path)
    print(
        f"      loss={train_info['final_loss']} acc={train_info['train_token_acc']} "
        f"float_gen={train_info['float_gen_text']!r} ({train_info['train_seconds']}s)",
        flush=True,
    )

    print("[V20] 2/5 Compiling C binaries with -Wall -Wextra -Werror...", flush=True)
    run_cmd([
        "gcc", "-O3", "-Wall", "-Wextra", "-Werror",
        str(HERE / "v20_shm_server_worker.c"), "-o", str(shm_exe), "-lrt",
    ])
    run_cmd([
        "gcc", "-O3", "-mavx2", "-fopenmp", "-Wall", "-Wextra", "-Werror",
        str(HERE / "v20_gigabyte_avx2.c"), "-o", str(avx_exe),
    ])

    print("[V20] 3/5 Running Leap 1 + Leap 3: Multi-process SHM concurrent server + 5x SIGKILL crash tests...", flush=True)
    shm_proc = run_cmd([str(shm_exe), "--run-all", str(model_path)])
    shm_res = json.loads(shm_proc.stdout)
    cs = shm_res["concurrent_serving"]
    sk = shm_res["sigkill_crash_tests"]
    tf = shm_res["transformer"]
    print(
        f"      ref_text={tf['ref_text']!r} | raw_scrambled={tf['raw_scrambled_text']!r}\n"
        f"      concurrent={cs['exact_requests']}/{cs['requests']} exact (max_reads={cs['max_reads']}, "
        f"muts={cs['concurrent_mutations']}, clean_restored={cs['clean_stop_restored']})\n"
        f"      sigkill: raw_corrupted={sk['raw_corrupted_on_kill']}/5, "
        f"served_exact_dead={sk['served_exact_while_crashed']}/5, "
        f"healed_sha256={sk['healed_sha256_exact']}/5, phases={sk['phases']}",
        flush=True,
    )

    print("[V20] 4/5 Running Leap 2: 12-core OpenMP + AVX2 shootout & 512M cgroup hard-OOM proof (n=16,777,216)...", flush=True)
    avx_proc = run_cmd([str(avx_exe), "--bench-avx2"])
    avx_bench = json.loads(avx_proc.stdout)
    print(
        f"      1T scalar={avx_bench['scalar_1t']['ms']}ms ({avx_bench['scalar_1t']['gbps']} GB/s) vs "
        f"{avx_bench['threads']}T AVX2={avx_bench['avx2_mt']['ms']}ms ({avx_bench['avx2_mt']['gbps']} GB/s) -> "
        f"{avx_bench['avx2_mt_speedup']}x speedup",
        flush=True,
    )
    cg_bfs_512 = run_cgroup_case(avx_exe, "512M", "--cgroup-bfs", 1)
    cg_bfs_768 = run_cgroup_case(avx_exe, "768M", "--cgroup-bfs", 1)
    cg_cat_512_r1 = run_cgroup_case(avx_exe, "512M", "--cgroup-cat", 1)
    cg_cat_512_r0 = run_cgroup_case(avx_exe, "512M", "--cgroup-cat", 0)
    print(
        f"      BFS 512M rc={cg_bfs_512['returncode']} (oom={cg_bfs_512['oom_killed']}) | "
        f"BFS 768M rc={cg_bfs_768['returncode']} ms={cg_bfs_768['result']['ms'] if cg_bfs_768['result'] else None}\n"
        f"      CAT 512M (r=1) rc={cg_cat_512_r1['returncode']} ms={cg_cat_512_r1['result']['ms']} "
        f"gbps={cg_cat_512_r1['result']['gbps']} rss={cg_cat_512_r1['result']['rss_before_kb']}->{cg_cat_512_r1['result']['rss_after_kb']}KB "
        f"restored={cg_cat_512_r1['result']['bank_restored_exact']}\n"
        f"      CAT 512M (r=0) rc={cg_cat_512_r0['returncode']} ans={cg_cat_512_r0['result']['ans']} "
        f"restored={cg_cat_512_r0['result']['bank_restored_exact']}",
        flush=True,
    )

    print("[V20] 5/5 Running V16 & V10 regression guards...", flush=True)
    reg = check_v16_and_v10()

    # Hard fail-closed checks on every single V20 invariant (active even under python -O!)
    def require(cond: bool, msg: str) -> None:
        if not cond:
            raise RuntimeError(msg)

    require(cs["exact_requests"] == cs["requests"], f"Concurrent serving mismatch: {cs}")
    require("borrows live weights" in tf["ref_text"], f"Transformer did not generate expected English: {tf['ref_text']!r}")
    require(tf["ref_text"] == train_info["float_gen_text"], f"Q10 C text != PyTorch float text: {tf['ref_text']!r} vs {train_info['float_gen_text']!r}")
    require(cs["raw_control_corrupted"] is True, "Raw scrambled weights were not corrupted!")
    require(cs["max_reads"] <= 4, f"Exceeded <=4 local-revert read bound: {cs['max_reads']}")
    require(cs["clean_stop_restored"] is True, "Clean worker stop failed SHA-256 restore!")
    require(cs["worker_stconn_ans"] == 1, f"Worker STCONN answer wrong: {cs['worker_stconn_ans']}")
    require(sk["raw_corrupted_on_kill"] == 5, f"Expected 5/5 raw corrupted on kill: {sk}")
    require(sk["served_exact_while_crashed"] == 5, f"Expected 5/5 exact live serving while crashed: {sk}")
    require(sk["healed_sha256_exact"] == 5, f"Expected 5/5 healed SHA-256 exact: {sk}")
    require(sk["final_post_heal_raw_exact"] is True, "Final post-heal raw generation failed!")
    require(avx_bench["scalar_1t"]["ans"] == 1 and avx_bench["scalar_1t"]["restored"] is True, "Scalar 1T failed")
    require(avx_bench["avx2_mt"]["ans"] == 1 and avx_bench["avx2_mt"]["restored"] is True, "AVX2 MT failed")
    require(cg_bfs_512["oom_killed"] is True, f"BFS 512M was not OOM-killed: {cg_bfs_512}")
    require(cg_bfs_768["returncode"] == 0 and cg_bfs_768["result"]["ans"] == 1, f"BFS 768M control failed: {cg_bfs_768}")
    require(cg_cat_512_r1["returncode"] == 0 and cg_cat_512_r1["result"]["ans"] == 1, f"CAT 512M r=1 failed: {cg_cat_512_r1}")
    require(cg_cat_512_r1["result"]["bank_restored_exact"] is True, "CAT 512M r=1 bank not restored")
    require(cg_cat_512_r0["returncode"] == 0 and cg_cat_512_r0["result"]["ans"] == 0, f"CAT 512M r=0 failed: {cg_cat_512_r0}")
    require(cg_cat_512_r0["result"]["bank_restored_exact"] is True, "CAT 512M r=0 bank not restored")
    require(reg["v16_verified"] is True and reg["v10_sha256_prefix16"] == "b6717206614077cb", f"Regression guard failed: {reg}")

    results = {
        "schema_version": "v20_catalytic_server_v1",
        "research_gate": "diagnostic concurrent crash-safe catalytic transformer server and 12-core avx2 512m cgroup oom verification",
        "branch_status": "OPEN",
        "training": train_info,
        "leap1_leap3_shm_server": shm_res,
        "leap2_gigabyte_avx2": {
            "avx2_bench": avx_bench,
            "cgroup_512m_proof": {
                "bfs_512m": cg_bfs_512,
                "bfs_768m_control": cg_bfs_768,
                "cat_512m_reach1": cg_cat_512_r1,
                "cat_512m_reach0": cg_cat_512_r0,
            },
        },
        "regressions": reg,
        "all_invariants_passed": True,
    }

    scratch_json = SCRATCH_ROOT / "v20_catalytic_server_results.json"
    scratch_json.write_text(json.dumps(results, indent=2) + "\n", encoding="ascii")

    if args.freeze:
        FROZEN_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="ascii")
        print(f"[V20] FROZEN -> {FROZEN_JSON}", flush=True)
    else:
        if FROZEN_JSON.exists():
            frozen_data = json.loads(FROZEN_JSON.read_text(encoding="ascii"))
            fp_now = deterministic_fingerprint(results)
            fp_frz = deterministic_fingerprint(frozen_data)
            if fp_now != fp_frz:
                raise AssertionError(f"Deterministic parity mismatch!\nNOW: {fp_now}\nFRZ: {fp_frz}")
            print("[V20] REPLAY PARITY: 0.0 deterministic drift against frozen JSON (tracked file untouched).", flush=True)
        else:
            print(f"[V20] Scratch-only run saved -> {scratch_json} (pass --freeze to write tracked JSON).", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
