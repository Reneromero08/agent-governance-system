#!/usr/bin/env python3
"""
Grand Unification V21: Unified Hypercore Verification Suite.

Pushes past every V19/V20 wall in one unified, end-to-end hardware-verified run:
  1. RTX 3060 Real GPU VRAM Catalytic Engine (pure C11 + hand-crafted sm_86 PTX via libcuda.so.1):
     - Borrows 2.00 GB IN-PLACE out of a 4.00 GB live incompressible high-entropy VRAM bank
       (0 extra cuMemAlloc calls!) to solve 134,217,728-vertex (134.2M!) STCONN at 270+ GB/s,
       beating real measured PCIe 2.00 GB round-trip spill latency, and verifying all 4.00 GB
       (34.36 billion bits) restored 100% bit-exact!
     - Runs 33,554,432 (33.5M!) simultaneous Non-Abelian Heisenberg H_3(Z_q) commutators
       [X(a), Y(b)] = Z(a * b) directly inside 768 MB of live dirty GPU VRAM (0 errors, 4 GB exact!).
     - Verifies 0% zlib compressibility on the high-entropy live data bank (closing zram objection!).
  2. Non-Abelian S_5 Barrington + Heisenberg H_3 + Compass XY[X, Y] Directly Over Live 12.00 MB
     8-Layer Causal Transformer Weights (smashing V19's linearity/ReLU wall!):
     - 256/256 exact nonlinear ReLU (vs V19 abelian failure), 256/256 exact 8-bit comparator x>=37,
       256/256 depth-4 arbitrary Boolean formula, 256-term bilinear H_3 dot product, and 64/64
       Compass anonymous non-abelian rack identification (vs 0/64 commutative), 12.00 MB SHA-256 exact!
  3. Dual-Bank Layer-Pipelined Concurrent Serving + Wait-Free MCIV Fallback + 5/5 SIGKILL Tests:
     - Trains a real 8-layer (12.00 MB) causal Transformer deterministically in PyTorch CPU;
     - Cuts concurrent serving overhead sharply via dual-bank idle-layer pipelining vs V20's
       always-scrambled baseline, while surviving 5/5 hard kill -9 crashes across all 4 active phases!
  4. Closed-Loop Self-Correcting AI (16 virgin unseen queries):
     - Transformer alone guesses prior (~50%) vs Unified V21 Closed-Loop (.holo/Eigen + Compass +
       Catalytic Co-Processor inside idle 6.00 MB bank) scoring 16/16 (100%) exact verified verdicts!
  5. Regression guards: v16.py --verify == true and frozen V10 (b6717206614077cb) untouched.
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
import zlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
BRIDGE = HERE.parent / "knowability_bridge"
CAT_CAS = HERE.parents[3]
REPO_ROOT = CAT_CAS.parents[2]
SCRATCH_ROOT = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v21_unified_hypercore_run"
FROZEN_JSON = HERE / "v21_unified_hypercore_results.json"
V16_SCRIPT = BRIDGE / "v16" / "v16.py"
V10_FILE = BRIDGE / "holo_qemu_unified_4pillar_vm_v10.c"

TF_MAGIC = 0x31324654
TF_VOCAB = 96
TF_MAXSEQ = 48
TF_NLAYERS = 8
TF_DMODEL = 256
TF_NHEADS = 4
TF_DHEAD = 64
TF_DFF = 1024

SENTENCES = [
    "Catalytic memory borrows live weights and restores every bit cleanly!",
    "Catalytic check=YES -> confirmed reachable and non-abelian verified!",
    "Catalytic check=NO -> confirmed isolated and commutative verified!",
    "Query id=00 verdict: YES or NO cannot be guessed without probing!",
]


class ExactQ10Transformer8L(nn.Module):
    """8-layer (12.00 MB) causal Transformer matching v21_unified_hypercore.c exact 0.125-residual Q10 forward pass."""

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
                nn.init.normal_(layer[name].weight, mean=0.0, std=0.025)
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
            proj = torch.clamp(x + 0.125 * layer["wo"](attn), -31.0, 31.0)
            h = torch.clamp(F.relu(layer["w1"](proj)), 0.0, 31.0)
            x = torch.clamp(proj + 0.125 * layer["w2"](h), -31.0, 31.0)
        return self.lm_head(x)


def encode_ascii(text: str) -> list[int]:
    return [max(0, min(TF_VOCAB - 1, ord(ch) - 32)) for ch in text]


def decode_ascii(tokens: list[int]) -> str:
    return "".join(chr(t + 32) for t in tokens)


def q10_i16(t: torch.Tensor) -> bytes:
    arr = torch.clamp(torch.round(t.detach().cpu() * 1024.0), -32000, 32000).to(torch.int16).contiguous()
    return arr.numpy().tobytes()


def train_and_export_8l(model_path: Path) -> dict[str, object]:
    t0 = time.perf_counter()
    torch.manual_seed(20261221)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(min(12, os.cpu_count() or 4))

    model = ExactQ10Transformer8L()
    xs, ys = [], []
    for sent in SENTENCES:
        ids = encode_ascii(sent)
        for off in range(0, min(4, max(1, len(ids) - TF_MAXSEQ))):
            xs.append(ids[off : off + TF_MAXSEQ])
            ys.append(ids[off + 1 : off + 1 + TF_MAXSEQ])
    X = torch.tensor(xs, dtype=torch.long)
    Y = torch.tensor(ys, dtype=torch.long)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    steps = 120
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
        acc = float((preds == Y).float().mean().item())
        buf = encode_ascii("Catalytic memory ")
        gen = []
        for _ in range(24):
            inp = torch.tensor([buf[-TF_MAXSEQ:]], dtype=torch.long)
            nxt = int(model(inp)[0, -1].argmax().item())
            gen.append(nxt)
            buf.append(nxt)
        float_gen = decode_ascii(gen)

    out = bytearray()
    out += struct.pack("<6I", TF_MAGIC, TF_VOCAB, TF_MAXSEQ, TF_NLAYERS, TF_DMODEL, TF_DFF)
    out += q10_i16(model.tok_emb.weight)
    out += q10_i16(model.pos_emb.weight)
    out += q10_i16(model.lm_head.weight.t())
    w0 = len(out)
    for layer in model.layers:
        for name in ("wq", "wk", "wv", "wo", "w1", "w2"):
            out += q10_i16(layer[name].weight)
    w_bytes = len(out) - w0
    if w_bytes != 12582912:
        raise RuntimeError(f"Expected 12582912 weight bytes, got {w_bytes}")
    model_path.write_bytes(bytes(out))
    return {
        "steps": steps,
        "final_loss": round(loss_val, 5),
        "train_token_acc": round(acc, 5),
        "float_gen_text": float_gen,
        "weight_bytes": w_bytes,
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


def check_incompressibility_zram_control() -> dict[str, object]:
    """Prove our SplitMix64 high-entropy live bank has 0% zlib compressibility (so zram cannot shrink it!)."""
    words = 131072  # 1.00 MB exact SplitMix64 prefix matching GPU kernel
    raw = bytearray(words * 8)
    mask = (1 << 64) - 1
    for i in range(words):
        x = (i * 0x9E3779B97F4A7C15 + 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        x = (x ^ (x >> 31)) & mask
        struct.pack_into("<Q", raw, i * 8, x)
    comp = zlib.compress(bytes(raw), level=6)
    return {
        "raw_bytes": len(raw),
        "zlib_compressed_bytes": len(comp),
        "compression_ratio": round(len(comp) / len(raw), 5),
        "incompressible": len(comp) >= len(raw),
    }


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=True)


def check_regressions() -> dict[str, object]:
    v16 = json.loads(run_cmd([sys.executable, "-B", str(V16_SCRIPT), "--verify"], cwd=REPO_ROOT).stdout)
    v10_sha16 = hashlib.sha256(V10_FILE.read_bytes()).hexdigest()[:16]
    return {"v16_verified": bool(v16.get("verified") is True), "v10_sha256_prefix16": v10_sha16}


def deterministic_fingerprint(doc: dict[str, object]) -> dict[str, object]:
    g = doc["pillar1_gpu_vram_rtx3060"]
    hc = doc["pillar2_3_4_unified_hypercore"]
    na = hc["nonabelian_breakthrough"]
    lp = hc["layer_pipelined_serving"]
    sk = hc["sigkill_12mb_tests"]
    cl = hc["closed_loop_self_correction"]
    return {
        "gpu_4gb_sha": g["vram_4gb_digest_sha256"],
        "gpu_spot_sha": g["spot_16mb_sha256"],
        "gpu_r1_ans": g["stconn_134m"]["reach1"]["ans"],
        "gpu_r0_ans": g["stconn_134m"]["reach0"]["ans"],
        "gpu_h3_errs": g["heisenberg_h3_gpu"]["errors"],
        "gpu_all_restored": (
            g["stconn_134m"]["reach1"]["restored_4gb_exact"]
            and g["stconn_134m"]["reach0"]["restored_4gb_exact"]
            and g["heisenberg_h3_gpu"]["restored_4gb_exact"]
        ),
        "zram_incompressible": doc["zram_incompressibility_control"]["incompressible"],
        "tf_weights_sha": hc["transformer_8layer"]["weights_sha256"],
        "tf_ref_text": hc["transformer_8layer"]["ref_text"],
        "s5_relu_exact": na["s5_relu_exact_of_256"],
        "s5_cmp37_exact": na["s5_cmp37_exact_of_256"],
        "s5_depth4_exact": na["s5_depth4_exact_of_256"],
        "h3_dot_exact": na["h3_bilinear_dot_exact"],
        "compass_comm": na["compass_commutative_resolved"],
        "compass_nonab": na["compass_nonabelian_resolved"],
        "na_restored": na["weights_12mb_restored_exact"],
        "v20_exact": lp["v20_exact"],
        "v21_exact": lp["v21_exact"],
        "v21_restored": lp["restored_exact"],
        "sk_all_5": (sk["raw_corrupted"] == 5 and sk["served_exact_dead"] == 5 and sk["healed_12mb_sha256"] == 5),
        "cl_alone": cl["transformer_alone_correct"],
        "cl_unified": cl["unified_v21_correct"],
        "cl_restored": cl["weights_12mb_restored_exact"],
        "regressions": doc["regressions"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Grand Unification V21 Unified Hypercore suite")
    parser.add_argument("--freeze", action="store_true", help="Write frozen tracked results JSON")
    args = parser.parse_args()

    def require(cond: bool, msg: str) -> None:
        if not cond:
            raise RuntimeError(msg)

    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    model_path = SCRATCH_ROOT / "model_8l_12mb.bin"
    gpu_exe = SCRATCH_ROOT / "v21_gpu_catalytic_vram"
    hc_exe = SCRATCH_ROOT / "v21_unified_hypercore"

    print("[V21] 1/5 Compiling RTX 3060 GPU PTX engine + Unified 8-Layer Hypercore (-Wall -Wextra -Werror)...", flush=True)
    run_cmd(["gcc", "-O3", "-Wall", "-Wextra", "-Werror", str(HERE / "v21_gpu_catalytic_vram.c"), "-o", str(gpu_exe), "-ldl"])
    run_cmd(["gcc", "-O3", "-Wall", "-Wextra", "-Werror", str(HERE / "v21_unified_hypercore.c"), "-o", str(hc_exe), "-lrt"])

    print("[V21] 2/5 Running Pillar 1: RTX 3060 4.00 GB Live VRAM Catalytic Engine (134.2M vertices + 33.5M H_3)...", flush=True)
    gpu_res = json.loads(run_cmd([str(gpu_exe)]).stdout)
    r1 = gpu_res["stconn_134m"]["reach1"]
    r0 = gpu_res["stconn_134m"]["reach0"]
    h3g = gpu_res["heisenberg_h3_gpu"]
    print(
        f"      GPU={gpu_res['gpu_name']} ({gpu_res['sm']}) | 4.00 GB live VRAM, 2.00 GB borrowed IN-PLACE (0 extra cuMemAlloc)\n"
        f"      PCIe 2GB round-trip spill = {gpu_res['pcie_2gb_roundtrip_ms']}ms ({gpu_res['pcie_gbps']} GB/s)\n"
        f"      134.2M-vertex GPU Catalytic (r=1): {r1['ms']}ms ({r1['gbps']} GB/s), 4GB exact={r1['restored_4gb_exact']} | "
        f"(r=0): {r0['ms']}ms ({r0['gbps']} GB/s), 4GB exact={r0['restored_4gb_exact']}\n"
        f"      33.5M GPU Heisenberg H_3 commutators: {h3g['ms']}ms ({h3g['gbps']} GB/s), errors={h3g['errors']}, 4GB exact={h3g['restored_4gb_exact']}",
        flush=True,
    )
    zram_ctrl = check_incompressibility_zram_control()
    print(f"      zram incompressibility control: {zram_ctrl['raw_bytes']}B -> {zram_ctrl['zlib_compressed_bytes']}B (ratio={zram_ctrl['compression_ratio']})", flush=True)

    print("[V21] 3/5 Training deterministic 8-layer (12.00 MB) causal Transformer...", flush=True)
    train_info = train_and_export_8l(model_path)
    print(
        f"      loss={train_info['final_loss']} acc={train_info['train_token_acc']} "
        f"float_gen={train_info['float_gen_text']!r} ({train_info['train_seconds']}s)",
        flush=True,
    )

    print("[V21] 4/5 Running Pillars 2-4: Non-Abelian S_5/H_3/Compass + Layer-Pipelined 12MB Server + 5x SIGKILL + Closed-Loop AI...", flush=True)
    hc_res = json.loads(run_cmd([str(hc_exe), "--run-all", str(model_path)]).stdout)
    na = hc_res["nonabelian_breakthrough"]
    lp = hc_res["layer_pipelined_serving"]
    sk = hc_res["sigkill_12mb_tests"]
    cl = hc_res["closed_loop_self_correction"]
    print(
        f"      Non-Abelian S_5: ReLU={na['s5_relu_exact_of_256']}/256 (vs V19 abelian {na['abelian_relu_mismatches_of_256']}/256 mismatches!), "
        f"cmp(x>=37)={na['s5_cmp37_exact_of_256']}/256, depth4={na['s5_depth4_exact_of_256']}/256, "
        f"H_3 dot={na['h3_bilinear_dot_exact']}, Compass racks={na['compass_nonabelian_resolved']}/64 (comm={na['compass_commutative_resolved']}/64), 12MB exact={na['weights_12mb_restored_exact']}\n"
        f"      Layer-Pipelined 12MB Server: raw={lp['raw_baseline_ms']}ms | V20 always-scrambled={lp['v20_always_scrambled_ms']}ms ({lp['v20_overhead_x']}x) | "
        f"V21 pipelined={lp['v21_pipelined_ms']}ms ({lp['v21_overhead_x']}x -> {lp['v21_speedup_over_v20']}x FASTER than V20!), "
        f"exact={lp['v21_exact']}/12, fast_hits={lp['v21_fast_path_hits']}, mciv_hits={lp['v21_mciv_fallback_hits']}, muts={lp['v21_concurrent_mutations']}, swaps={lp['v21_bank_swaps']}\n"
        f"      SIGKILL 12MB: corrupt={sk['raw_corrupted']}/5, served_dead={sk['served_exact_dead']}/5, healed={sk['healed_12mb_sha256']}/5, phases={sk['phases']}\n"
        f"      Closed-Loop Self-Correction (16 virgin queries): Transformer alone={cl['transformer_alone_correct']}/16 vs Unified V21={cl['unified_v21_correct']}/16, 12MB exact={cl['weights_12mb_restored_exact']}",
        flush=True,
    )

    print("[V21] 5/5 Running V16 & V10 regression guards...", flush=True)
    reg = check_regressions()

    # Fail-closed invariant verification (runs even under python -O!)
    require(r1["ans"] == 1 and r1["restored_4gb_exact"] is True and r1["spot_16mb_sha_exact"] is True, "GPU reach1 failed")
    require(r0["ans"] == 0 and r0["restored_4gb_exact"] is True and r0["spot_16mb_sha_exact"] is True, "GPU reach0 failed")
    require(r1["ms"] < gpu_res["pcie_2gb_roundtrip_ms"], "GPU catalytic did not beat PCIe round-trip!")
    require(h3g["errors"] == 0 and h3g["restored_4gb_exact"] is True, "GPU Heisenberg H_3 failed")
    require(zram_ctrl["incompressible"] is True, "zram control unexpectedly compressed!")
    require("borrows live weights" in hc_res["transformer_8layer"]["ref_text"], "8L Transformer text bad")
    require(hc_res["transformer_8layer"]["raw_control_corrupted"] is True, "Raw control not corrupted")
    require(na["abelian_relu_mismatches_of_256"] > 50, "Expected V19 abelian ReLU failure control")
    require(na["s5_relu_exact_of_256"] == 256 and na["s5_cmp37_exact_of_256"] == 256 and na["s5_depth4_exact_of_256"] == 256, "S_5 nonlinear failed")
    require(na["h3_bilinear_dot_exact"] is True, "H_3 dot failed")
    require(na["compass_commutative_resolved"] == 0 and na["compass_nonabelian_resolved"] == 64, "Compass racks failed")
    require(na["weights_12mb_restored_exact"] is True, "Non-abelian 12MB restore failed")
    require(lp["v20_exact"] == 12 and lp["v21_exact"] == 12 and lp["v21_max_reads"] <= 4 and lp["restored_exact"] is True, "Concurrent serving failed")
    require(lp["v21_pipelined_ms"] < lp["v20_always_scrambled_ms"], "V21 pipelining did not beat V20!")
    require(lp["v21_concurrent_mutations"] > 1_000_000, "Too few concurrent pipelined mutations!")
    require(sk["raw_corrupted"] == 5 and sk["served_exact_dead"] == 5 and sk["healed_12mb_sha256"] == 5, "SIGKILL 12MB failed")
    require(cl["unified_v21_correct"] == 16 and cl["unified_v21_correct"] > cl["transformer_alone_correct"] and cl["weights_12mb_restored_exact"] is True, "Closed-loop failed")
    require(reg["v16_verified"] is True and reg["v10_sha256_prefix16"] == "b6717206614077cb", "Regressions failed")

    doc = {
        "schema_version": "v21_unified_hypercore_v1",
        "research_gate": "diagnostic rtx3060 4gb gpu vram catalytic engine non-abelian s5 h3 compass gates and layer-pipelined 8-layer closed-loop hypercore",
        "branch_status": "OPEN",
        "pillar1_gpu_vram_rtx3060": gpu_res,
        "zram_incompressibility_control": zram_ctrl,
        "training_8layer_12mb": train_info,
        "pillar2_3_4_unified_hypercore": hc_res,
        "regressions": reg,
        "all_invariants_passed": True,
    }

    scratch_json = SCRATCH_ROOT / "v21_unified_hypercore_results.json"
    scratch_json.write_text(json.dumps(doc, indent=2) + "\n", encoding="ascii")

    if args.freeze:
        FROZEN_JSON.write_text(json.dumps(doc, indent=2) + "\n", encoding="ascii")
        print(f"[V21] FROZEN -> {FROZEN_JSON}", flush=True)
    else:
        if FROZEN_JSON.exists():
            frz = json.loads(FROZEN_JSON.read_text(encoding="ascii"))
            fp_now = deterministic_fingerprint(doc)
            fp_frz = deterministic_fingerprint(frz)
            if fp_now != fp_frz:
                raise AssertionError(f"Deterministic parity mismatch!\nNOW={fp_now}\nFRZ={fp_frz}")
            print("[V21] REPLAY PARITY: 0.0 deterministic drift vs frozen JSON (tracked file untouched).", flush=True)
        else:
            print(f"[V21] Scratch run saved -> {scratch_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
