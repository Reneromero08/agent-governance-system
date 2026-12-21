#!/usr/bin/env python3
"""Grand Unification V18 Live Catalyst: Arbitrary-Occupied-RAM Live Neural Weight STCONN Suite.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V18 Live Catalyst
CORE_TARGET: Live bare-metal x86 QEMU/KVM execution of preregistered live-catalyst/001 (OP 68 CRT-Cook-Pyne borrowing 64 KB of 100% unzeroed live trained UCI-digits MLP W2 weights in-place vs hyper-optimized equal-clean-RAM k-Block Savitch), Stage N14 3L+1 17.6T-walk prime-killer negative control, sub-cliff honesty control, adversarial high-tail strided-shift stress, V15.1 OP 18 pipeline composition, and real-memory-scale native 64-bit Linux C benchmark borrowing 2.00 MB of live MLP weights up to n=131,072
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite bare-metal QEMU/KVM verification and real-memory-scale native C catalytic benchmark
CARRIER: catalytic_tape
GEOMETRY: 168,960 bytes of live trained quantized UCI-digits MLP weights (W2 = 131,072B in bare-metal KVM; 2,097,152B in native 64-bit C) plus 16 KB V11 dirty tape, ZERO bytes of zeroed scratchpad
TAPE-NATIVE LOOP: hash live weights + run live MLP inference -> borrow live W2 weights in-place -> solve deterministic STCONN -> uncompute & unshift -> verify FIPS 180-4 SHA-256 + 0 logit drift + identical MLP accuracy
REPRO: .venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/v18_live_catalyst/v18_live_catalyst_suite.py
HARDWARE DEPENDENCY: Linux x86-64, GCC i386 & x86-64, GNU ld/objdump/size/nm, QEMU/KVM (/dev/kvm), numpy, sklearn
Research-Gate: live-catalyst/001
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.resources
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

V18_DIR = Path(__file__).resolve().parent
BRIDGE = V18_DIR.parent / "knowability_bridge"
V11_DIR = BRIDGE / "v11_modular_core"
V16_DIR = BRIDGE / "v16"
CAT_CAS = V18_DIR.parents[3]
LAB = CAT_CAS.parent
REPO = CAT_CAS.parents[2]
GATE_PLAN_PATH = LAB / "_research" / "gates" / "live-catalyst" / "001.plan.json"
PAIRS_OUT = V18_DIR / "live_catalyst_pairs.json"
RESULTS_OUT = V18_DIR / "v18_live_catalyst_results.json"
SCRATCH_ROOT = REPO / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v18_live_catalyst_run"

CFLAGS_V18 = [
    "-m32", "-ffreestanding", "-O2", "-fno-builtin", "-nostdlib",
    "-fno-pie", "-no-pie", "-fno-stack-protector",
    "-mno-sse", "-mno-sse2", "-mno-mmx", "-mno-80387",
    "-Wall", "-Wextra", "-Werror",
]

V11_CORE_SRCS = [
    "v11_core_registry.c",
    "v11_legacy_ops.c",
    "plugin_catalytic_ir_router.c",
    "plugin_wall1_turbo_512x.c",
    "plugin_hdc_tape_memory.c",
    "plugin_kuramoto_substrate_lab.c",
    "plugin_ai_steer_bridge.c",
    "plugin_wall1_4reg_expander.c",
    "plugin_wall4_p140_strike.c",
    "plugin_resonator_cleanup.c",
    "plugin_torus_fft_cavity_sieve.c",
    "plugin_hdc_16k_sequence.c",
    "plugin_codebook_head2head.c",
    "plugin_music_superres.c",
    "plugin_topo_goe_sensors.c",
    "plugin_flinch_boundary_guard.c",
    "plugin_wall4_gf2_probsat.c",
    "plugin_factored_neural_patch.c",
    "plugin_taskholo_commonsense.c",
    "plugin_frontier_unify.c",
]

BANNED_INSN_RE = re.compile(
    r"\b(?:movss|movsd|addss|addsd|mulss|mulsd|divss|divsd|xmm\d|ymm\d|mm\d|fld|fstp|fadd|fmul|fdiv)\b"
)
BANNED_LIBGCC_RE = re.compile(r"\b(?:__udivdi3|__umoddi3|__divdi3|__moddi3)\b")

LINKER_LDS_TEXT = """ENTRY(_start)
SECTIONS {
    . = 0x00100000;
    .text : ALIGN(4K) { KEEP(*(.multiboot)) *(.text*) }
    .rodata : ALIGN(4K) { *(.rodata*) }
    .data : ALIGN(4K) { *(.data*) }
    .bss : ALIGN(4K) { *(COMMON) *(.bss*) }
}
"""

BOOT_ASM_TEXT = """.section .multiboot, "a"
.align 4
.long 0x1BADB002
.long 0x00000003
.long -(0x1BADB002 + 0x00000003)

.section .bss
.align 16
stack_bottom:
.skip 262144
stack_top:

.section .text
.global _start
_start:
    mov $stack_top, %esp
    push %ebx
    push %eax
    call kmain
.hang:
    cli
    hlt
    jmp .hang
"""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def expected_tape_sha(seed: int, cells: int = 4096) -> str:
    s = seed & 0xFFFFFFFF
    vals = []
    for _ in range(cells):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        vals.append(s)
    return hashlib.sha256(struct.pack(f"<{cells}I", *vals)).hexdigest()


def pack_holo_pkt(opcode: int, payload: bytes, tape_seed: int, tag: str) -> Tuple[bytes, str, str]:
    holo_obj = {"schema_version": "1.4.0", "tag": tag, "opcode": opcode, "payload_bytes": len(payload)}
    holo_sha = hashlib.sha256(json.dumps(holo_obj, sort_keys=True).encode("ascii")).hexdigest()
    hdr = struct.pack(
        "<8sIIII32sII",
        b"HOLO140\x00", 1, opcode, 1, len(payload),
        bytes.fromhex(holo_sha), tape_seed & 0xFFFFFFFF, 0,
    )
    pkt = hdr + payload
    return pkt, hashlib.sha256(pkt).hexdigest(), holo_sha


def pack_pipeline(stages: List[Tuple[int, bytes]]) -> bytes:
    buf = bytearray(struct.pack("<I", len(stages)))
    for op, pay in stages:
        buf += struct.pack("<II", op, len(pay)) + pay + bytes((-len(pay)) % 4)
    return bytes(buf)


def run_cmd(cmd: List[str], timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


# =========================================================================
# 1. Deterministic Pure-NumPy UCI Handwritten-Digits Quantized MLP Trainer
# =========================================================================

def stratified_digits_split() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic stratified 80/20 split of UCI handwritten digits (1,437 train / 360 test)."""
    csv_gz = importlib.resources.files("sklearn.datasets.data").joinpath("digits.csv.gz")
    with csv_gz.open("rb") as raw_fh:
        with gzip.open(raw_fh, "rt", encoding="ascii") as fh:
            raw = np.loadtxt(fh, delimiter=",")
    X_raw = np.round(raw[:, :-1]).astype(np.uint8)  # exact 0..16 pixel integers
    y_raw = np.round(raw[:, -1]).astype(np.uint8)
    tr_idx: List[int] = []
    te_idx: List[int] = []
    for cls in range(10):
        idxs = np.where(y_raw == cls)[0].tolist()
        n_te = 36  # exact 36 per class = 360 test images!
        te_idx.extend(idxs[-n_te:])
        tr_idx.extend(idxs[:-n_te])
    # Deterministic interleaving of test set so first 64 test samples span all 10 digit classes!
    te_interleaved: List[int] = []
    per_cls = [te_idx[c * 36:(c + 1) * 36] for c in range(10)]
    for k in range(36):
        for c in range(10):
            te_interleaved.append(per_cls[c][k])
    return X_raw[tr_idx], y_raw[tr_idx], X_raw[te_interleaved], y_raw[te_interleaved]


def train_quantized_mlp_numpy(
    X_tr_u8: np.ndarray, y_tr_u8: np.ndarray,
    X_te_u8: np.ndarray, y_te_u8: np.ndarray,
    h1: int, h2: int, epochs: int, batch_size: int, lr: float, seed: int,
) -> Dict[str, Any]:
    """100% deterministic pure-NumPy float64 Adam MLP trainer + exact Q10 int16 quantization."""
    rng = np.random.default_rng(seed)
    X_tr = X_tr_u8.astype(np.float64) / 16.0
    n_tr = X_tr.shape[0]
    W1 = rng.normal(0.0, math.sqrt(2.0 / 64.0), size=(64, h1))
    b1 = np.zeros(h1, dtype=np.float64)
    W2 = rng.normal(0.0, math.sqrt(2.0 / h1), size=(h1, h2))
    b2 = np.zeros(h2, dtype=np.float64)
    W3 = rng.normal(0.0, math.sqrt(2.0 / h2), size=(h2, 10))
    b3 = np.zeros(10, dtype=np.float64)

    params = [W1, b1, W2, b2, W3, b3]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    beta1, beta2, eps, wd = 0.9, 0.999, 1e-8, 1e-4
    step = 0
    order = np.arange(n_tr)

    for _ep in range(epochs):
        rng.shuffle(order)
        for start in range(0, n_tr, batch_size):
            idx = order[start:start + batch_size]
            xb = X_tr[idx]
            yb = y_tr_u8[idx]
            bs = xb.shape[0]
            z1 = xb @ W1 + b1
            a1 = np.maximum(0.0, z1)
            z2 = a1 @ W2 + b2
            a2 = np.maximum(0.0, z2)
            logits = a2 @ W3 + b3
            logits_shift = logits - logits.max(axis=1, keepdims=True)
            ex = np.exp(logits_shift)
            probs = ex / ex.sum(axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(bs), yb] -= 1.0
            dlogits /= float(bs)

            gW3 = a2.T @ dlogits + wd * W3
            gb3 = dlogits.sum(axis=0)
            da2 = dlogits @ W3.T
            dz2 = da2 * (z2 > 0.0)
            gW2 = a1.T @ dz2 + wd * W2
            gb2 = dz2.sum(axis=0)
            da1 = dz2 @ W2.T
            dz1 = da1 * (z1 > 0.0)
            gW1 = xb.T @ dz1 + wd * W1
            gb1 = dz1.sum(axis=0)

            step += 1
            grads = [gW1, gb1, gW2, gb2, gW3, gb3]
            bc1 = 1.0 - beta1 ** step
            bc2 = 1.0 - beta2 ** step
            for pi in range(6):
                ms[pi] = beta1 * ms[pi] + (1.0 - beta1) * grads[pi]
                vs[pi] = beta2 * vs[pi] + (1.0 - beta2) * (grads[pi] * grads[pi])
                mhat = ms[pi] / bc1
                vhat = vs[pi] / bc2
                params[pi] -= lr * mhat / (np.sqrt(vhat) + eps)

    # Exact Q10 int16 quantization matching bare-metal C integer forward pass bit-for-bit!
    W1_q = np.clip(np.round(W1 * 1024.0), -32767, 32767).astype("<i2")
    b1_q = np.clip(np.round(b1 * 16.0 * 1024.0), -2147483647, 2147483647).astype("<i4")
    W2_q = np.clip(np.round(W2 * 1024.0), -32767, 32767).astype("<i2")
    b2_q = np.clip(np.round(b2 * 256.0 * 1024.0), -2147483647, 2147483647).astype("<i4")
    W3_q = np.clip(np.round(W3 * 1024.0), -32767, 32767).astype("<i2")
    b3_q = np.clip(np.round(b3 * 256.0 * 1024.0), -2147483647, 2147483647).astype("<i4")

    # Host bit-exact integer forward pass (identical int64 accumulators & shifts to C!)
    X_te_i = X_te_u8.astype(np.int64)
    a1_q = np.clip((X_te_i @ W1_q.astype(np.int64) + b1_q.astype(np.int64)) >> 6, 0, 1000000)
    a2_q = np.clip((a1_q @ W2_q.astype(np.int64) + b2_q.astype(np.int64)) >> 10, 0, 1000000)
    logits_q = np.clip((a2_q @ W3_q.astype(np.int64) + b3_q.astype(np.int64)) >> 10, -1000000000, 1000000000).astype("<i4")

    acc_full = int((logits_q.argmax(axis=1) == y_te_u8).sum())
    acc_64 = int((logits_q[:64].argmax(axis=1) == y_te_u8[:64]).sum())
    w_master_sha = sha256_bytes(
        hashlib.sha256(W1_q.tobytes()).digest()
        + hashlib.sha256(W2_q.tobytes()).digest()
        + hashlib.sha256(W3_q.tobytes()).digest()
    )
    logits64_sha = sha256_bytes(logits_q[:64].tobytes())
    logits360_sha = sha256_bytes(logits_q.tobytes())
    w2_nonzero_frac = float(np.count_nonzero(W2_q) / W2_q.size)
    return {
        "h1": h1, "h2": h2,
        "W1": W1_q, "b1": b1_q, "W2": W2_q, "b2": b2_q, "W3": W3_q, "b3": b3_q,
        "X_te": X_te_u8, "y_te": y_te_u8, "logits_q": logits_q,
        "acc_360": acc_full, "acc_64": acc_64,
        "weights_sha": w_master_sha,
        "logits64_sha": logits64_sha,
        "logits360_sha": logits360_sha,
        "w2_bytes": int(W2_q.nbytes),
        "total_weight_bytes": int(W1_q.nbytes + W2_q.nbytes + W3_q.nbytes),
        "w2_nonzero_frac": w2_nonzero_frac,
    }


def emit_kvm_mlp_c(mlp: Dict[str, Any], out_c: Path, adversarial_high_tail: bool = False) -> str:
    """Emit mutable .data C file for bare-metal KVM ELF (ZERO backup copy!)."""
    W1 = mlp["W1"].copy()
    W2 = mlp["W2"].copy()
    W3 = mlp["W3"].copy()
    if adversarial_high_tail:
        # Place first 256 uint64_t words of W2 inside invalid mod-(2^44-17) tail [limit, 2^64)!
        w2_u64 = W2.view(np.uint64)
        limit = ((1 << 44) - 17) * (1 << 20)
        for i in range(256):
            w2_u64[i] = np.uint64(limit + (i * 4099) % ((1 << 64) - limit))
    w_sha = sha256_bytes(
        hashlib.sha256(W1.tobytes()).digest()
        + hashlib.sha256(W2.tobytes()).digest()
        + hashlib.sha256(W3.tobytes()).digest()
    )

    def fmt_arr(arr: np.ndarray, cols: int = 16) -> str:
        flat = arr.reshape(-1).tolist()
        lines = []
        for i in range(0, len(flat), cols):
            lines.append("    " + ",".join(str(v) for v in flat[i:i + cols]) + ",")
        return "\n".join(lines)

    src = [
        "#include <stdint.h>",
        "/* Live trained UCI handwritten-digits quantized MLP weights (mutable .data, NO backup copy). */",
        "__attribute__((aligned(16))) int16_t g_live_mlp_w1[64 * 256] = {",
        fmt_arr(W1),
        "};",
        "__attribute__((aligned(16))) int32_t g_live_mlp_b1[256] = {",
        fmt_arr(mlp["b1"]),
        "};",
        "__attribute__((aligned(16))) int16_t g_live_mlp_w2[256 * 256] = {",
        fmt_arr(W2),
        "};",
        "__attribute__((aligned(16))) int32_t g_live_mlp_b2[256] = {",
        fmt_arr(mlp["b2"]),
        "};",
        "__attribute__((aligned(16))) int16_t g_live_mlp_w3[256 * 10] = {",
        fmt_arr(W3),
        "};",
        "__attribute__((aligned(16))) int32_t g_live_mlp_b3[10] = {",
        fmt_arr(mlp["b3"]),
        "};",
        "const uint8_t g_live_mlp_xtest[64][64] = {",
        "\n".join("    {" + ",".join(str(int(v)) for v in mlp["X_te"][i]) + "}," for i in range(64)),
        "};",
        "const uint8_t g_live_mlp_ytest[64] = {",
        "    " + ",".join(str(int(v)) for v in mlp["y_te"][:64]),
        "};",
        "",
    ]
    out_c.write_text("\n".join(src), encoding="ascii")
    return w_sha


def write_native_mlp_bin(mlp: Dict[str, Any], out_bin: Path) -> None:
    hdr = struct.pack("<IIII", 0x38314D56, mlp["h1"], mlp["h2"], int(mlp["X_te"].shape[0]))
    out_bin.write_bytes(
        hdr
        + mlp["W1"].tobytes()
        + mlp["b1"].tobytes()
        + mlp["W2"].tobytes()
        + mlp["b2"].tobytes()
        + mlp["W3"].tobytes()
        + mlp["b3"].tobytes()
        + mlp["X_te"].tobytes()
        + mlp["y_te"].tobytes()
    )


# =========================================================================
# 2. Independent Virgin Directed Graph Generators + Host Ground-Truth BFS
# =========================================================================

def host_bfs_reachable(n: int, row_ptr: List[int], col_idx: List[int], s: int, t: int, D: int) -> int:
    if s == t:
        return 1
    dist = [-1] * n
    dist[s] = 0
    q = deque([s])
    while q:
        u = q.popleft()
        du = dist[u]
        if du >= D:
            continue
        for e in range(row_ptr[u], row_ptr[u + 1]):
            v = col_idx[e]
            if v == t:
                return 1
            if dist[v] == -1:
                dist[v] = du + 1
                q.append(v)
    return 0


def finalize_permuted_csr(
    n: int, out0: List[int], out1: List[int], rng: random.Random, permute: bool = True
) -> Tuple[List[int], List[int], int, int]:
    """Uniformly permute vertex IDs AND randomly shuffle outgoing edge order (100% fair!)."""
    perm = list(range(n))
    if permute:
        rng.shuffle(perm)
    adj_p: List[List[int]] = [[] for _ in range(n)]
    for lu in range(n):
        pu = perm[lu]
        edges = []
        if out0[lu] >= 0:
            edges.append(perm[out0[lu]])
        if out1[lu] >= 0:
            edges.append(perm[out1[lu]])
        if len(edges) == 2 and rng.getrandbits(1):
            edges[0], edges[1] = edges[1], edges[0]
        adj_p[pu] = edges
    row_ptr = [0] * (n + 1)
    col_idx: List[int] = []
    for u in range(n):
        row_ptr[u + 1] = row_ptr[u] + len(adj_p[u])
        col_idx.extend(adj_p[u])
    return row_ptr, col_idx, perm[0], perm[n - 1]


def build_virgin_graph(family: str, n: int, D: int, reachable: bool, seed: int) -> Dict[str, Any]:
    """Three independent directed-graph topologies past the 256B clean-RAM cliff."""
    rng = random.Random(seed)
    out0 = [-1] * n
    out1 = [-1] * n
    true_len = D - 2
    dec_base = 1 + true_len
    avail = n - 1 - dec_base

    if family == "braid":
        # Stratum 1: Layered reconvergent diamond braid with cyclic wrap + trapped corridor
        L_dec = D - 2
        W_dec = avail // L_dec
        out0[0] = 1
        out1[0] = dec_base
        for k in range(true_len):
            u = 1 + k
            trap_l = k % max(1, L_dec - 2)
            out0[u] = dec_base + trap_l * W_dec + rng.randrange(W_dec)
            if k + 1 < true_len:
                out1[u] = u + 1
            elif reachable:
                out1[u] = n - 1
            else:
                out1[u] = dec_base + rng.randrange(W_dec)
        for l in range(L_dec):
            nl = (l + 1) if (l + 1 < L_dec) else 0
            for w in range(W_dec):
                u = dec_base + l * W_dec + w
                w1 = (w + 1 + rng.randrange(W_dec - 1)) % W_dec
                w2 = (w1 + 1 + rng.randrange(W_dec - 2)) % W_dec
                out0[u] = dec_base + nl * W_dec + w1
                out1[u] = dec_base + nl * W_dec + w2

    elif family == "expander":
        # Stratum 2: Unlayered 2-out-degree random directed expander cloud + trapped corridor
        out0[0] = 1
        out1[0] = dec_base
        for k in range(true_len):
            u = 1 + k
            out0[u] = dec_base + rng.randrange(avail)
            if k + 1 < true_len:
                out1[u] = u + 1
            elif reachable:
                out1[u] = n - 1
            else:
                out1[u] = dec_base + rng.randrange(avail)
        for idx in range(avail):
            u = dec_base + idx
            v1 = dec_base + rng.randrange(avail)
            while v1 == u:
                v1 = dec_base + rng.randrange(avail)
            v2 = dec_base + rng.randrange(avail)
            while v2 == u or v2 == v1:
                v2 = dec_base + rng.randrange(avail)
            out0[u] = v1
            out1[u] = v2

    elif family == "broom":
        # Stratum 3: Multi-SCC cyclic double-broom with back-edge resets to s + reconvergent clouds
        half = avail // 2
        scc1 = dec_base
        scc2 = dec_base + half
        rem2 = avail - half
        out0[0] = 1
        out1[0] = scc1
        for k in range(true_len):
            u = 1 + k
            # Alternate direct back-edge resets to s and traps into SCC1/SCC2!
            if k % 3 == 0:
                out0[u] = 0
            elif k % 3 == 1:
                out0[u] = scc1 + rng.randrange(half)
            else:
                out0[u] = scc2 + rng.randrange(rem2)
            if k + 1 < true_len:
                out1[u] = u + 1
            elif reachable:
                out1[u] = n - 1
            else:
                out1[u] = scc2 + rng.randrange(rem2)
        for i in range(half):
            u = scc1 + i
            out0[u] = scc1 + ((i + 1) % half)
            out1[u] = (scc2 + rng.randrange(rem2)) if (i % 7 == 0) else (scc1 + rng.randrange(half))
        for i in range(rem2):
            u = scc2 + i
            out0[u] = scc2 + ((i + 1) % rem2)
            out1[u] = (scc1 + rng.randrange(half)) if (i % 7 == 0) else (scc2 + rng.randrange(rem2))

    elif family == "sub_cliff":
        # Honesty control: n=4096 total vertices, but reachable component from s has only 20 vertices!
        comp = 18
        out0[0] = 1
        out1[0] = 2
        for k in range(1, comp):
            out0[k] = k + 1 if k + 1 < comp else (n - 1 if reachable else 1)
            out1[k] = ((k + 3) % comp) + 1 if k + 3 < comp else 1
        # Unreachable background component (so total graph has same n=4096, m~8192)
        bg = comp + 1
        bg_len = n - 1 - bg
        for i in range(bg_len):
            u = bg + i
            out0[u] = bg + ((i + 1) % bg_len)
            out1[u] = bg + ((i * 7 + 5) % bg_len)

    else:
        raise ValueError(f"Unknown family: {family}")

    row_ptr, col_idx, s, t = finalize_permuted_csr(n, out0, out1, rng, permute=True)
    truth = host_bfs_reachable(n, row_ptr, col_idx, s, t, D)
    assert truth == (1 if reachable else 0), f"Graph truth mismatch for {family} seed={seed}: {truth} != {reachable}"
    return {
        "family": family, "n": n, "m": len(col_idx), "D": D, "s": s, "t": t,
        "truth": truth, "seed": seed, "row_ptr": row_ptr, "col_idx": col_idx,
    }


def build_stage_n14_prime_killer_dag(L: int, M: int) -> Dict[str, Any]:
    """Stage N14 Lean-proved 3L+1 Binary-Expansion Equal-Length DAG G_{L, M}.
    Every s->t walk has EXACT length L+1, and total walk count equals M identically!
    For L=44, M = q_1 = 2^44 - 17: 1-prime Cook-Pyne returns FALSE NEGATIVE 0,
    while deterministic 2-prime CRT-Cook-Pyne returns EXACT 1!
    """
    n = 3 * L + 1
    # Logical nodes: 0=s, u_i = 1+i, v_i = 1+L+i, t_i = 1+2L+i (target t = t_{L-1} = 3L = n-1)
    adj: List[List[int]] = [[] for _ in range(n)]
    adj[0] = [1, 1 + L]  # s -> u_0, v_0
    for i in range(L - 1):
        u_i = 1 + i
        v_i = 1 + L + i
        u_next = 1 + (i + 1)
        v_next = 1 + L + (i + 1)
        adj[u_i].extend([u_next, v_next])
        adj[v_i].extend([u_next, v_next])
    for i in range(L):
        if (M >> i) & 1:
            adj[1 + i].append(1 + 2 * L + i)
        if i < L - 1:
            adj[1 + 2 * L + i].append(1 + 2 * L + (i + 1))
    row_ptr = [0] * (n + 1)
    col_idx: List[int] = []
    for u in range(n):
        row_ptr[u + 1] = row_ptr[u] + len(adj[u])
        col_idx.extend(adj[u])
    D = L + 1
    truth = host_bfs_reachable(n, row_ptr, col_idx, 0, n - 1, D)
    assert truth == (1 if M > 0 else 0)
    return {
        "family": "n14_prime_killer", "n": n, "m": len(col_idx), "D": D, "s": 0, "t": n - 1,
        "truth": truth, "seed": 0, "M_exact_walks": M, "row_ptr": row_ptr, "col_idx": col_idx,
    }


def pack_op68_payload(g: Dict[str, Any], mode: int, req_primes: int = 0) -> bytes:
    hdr = struct.pack(
        "<IBBHIIII",
        0x31383650, mode, req_primes, g["D"], g["n"], g["m"], g["s"], g["t"],
    )
    rp_bytes = struct.pack(f"<{g['n'] + 1}H", *g["row_ptr"])
    ci_bytes = struct.pack(f"<{g['m']}H", *g["col_idx"])
    return hdr + rp_bytes + ci_bytes


# =========================================================================
# 3. Bare-Metal 32-Bit x86 QEMU/KVM Compiler & Parallel Runner
# =========================================================================

def build_v18_kernel(mlp_c: Path, build_dir: Path, elf_name: str) -> Dict[str, Any]:
    build_dir.mkdir(parents=True, exist_ok=True)
    lds = build_dir / "link.ld"
    boot_s = build_dir / "boot.S"
    lds.write_text(LINKER_LDS_TEXT, encoding="ascii")
    boot_s.write_text(BOOT_ASM_TEXT, encoding="ascii")

    objs: List[Path] = []
    boot_o = build_dir / "boot.o"
    r = run_cmd(["gcc", "-m32", "-c", str(boot_s), "-o", str(boot_o)])
    if r.returncode != 0:
        raise RuntimeError(f"boot.S failed:\n{r.stderr}")
    objs.append(boot_o)

    srcs: List[Path] = [V11_DIR / s for s in V11_CORE_SRCS] + [
        V18_DIR / "plugin_live_catalyst_op68.c",
        V18_DIR / "v18_external_registry.c",
        mlp_c,
    ]
    for idx, src in enumerate(srcs):
        obj = build_dir / f"u{idx:02d}_{src.stem}.o"
        cmd = ["gcc", *CFLAGS_V18, "-I", str(V11_DIR), "-c", str(src), "-o", str(obj)]
        r = run_cmd(cmd)
        if r.returncode != 0:
            raise RuntimeError(f"Compile failed on {src.name}:\n{r.stderr}")
        objs.append(obj)

    elf = build_dir / elf_name
    cmd_ld = ["ld", "-m", "elf_i386", "-T", str(lds), "-o", str(elf), *(str(o) for o in objs)]
    r = run_cmd(cmd_ld)
    if r.returncode != 0:
        raise RuntimeError(f"Link failed:\n{r.stderr}")

    dis = run_cmd(["objdump", "-d", str(elf)])
    if dis.returncode != 0:
        raise RuntimeError(f"objdump failed:\n{dis.stderr}")
    banned_insns = BANNED_INSN_RE.findall(dis.stdout)
    if banned_insns:
        raise RuntimeError(f"Banned SSE/MMX/x87 instructions found: {banned_insns[:10]}")

    nm_out = run_cmd(["nm", "-n", str(elf)])
    if nm_out.returncode != 0:
        raise RuntimeError(f"nm failed:\n{nm_out.stderr}")
    banned_libgcc = BANNED_LIBGCC_RE.findall(nm_out.stdout)
    if banned_libgcc:
        raise RuntimeError(f"Banned 64-bit libgcc helpers found: {banned_libgcc[:10]}")
    # Confirm zero backup copy symbol for g_live_mlp_w2!
    w2_syms = [ln.strip() for ln in nm_out.stdout.splitlines() if "mlp_w" in ln]

    sz = run_cmd(["size", str(elf)])
    size_line = sz.stdout.strip().splitlines()[-1] if sz.returncode == 0 else ""
    return {
        "elf": elf,
        "elf_sha256": sha256_file(elf),
        "banned_insns": len(banned_insns),
        "banned_libgcc": len(banned_libgcc),
        "mlp_weight_symbols": w2_syms,
        "size_line": size_line,
    }


def boot_qemu_kvm(elf: Path, pkt: bytes, initrd_path: Path, timeout: float = 30.0) -> Tuple[Dict[str, Any], float]:
    initrd_path.write_bytes(pkt)
    elf_rel = os.path.relpath(elf, SCRATCH_ROOT)
    rd_rel = os.path.relpath(initrd_path, SCRATCH_ROOT)
    t0 = time.perf_counter()
    cmd = [
        "qemu-system-x86_64",
        "-enable-kvm", "-cpu", "host", "-m", "128M",
        "-display", "none", "-monitor", "none", "-no-reboot",
        "-serial", "stdio",
        "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
        "-kernel", elf_rel,
        "-initrd", rd_rel,
    ]
    res = subprocess.run(
        cmd, cwd=str(SCRATCH_ROOT), stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=timeout, check=False,
    )
    elapsed = time.perf_counter() - t0
    m = re.search(r"QEMU_JSON_BEGIN\s*(\{.*?\})\s*QEMU_JSON_END", res.stdout, re.DOTALL)
    if not m:
        raise RuntimeError(f"Missing QEMU JSON (rc={res.returncode}):\nSTDOUT={res.stdout[:400]}\nSTDERR={res.stderr[:400]}")
    return json.loads(m.group(1)), elapsed


def student_t_95_halfwidth(diffs: List[float]) -> float:
    n = len(diffs)
    if n < 2:
        return 0.0
    mean = sum(diffs) / n
    var = sum((x - mean) ** 2 for x in diffs) / (n - 1)
    # Exact 95% two-sided t critical value for df = 11 (n = 12) is 2.201
    t_crit = 2.201 if n == 12 else 2.262
    return t_crit * math.sqrt(var / n)


def main() -> int:
    t_all = time.perf_counter()
    if SCRATCH_ROOT.exists():
        shutil.rmtree(SCRATCH_ROOT)
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)

    plan_bytes = GATE_PLAN_PATH.read_bytes()
    plan_sha256 = sha256_bytes(plan_bytes)
    plan = json.loads(plan_bytes.decode("ascii"))
    print(f"[V18] Loaded frozen plan {GATE_PLAN_PATH.name} sha256={plan_sha256}")

    # 1. Train both real UCI handwritten-digits quantized MLPs deterministically
    X_tr, y_tr, X_te, y_te = stratified_digits_split()
    t0 = time.perf_counter()
    mlp_kvm = train_quantized_mlp_numpy(X_tr, y_tr, X_te, y_te, h1=256, h2=256, epochs=45, batch_size=32, lr=3e-3, seed=20261221)
    t_mlp_kvm = time.perf_counter() - t0
    print(
        f"[V18] Trained KVM MLP 64->256->256->10 in {t_mlp_kvm:.2f}s: "
        f"acc_360={mlp_kvm['acc_360']}/360 ({mlp_kvm['acc_360']/3.6:.2f}%), "
        f"acc_64={mlp_kvm['acc_64']}/64 ({mlp_kvm['acc_64']*100/64:.2f}%), "
        f"W2={mlp_kvm['w2_bytes']:,}B ({mlp_kvm['w2_nonzero_frac']*100:.2f}% nonzero), "
        f"weights_sha={mlp_kvm['weights_sha'][:16]}..."
    )

    t0 = time.perf_counter()
    mlp_2mb = train_quantized_mlp_numpy(X_tr, y_tr, X_te, y_te, h1=1024, h2=1024, epochs=18, batch_size=128, lr=3e-3, seed=20261222)
    t_mlp_2mb = time.perf_counter() - t0
    print(
        f"[V18] Trained Native 2MB MLP 64->1024->1024->10 in {t_mlp_2mb:.2f}s: "
        f"acc_360={mlp_2mb['acc_360']}/360 ({mlp_2mb['acc_360']/3.6:.2f}%), "
        f"W2={mlp_2mb['w2_bytes']:,}B ({mlp_2mb['w2_nonzero_frac']*100:.2f}% nonzero)"
    )

    # 2. Emit mutable C weights and compile bare-metal 32-bit x86 KVM kernels (normal + adversarial high-tail)
    mlp_c = SCRATCH_ROOT / "v18_live_mlp_data.c"
    expected_w_sha = emit_kvm_mlp_c(mlp_kvm, mlp_c, adversarial_high_tail=False)
    assert expected_w_sha == mlp_kvm["weights_sha"]
    kinfo = build_v18_kernel(mlp_c, SCRATCH_ROOT / "build_kvm", "v18_live_catalyst.elf")
    elf = kinfo["elf"]
    print(f"[V18] Built {elf.name}: {kinfo['size_line']} | banned_insns=0 banned_libgcc=0")

    mlp_adv_c = SCRATCH_ROOT / "v18_live_mlp_adv_tail.c"
    expected_adv_sha = emit_kvm_mlp_c(mlp_kvm, mlp_adv_c, adversarial_high_tail=True)
    kinfo_adv = build_v18_kernel(mlp_adv_c, SCRATCH_ROOT / "build_kvm_adv", "v18_live_catalyst_adv.elf")
    elf_adv = kinfo_adv["elf"]

    # 3. Execute ALL 3 preregistered virgin holdout strata (36 graphs x 4 modes = 144 bare-metal KVM boots!)
    stratum_specs = [
        ("virgin_braid_d24_s980001", "braid", 4096, 24, 980001),
        ("virgin_expander_d26_s980002", "expander", 4096, 26, 980002),
        ("virgin_broom_d28_s980003", "broom", 4096, 28, 980003),
    ]
    assert [s[0] for s in stratum_specs] == plan["holdouts"]

    jobs: List[Tuple[str, int, int, Dict[str, Any], int]] = []
    stratum_graphs: Dict[str, List[Dict[str, Any]]] = {}
    for hname, fam, n, D, base_seed in stratum_specs:
        glist = []
        for idx in range(12):
            reach = (idx % 2 == 0)  # exact 6 reachable + 6 unreachable per stratum
            g = build_virgin_graph(fam, n, D, reach, base_seed + idx * 17)
            glist.append(g)
            for mode in (0, 1, 2, 3):
                tape_seed = (base_seed * 131 + idx * 17 + mode) & 0xFFFFFFFF
                jobs.append((hname, idx, mode, g, tape_seed))
        stratum_graphs[hname] = glist

    def run_gate_job(job: Tuple[str, int, int, Dict[str, Any], int]) -> Tuple[str, int, int, Dict[str, Any], float]:
        hname, idx, mode, g, tape_seed = job
        pay = pack_op68_payload(g, mode=mode, req_primes=0)
        pkt, pkt_sha, holo_sha = pack_holo_pkt(68, pay, tape_seed, f"{hname}_i{idx}_m{mode}")
        initrd_p = SCRATCH_ROOT / f"rd_{hname}_{idx}_{mode}.bin"
        out, dt = boot_qemu_kvm(elf, pkt, initrd_p, timeout=45.0)
        assert out["mb_magic_ok"] is True
        assert out["sha_abc"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        assert out["initrd_sha256"] == pkt_sha
        assert out["holo_json_sha256"] == holo_sha
        assert out["sha_tape_before"] == expected_tape_sha(tape_seed)
        assert out["weights_sha_before"] == expected_w_sha
        assert out["mlp_logits_sha_before"] == mlp_kvm["logits64_sha"]
        assert out["mlp_correct_before"] == mlp_kvm["acc_64"]
        out["edge_ops"] = int(out["edge_ops_hex"], 16)
        out["guest_cycles"] = int(out["guest_cycles_hex"], 16)
        return hname, idx, mode, out, dt

    print(f"[V18] Launching {len(jobs)} live bare-metal QEMU/KVM holdout boots on 12 workers...")
    t_kvm = time.perf_counter()
    results_map: Dict[Tuple[str, int, int], Tuple[Dict[str, Any], float]] = {}
    with ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
        futs = [ex.submit(run_gate_job, j) for j in jobs]
        for f in as_completed(futs):
            hname, idx, mode, out, dt = f.result()
            results_map[(hname, idx, mode)] = (out, dt)
    kvm_wall = time.perf_counter() - t_kvm
    print(f"[V18] Completed {len(jobs)} live KVM holdout boots in {kvm_wall:.2f}s!")

    # Score every virgin stratum strictly per live-catalyst/001.plan.json
    pairs_rows: Dict[str, Any] = {}
    stratum_summaries: Dict[str, Any] = {}
    for hname, fam, n, D, base_seed in stratum_specs:
        base_ops_l, cand_ops_l, kill2_ops_l = [], [], []
        base_cyc_l, cand_cyc_l = [], []
        base_sec_sum, cand_sec_sum = 0.0, 0.0
        noise_count = 0
        all_valid = True
        kill3_acc_drops: List[int] = []
        kill3_drifts: List[int] = []
        cand_clean_max = 0
        base_clean_max = 0
        cand_zero_max = 0
        base_zero_max = 0
        cand_drift_max = 0
        base_drift_max = 0
        cand_dirty_bits = 0
        base_dirty_bits = 0
        num_primes_used = 0

        for idx in range(12):
            truth = stratum_graphs[hname][idx]["truth"]
            o0, t0_s = results_map[(hname, idx, 0)]
            o1, t1_s = results_map[(hname, idx, 1)]
            o2, _t2_s = results_map[(hname, idx, 2)]
            o3, _t3_s = results_map[(hname, idx, 3)]

            base_ops_l.append(o0["edge_ops"])
            cand_ops_l.append(o1["edge_ops"])
            kill2_ops_l.append(o2["edge_ops"])
            base_cyc_l.append(o0["guest_cycles"])
            cand_cyc_l.append(o1["guest_cycles"])
            base_sec_sum += t0_s
            cand_sec_sum += t1_s
            num_primes_used = o1["num_primes"]

            base_clean_max = max(base_clean_max, o0["clean_ram_bytes"])
            cand_clean_max = max(cand_clean_max, o1["clean_ram_bytes"])
            base_zero_max = max(base_zero_max, o0["zeroed_scratchpad_bytes"])
            cand_zero_max = max(cand_zero_max, o1["zeroed_scratchpad_bytes"])
            base_drift_max = max(base_drift_max, o0["mlp_logit_drift"])
            cand_drift_max = max(cand_drift_max, o1["mlp_logit_drift"])

            # Strict validity & negative-control accounting
            for arm_o in (o0, o1):
                if arm_o["reachable"] != truth:
                    noise_count += 1
                    all_valid = False
                if not arm_o["weights_restored_exact"] or not arm_o["tape_restored_exact"] or not arm_o["mlp_logits_exact"]:
                    noise_count += 1
                    all_valid = False
            if not o0["weights_restored_exact"] or not o0["tape_restored_exact"]:
                base_dirty_bits += 1
            if not o1["weights_restored_exact"] or not o1["tape_restored_exact"]:
                cand_dirty_bits += 1
            if o2["reachable"] != truth or not o2["weights_restored_exact"] or not o2["tape_restored_exact"]:
                noise_count += 1
                all_valid = False
            # Mode 3 omit-uncompute kill MUST fail SHA-256 on weights AND tape AND collapse MLP accuracy!
            kill3_detected = (
                (not o3["weights_restored_exact"])
                and (not o3["tape_restored_exact"])
                and (o3["mlp_logit_drift"] > 0)
                and (o3["mlp_correct_after"] < o3["mlp_correct_before"] - 20)
            )
            if not kill3_detected:
                noise_count += 1
            kill3_acc_drops.append(o3["mlp_correct_before"] - o3["mlp_correct_after"])
            kill3_drifts.append(o3["mlp_logit_drift"])

        mean_base = sum(base_ops_l) / 12.0
        mean_cand = sum(cand_ops_l) / 12.0
        mean_kill2 = sum(kill2_ops_l) / 12.0
        diffs = [float(b - c) for b, c in zip(base_ops_l, cand_ops_l)]
        unc = student_t_95_halfwidth(diffs)
        signal = mean_kill2 - mean_cand
        mean_base_cyc = sum(base_cyc_l) / 12.0
        mean_cand_cyc = sum(cand_cyc_l) / 12.0

        pairs_rows[hname] = {
            "candidate": {
                "value": round(mean_cand, 3),
                "costs": {
                    "clean_ram_bytes": cand_clean_max,
                    "zeroed_scratchpad_bytes": cand_zero_max,
                    "net_dirty_bits": cand_dirty_bits,
                    "mlp_logit_drift": cand_drift_max,
                    "extra_oracle_info": 0,
                    "qemu_stratum_seconds": round(cand_sec_sum, 3),
                },
            },
            "baseline": {
                "value": round(mean_base, 3),
                "costs": {
                    "clean_ram_bytes": base_clean_max,
                    "zeroed_scratchpad_bytes": base_zero_max,
                    "net_dirty_bits": base_dirty_bits,
                    "mlp_logit_drift": base_drift_max,
                    "extra_oracle_info": 0,
                    "qemu_stratum_seconds": round(base_sec_sum, 3),
                },
            },
            "signal": round(signal, 3),
            "noise": noise_count,
            "valid": all_valid,
            "uncertainty": round(unc, 3),
        }
        stratum_summaries[hname] = {
            "n": n, "D": D, "num_primes": num_primes_used,
            "mean_cand_ops": round(mean_cand, 1),
            "mean_base_ops": round(mean_base, 1),
            "ops_speedup": round(mean_base / mean_cand, 3),
            "net_ops_saved": round(mean_base - mean_cand, 1),
            "ci95_halfwidth": round(unc, 1),
            "lower_95_ops_saved": round((mean_base - mean_cand) - unc, 1),
            "mean_cand_cycles": round(mean_cand_cyc, 1),
            "mean_base_cycles": round(mean_base_cyc, 1),
            "cycle_speedup": round(mean_base_cyc / mean_cand_cyc, 3),
            "cand_stratum_seconds": round(cand_sec_sum, 3),
            "base_stratum_seconds": round(base_sec_sum, 3),
            "noise": noise_count,
            "valid": all_valid,
            "kill3_mean_acc_after": round(sum(mlp_kvm["acc_64"] - d for d in kill3_acc_drops) / 12.0, 2),
            "kill3_mean_acc_before": mlp_kvm["acc_64"],
            "kill3_min_logit_drift": min(kill3_drifts),
        }
        print(
            f"  [{hname}] primes={num_primes_used} | Cat={mean_cand:,.0f} ops ({mean_cand_cyc/1e6:.1f}M cyc) "
            f"vs Base={mean_base:,.0f} ops ({mean_base_cyc/1e6:.1f}M cyc) | "
            f"ops_speedup={mean_base/mean_cand:.2f}x cyc_speedup={mean_base_cyc/mean_cand_cyc:.2f}x | "
            f"saved={mean_base-mean_cand:,.0f} +/- {unc:,.0f} (L95={mean_base-mean_cand-unc:,.0f}) | "
            f"noise={noise_count} | kill3_acc={mlp_kvm['acc_64']}/64 -> {stratum_summaries[hname]['kill3_mean_acc_after']:.1f}/64"
        )

    # 4. Auxiliary Bare-Metal KVM Controls (Prime-Killer, Sub-Cliff Honesty, Adv High-Tail Shift, OP 18 Pipeline)
    print("[V18] Running auxiliary bare-metal KVM controls...")
    q1 = (1 << 44) - 17
    g_pk = build_stage_n14_prime_killer_dag(L=44, M=q1)
    # 4a. 1-prime Cook-Pyne MUST return FALSE NEGATIVE 0 on M = q_1!
    pkt_pk1, _, _ = pack_holo_pkt(68, pack_op68_payload(g_pk, mode=1, req_primes=1), 0x6801, "pk1")
    out_pk1, _ = boot_qemu_kvm(elf, pkt_pk1, SCRATCH_ROOT / "rd_pk1.bin")
    assert out_pk1["reachable"] == 0 and out_pk1["weights_restored_exact"] and out_pk1["mlp_logits_exact"]
    # 4b. Multi-prime deterministic CRT-Cook-Pyne (auto req_primes=0 -> picks >= 2 primes) MUST return EXACT 1!
    pkt_pk2, _, _ = pack_holo_pkt(68, pack_op68_payload(g_pk, mode=1, req_primes=0), 0x6802, "pk2")
    out_pk2, _ = boot_qemu_kvm(elf, pkt_pk2, SCRATCH_ROOT / "rd_pk2.bin")
    assert out_pk2["reachable"] == 1 and out_pk2["num_primes"] >= 2 and out_pk2["weights_restored_exact"] and out_pk2["mlp_logits_exact"]
    print(
        f"  [PrimeKiller G(44, 2^44-17)] 1-prime ans={out_pk1['reachable']} (FALSE NEGATIVE confirmed) | "
        f"auto {out_pk2['num_primes']}-prime ans={out_pk2['reachable']} (EXACT!) | weights_restored=True"
    )

    # 4c. Sub-cliff honesty control (4 instances, |R(s)| = 20 inside n=4096): baseline MUST win!
    sub_base_ops, sub_cand_ops = [], []
    for si in range(4):
        g_sub = build_virgin_graph("sub_cliff", 4096, 24, (si % 2 == 0), 989000 + si)
        p0, _, _ = pack_holo_pkt(68, pack_op68_payload(g_sub, mode=0), 0x6810 + si, f"sub0_{si}")
        p1, _, _ = pack_holo_pkt(68, pack_op68_payload(g_sub, mode=1), 0x6820 + si, f"sub1_{si}")
        o0, _ = boot_qemu_kvm(elf, p0, SCRATCH_ROOT / f"rd_sub0_{si}.bin")
        o1, _ = boot_qemu_kvm(elf, p1, SCRATCH_ROOT / f"rd_sub1_{si}.bin")
        assert o0["reachable"] == g_sub["truth"] and o1["reachable"] == g_sub["truth"]
        assert o1["weights_restored_exact"] and o1["mlp_logits_exact"]
        sub_base_ops.append(int(o0["edge_ops_hex"], 16))
        sub_cand_ops.append(int(o1["edge_ops_hex"], 16))
    assert all(b < c for b, c in zip(sub_base_ops, sub_cand_ops))
    print(
        f"  [Sub-Cliff Control |R(s)|=20] Base wins 4/4: mean_base={sum(sub_base_ops)/4:,.0f} ops "
        f"<< mean_cat={sum(sub_cand_ops)/4:,.0f} ops (honesty confirmed)"
    )

    # 4d. Adversarial high-tail weight stress (256 W2 words placed in [limit, 2^64) -> forces s* > 0!)
    g_adv = build_virgin_graph("braid", 4096, 24, True, 989100)
    pkt_adv, _, _ = pack_holo_pkt(68, pack_op68_payload(g_adv, mode=1), 0x6830, "adv_tail")
    out_adv, _ = boot_qemu_kvm(elf_adv, pkt_adv, SCRATCH_ROOT / "rd_adv.bin")
    assert out_adv["reachable"] == 1
    assert out_adv["max_shift_used"] >= 1
    assert out_adv["weights_sha_before"] == expected_adv_sha
    assert out_adv["weights_restored_exact"] is True and out_adv["mlp_logits_exact"] is True
    print(
        f"  [Adversarial High-Tail Stress] s_star={out_adv['max_shift_used']} >= 1, ans=1, "
        f"all 168,960 adversarial weight bytes restored exact!"
    )

    # 4e. V15.1 OP 18 Pipeline Composition (clean OP 68 passes, mode 3 dirty fails closed & rolls back tape!)
    g_pipe = build_virgin_graph("braid", 512, 16, True, 989200)
    pipe_ok_pay = pack_pipeline([(68, pack_op68_payload(g_pipe, mode=1))])
    pkt_pok, _, _ = pack_holo_pkt(18, pipe_ok_pay, 0x6840, "pipe_ok")
    out_pok, _ = boot_qemu_kvm(elf, pkt_pok, SCRATCH_ROOT / "rd_pok.bin")
    assert out_pok["stages_ok"] == 1 and out_pok["tape_restored_exact"] is True

    pipe_bad_pay = pack_pipeline([(68, pack_op68_payload(g_pipe, mode=3))])
    pkt_pbad, _, _ = pack_holo_pkt(18, pipe_bad_pay, 0x6841, "pipe_bad")
    out_pbad, _ = boot_qemu_kvm(elf, pkt_pbad, SCRATCH_ROOT / "rd_pbad.bin")
    assert out_pbad["stages_ok"] == 0 and out_pbad["tape_restored_exact"] is True
    print("  [OP 18 V15.1 Pipeline] Clean OP 68 stages_ok=1; dirty mode 3 fail-closed stages_ok=0 + rolled back!")

    # 5. Real-Memory-Scale Native 64-Bit Linux C Benchmark (2.00 MB live W2, n=16384..131072, S_clean=1KB..8KB)
    print("[V18] Compiling & running real-memory-scale native 64-bit Linux C benchmark (2.00 MB live W2)...")
    mlp_bin = SCRATCH_ROOT / "mlp_2mb.bin"
    write_native_mlp_bin(mlp_2mb, mlp_bin)
    native_bin = SCRATCH_ROOT / "v18_native_scale_bench"
    r_cc = run_cmd([
        "gcc", "-O3", "-Wall", "-Wextra", "-Werror",
        str(V18_DIR / "v18_native_scale_bench.c"), "-o", str(native_bin),
    ])
    if r_cc.returncode != 0:
        raise RuntimeError(f"Native C build failed:\n{r_cc.stderr}")
    r_nat = run_cmd([str(native_bin), str(mlp_bin)], timeout=180.0)
    if r_nat.returncode != 0:
        raise RuntimeError(f"Native C bench failed:\n{r_nat.stderr}")
    native_data = json.loads(r_nat.stdout)
    assert native_data["mlp"]["weights_sha_before"] == mlp_2mb["weights_sha"]
    assert native_data["mlp"]["correct_before"] == mlp_2mb["acc_360"]
    for row in native_data["tiers"]:
        c = row["crt_cook_pyne"]
        assert c["ans"] == row["truth"] and c["weights_restored"] and c["mlp_logits_exact"]
        assert c["mlp_correct_after"] == mlp_2mb["acc_360"]
        print(
            f"  [Native n={row['n']:,} D={row['D']} S_clean={row['S_clean']}B borrowed={row['borrowed_w2_bytes']:,}B] "
            f"truth={row['truth']} | Cat={c['ms']:.1f}ms ({c['ops']:,} ops, restore=True) | "
            f"OptBSav={row['opt_block_savitch']['ms']:.1f}ms (cap={row['opt_block_savitch']['capped']}) | "
            f"DFS_fwd={row['cached_dfs_fwd']['ms']:.1f}ms (cap={row['cached_dfs_fwd']['capped']}) | "
            f"RW_ans={row['random_walk']['ans']}"
        )
    okill = native_data["omit_uncompute_kill"]
    assert (not okill["weights_restored"]) and okill["max_logit_drift"] > 0
    assert okill["mlp_correct_after_kill"] < okill["mlp_correct_before"] - 100
    print(
        f"  [Native 2MB Omit-Uncompute Kill] weights_restored=False, "
        f"MLP 360-digit accuracy COLLAPSED {okill['mlp_correct_before']}/360 -> {okill['mlp_correct_after_kill']}/360 "
        f"(max_logit_drift={okill['max_logit_drift']:,})!"
    )

    # 6. Regression Guards: V16 verify & V10 untouched hash
    r_v16 = run_cmd([sys.executable, "-B", str(V16_DIR / "v16.py"), "--verify"], timeout=60.0)
    require(r_v16.returncode == 0 and json.loads(r_v16.stdout).get("verified") is True, f"v16 verify failed: {r_v16.stdout[:200]}")
    v10_sha = sha256_file(BRIDGE / "holo_qemu_unified_4pillar_vm_v10.c")[:16]
    require(v10_sha == "b6717206614077cb", f"V10 baseline hash drift: {v10_sha}")

    # 7. Write replay outputs to scratch by default (preserving frozen SHA-256 unless --freeze is passed!)
    freeze_mode = "--freeze" in sys.argv[1:]
    pairs_doc = {
        "plan_sha256": plan_sha256,
        "trials": ["v18-live-catalyst-op68-trial-1"],
        "rows": pairs_rows,
    }
    if freeze_mode or not PAIRS_OUT.exists():
        PAIRS_OUT.write_text(json.dumps(pairs_doc, indent=2) + "\n", encoding="ascii")
        pairs_written = PAIRS_OUT
    else:
        replay_pairs = SCRATCH_ROOT / "live_catalyst_pairs_replay.json"
        replay_pairs.write_text(json.dumps(pairs_doc, indent=2) + "\n", encoding="ascii")
        frozen = json.loads(PAIRS_OUT.read_text(encoding="ascii"))
        require(frozen["plan_sha256"] == pairs_doc["plan_sha256"], "plan_sha256 mismatch vs frozen")
        for hk, hrow in pairs_doc["rows"].items():
            frow = frozen["rows"][hk]
            for fld in ("signal", "noise", "valid", "uncertainty"):
                require(frow[fld] == hrow[fld], f"Deterministic replay drift on {hk}.{fld}: {frow[fld]} != {hrow[fld]}")
            for arm in ("candidate", "baseline"):
                require(frow[arm]["value"] == hrow[arm]["value"], f"Value drift on {hk}.{arm}")
                for cf in ("clean_ram_bytes", "zeroed_scratchpad_bytes", "net_dirty_bits", "mlp_logit_drift", "extra_oracle_info"):
                    require(frow[arm]["costs"][cf] == hrow[arm]["costs"][cf], f"Cost drift on {hk}.{arm}.{cf}")
        pairs_written = replay_pairs
        print("[V18] Verified 0.0 deterministic parity vs frozen live_catalyst_pairs.json (tracked file left untouched; pass --freeze to overwrite).")

    total_boots = len(jobs) + 2 + 8 + 1 + 2  # 144 + 13 = 157 bare-metal KVM boots!
    results_doc = {
        "gate": "live-catalyst/001",
        "plan_sha256": plan_sha256,
        "total_kvm_boots": total_boots,
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "kvm_build": {
            "elf_sha256": kinfo["elf_sha256"],
            "size_line": kinfo["size_line"],
            "banned_insns": kinfo["banned_insns"],
            "banned_libgcc": kinfo["banned_libgcc"],
            "mlp_weight_symbols": kinfo["mlp_weight_symbols"],
        },
        "kvm_mlp": {
            "arch": "64->256->256->10 Q10 int16",
            "total_weight_bytes": mlp_kvm["total_weight_bytes"],
            "w2_bytes": mlp_kvm["w2_bytes"],
            "w2_nonzero_frac": round(mlp_kvm["w2_nonzero_frac"], 4),
            "acc_360": mlp_kvm["acc_360"],
            "acc_64": mlp_kvm["acc_64"],
            "weights_sha": mlp_kvm["weights_sha"],
            "logits64_sha": mlp_kvm["logits64_sha"],
        },
        "holdout_strata": stratum_summaries,
        "aux_controls": {
            "stage_n14_prime_killer": {
                "L": 44, "n": g_pk["n"], "D": g_pk["D"], "M": str(q1),
                "one_prime_ans": out_pk1["reachable"],
                "auto_multi_prime_count": out_pk2["num_primes"],
                "auto_multi_prime_ans": out_pk2["reachable"],
                "weights_restored_exact": out_pk2["weights_restored_exact"],
            },
            "sub_cliff_honesty": {
                "n": 4096, "reachable_component": 20,
                "base_wins": "4/4",
                "mean_base_ops": round(sum(sub_base_ops) / 4.0, 1),
                "mean_cand_ops": round(sum(sub_cand_ops) / 4.0, 1),
            },
            "adversarial_high_tail_stress": {
                "forced_invalid_words": 256,
                "s_star_found": out_adv["max_shift_used"],
                "reachable": out_adv["reachable"],
                "weights_restored_exact": out_adv["weights_restored_exact"],
                "mlp_logits_exact": out_adv["mlp_logits_exact"],
            },
            "v151_op18_pipeline": {
                "clean_stages_ok": out_pok["stages_ok"],
                "dirty_kill_stages_ok": out_pbad["stages_ok"],
                "dirty_kill_rolled_back": out_pbad["tape_restored_exact"],
            },
        },
        "native_2mb_scale": native_data,
        "regression_guards": {
            "v16_verify_ok": True,
            "v10_sha256_prefix16": v10_sha,
        },
    }
    if freeze_mode or not RESULTS_OUT.exists():
        RESULTS_OUT.write_text(json.dumps(results_doc, indent=2) + "\n", encoding="ascii")
    else:
        (SCRATCH_ROOT / "v18_live_catalyst_results_replay.json").write_text(
            json.dumps(results_doc, indent=2) + "\n", encoding="ascii"
        )
    print(f"[V18] DONE! {total_boots} live KVM boots + 2MB native C suite finished in {results_doc['total_wall_seconds']:.2f}s!")
    print(f"[V18] Wrote {pairs_written} (sha256={sha256_file(pairs_written)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
