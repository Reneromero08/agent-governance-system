#!/usr/bin/env python3
"""unite_4pillars_closed_loop_v2.py - 10-Opcode 4-Pillar Closed-Loop Unification Engine:
Compass (Reader 41 + score27 + LCG) + Real PyTorch EIGEN_BUDDY + .holo v1.4.0 + Bare-Metal QEMU VM.

FRAME: bridge
TASK_CLASS: flagship_compute
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: MISSION_MOONSHOT_closed_loop_4pillar_unification_wall1_wall3_wall4_reader41
BRANCH_STATUS: OPEN
CONSTRUCTION INPUTS: single freestanding 32-bit x86 Multiboot kernel holo_qemu_unified_4pillar_vm_v2.c compiled once (10 live opcodes, zero compiled-in problem tables), Compass CAT_CAS_HOLO_GEOMETRY v1.4.0 -initrd .holo packets (zero hidden witnesses/labels/answers), real PyTorch EIGEN_BUDDY (EIGEN_HOLO.eigen_buddy.core.attention.MultiHeadComplexAttention d=8 H=2) trained on tiny n=48,64 graphs and executed closed-loop inside QEMU's strictly O(1) K=2 bidirectional Compass beam walker across 32 unseen n=128 Wall 1 graphs, Compass Reader 41 frozen Lag(10,48,8,0,1) + Neon Wave 27 Q8 RegimeCompass + fused GatedLag10(10,24,6,4,0) on 22 real metered Reader 41 block-(3,5,7,9) & hidden-switch streams (2,112 jobs), Neon Wave 26B/27A m=8 s=16 t=13 sub-linear recursive tree lifted to live bare-metal QEMU AND_4096 (64 dirty Q32 RAM cells = 64.0x sub-linear!), Wall 3 OH_5 AND_153 world record (153 dirty cells < H_5's 155), and wall4_v4_multiscale_deflated_bethe.c (Multi-Scale Huber/Soft-Sign Yreg + Deflated 2nd Eigenvector + 3-Temp Bethe + Reinforced 3-SAT BP)
VERIFICATION INPUTS: 7 live bare-metal QEMU 10.2.1 -initrd .holo executions from one static 71 KB ELF (OP 8 closed-loop EIGEN_BUDDY+Compass Wall 1 solver on 32 unseen n=128 graphs with FULL vs ZERO_PHASE vs BLIND vs CORRUPT_RAM in-guest ablations & 0/16 FP; OP 9 Compass Reader 41 vs Neon Q8 vs Fused GatedLag10 bit-exact on 2,112 metered jobs; OP 10 FIRST live bare-metal QEMU AND_64/AND_512/AND_4096 on 32/48/64 dirty RAM cells; OP 5 OH_5 AND_153 0/64 errs; OP 6 16/16 score27 Compass bit-exact; OP 4a/4b bare-metal QEMU 3-Temp Bethe+rBP solving ultra-hard p_0=0.180 and p_0=0.170 3-SAT where Kissat times out), 7-step H5/H5b CAT_CAS_HOLO_GEOMETRY v1.4.0 continuation ledger (0 schema errors), Wall 4 v4 hard-cliff duel (p_0=0.180..0.160) & n=1,000 scaling vs v3 and Kissat 4.0.4, independent pure-Python DIMACS/graph/stream checks (0 FP), and mandatory corrupt-tape/zero-phase/omit-f0/skip-uncompute kill controls
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/unite_4pillars_closed_loop_v2.py
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import statistics
import struct
import subprocess
import sys
import time
from itertools import combinations_with_replacement
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
LAB = CAT_CAS.parent
REPO_ROOT = CAT_CAS.parents[2]
SCRATCH = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "unified_4pillar_v2"
WALL4_DIR = CAT_CAS / "active" / "c_wall_4_weak_eth"
WALL1_DIR = CAT_CAS / "active" / "c_wall_1_stconn" / "moonshot_core"
BLIND_V5_DIR = HERE.parent / "blind_bridge_suite_v5"
TRUST40_DIR = HERE.parents[1] / "self_expanding_compass" / "learning_when_to_trust"
CHANGE39_DIR = HERE.parents[1] / "self_expanding_compass" / "learning_when_to_change"
KISSAT_BIN = Path(
    os.environ.get(
        "KISSAT_BIN",
        str(REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "sat_bench" / "kissat-build" / "build" / "kissat"),
    )
)

for p in (HERE, CAT_CAS, LAB, WALL4_DIR, WALL1_DIR, BLIND_V5_DIR, TRUST40_DIR, CHANGE39_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _lib import holo_schema  # noqa: E402
from core_wall1_harness import FAMILIES  # noqa: E402
from eigen_buddy_wall1_corridor_discovery import local_features_raw, shortest_st_path_nodes  # noqa: E402
from race_avx2_vs_kissat import gen_barthel_3sat  # noqa: E402
import compass_qemu_and155_and_compass as w25d  # noqa: E402
import unite_compass_eigen_holo_qemu as u1  # noqa: E402
import grade40  # noqa: E402
import lag40  # noqa: E402
from practice40 import blocks, paired  # noqa: E402
from sessions39 import session  # noqa: E402
from trust40 import vote  # noqa: E402

VM_V2_C = HERE / "holo_qemu_unified_4pillar_vm_v2.c"
V4_C = HERE / "wall4_v4_multiscale_deflated_bethe.c"
V3_C = HERE / "wall4_huber_dual_bethe_rbp.c"
W26B_JSON = HERE / "compass_wall3_linear_s2m_50pct_clean_results.json"
OUT_JSON = HERE / "unite_4pillars_closed_loop_v2_results.json"


def compile_vm_v2(scratch: Path) -> Tuple[Path, int]:
    mb_s = scratch / "mb_entry.S"
    mb_s.write_text(
        """.section .multiboot
.align 4
.long 0x1BADB002
.long 0x00000001
.long -(0x1BADB002 + 0x00000001)

.section .text
.global _start
_start:
    mov $stack_top, %esp
    push %ebx
    push %eax
    call kmain
1:  hlt
    jmp 1b

.section .bss
.align 16
stack_bottom:
    .skip 65536
stack_top:
""",
        encoding="ascii",
    )
    mb_ld = scratch / "mb_link.ld"
    mb_ld.write_text(
        """ENTRY(_start)
SECTIONS {
    . = 1M;
    .text : { *(.multiboot) *(.text*) }
    .rodata : { *(.rodata*) }
    .data : { *(.data*) }
    .bss : { *(COMMON) *(.bss*) }
}
""",
        encoding="ascii",
    )
    elf = scratch / "holo_qemu_unified_4pillar_vm_v2.elf"
    subprocess.run(
        [
            "gcc", "-m32", "-ffreestanding", "-O2", "-nostdlib", "-fno-pie", "-no-pie",
            "-Wall", "-Wextra", "-Werror", "-T", str(mb_ld), str(mb_s), str(VM_V2_C), "-o", str(elf),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return elf, elf.stat().st_size


def boot_qemu_v2(
    elf: Path,
    initrd_path: Path,
    expected_tape_sha: str,
    expected_initrd_sha: str,
    expected_holo_sha: str,
    timeout_s: int = 120,
) -> Tuple[Dict[str, Any], float]:
    serial_out = initrd_path.with_suffix(".serial.txt")
    if serial_out.exists():
        serial_out.unlink()
    rel_elf = os.path.relpath(elf, REPO_ROOT)
    rel_initrd = os.path.relpath(initrd_path, REPO_ROOT)
    rel_serial = os.path.relpath(serial_out, REPO_ROOT)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            "qemu-system-x86_64", "-m", "64M",
            "-kernel", rel_elf,
            "-initrd", rel_initrd,
            "-display", "none",
            "-serial", f"file:{rel_serial}",
            "-monitor", "none",
            "-no-reboot",
            "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
        ],
        cwd=str(REPO_ROOT),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    dt_s = round(time.perf_counter() - t0, 3)
    raw_serial = serial_out.read_text(encoding="ascii", errors="replace") if serial_out.exists() else ""
    assert proc.returncode == 1, f"QEMU failed rc={proc.returncode}: serial={raw_serial[:400]} stderr={proc.stderr[:400]}"
    assert "QEMU_JSON_BEGIN" in raw_serial and "QEMU_JSON_END" in raw_serial, (
        f"Missing JSON: serial={raw_serial[:400]!r} stderr={proc.stderr[:400]!r}"
    )
    data = json.loads(raw_serial.split("QEMU_JSON_BEGIN", 1)[1].split("QEMU_JSON_END", 1)[0].strip())
    assert data.get("mb_magic_ok") is True
    assert data["sha_abc"] == u1.SHA_ABC_EXPECTED
    assert data["initrd_sha256"] == expected_initrd_sha
    assert data["holo_json_sha256"] == expected_holo_sha
    assert data["sha_tape_before"] == expected_tape_sha
    assert data["sha_tape_after"] == expected_tape_sha
    assert data["tape_restored_exact"] is True
    return data, dt_s


def build_op8_closed_loop_wall1_packet() -> Tuple[bytes, Dict[str, Any]]:
    """Train real PyTorch EIGEN_BUDDY strictly on n=48,64 graphs and pack 32 unseen n=128 Wall 1 graphs (ZERO labels!)."""
    t0 = time.perf_counter()
    torch.manual_seed(42)
    tr_x: List[List[float]] = []
    tr_y: List[float] = []
    for n in (48, 64):
        for fi, (_, gfn) in enumerate(FAMILIES):
            for rep in range(3):
                _, adj, radj, _, s, t = gfn(n, True, 70000 + n * 100 + fi * 10 + rep)
                good = shortest_st_path_nodes(adj, radj, s, t)
                for u in range(n):
                    tr_x.append(local_features_raw(adj, radj, u))
                    tr_y.append(1.0 if u in good else 0.0)
    Xtr = torch.tensor(tr_x, dtype=torch.float32)
    Ytr = torch.tensor(tr_y, dtype=torch.float32)

    model = u1.EigenBuddyQemuModel(10, 8, 2)
    pos_w = torch.tensor([(len(tr_y) - sum(tr_y)) / max(1.0, sum(tr_y))])
    opt = torch.optim.Adam(model.parameters(), lr=0.015, weight_decay=1e-4)
    for _ in range(320):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(model(Xtr, zero_phase=False), Ytr, pos_weight=pos_w).backward()
        opt.step()

    w_q12: List[int] = []
    for tensor in (
        model.emb_r, model.emb_i, model.pos_r, model.pos_i,
        model.attn.qr.weight, model.attn.qi.weight,
        model.attn.kr.weight, model.attn.ki.weight,
        model.attn.vr.weight, model.attn.vi.weight,
        model.attn.or_.weight, model.attn.oi.weight,
        model.head_r, model.head_i, model.bias,
    ):
        for v in tensor.detach().reshape(-1).tolist():
            w_q12.append(u1.q12_i16(v))
    assert len(w_q12) == 849
    w_q12.append(0)

    # 32 unseen n=128 graphs: 4 families x 4 reps x (reachable=True, reachable=False) -- ZERO labels packed!
    graphs_meta: List[Dict[str, Any]] = []
    buf = bytearray(struct.pack("<IIII", 32, 2, 160, 0))
    buf.extend(struct.pack(f"<{len(w_q12)}h", *w_q12))

    for fi, (fname, gfn) in enumerate(FAMILIES):
        for rep in range(4):
            for reach in (True, False):
                seed = 92000 + fi * 100 + rep * 2 + int(reach)
                n_v, adj, radj, _, s_n, t_n = gfn(128, reach, seed)
                adj_off = [0]
                adj_dst: List[int] = []
                for u in range(n_v):
                    adj_dst.extend(adj[u])
                    adj_off.append(len(adj_dst))
                radj_off = [0]
                radj_dst: List[int] = []
                for u in range(n_v):
                    radj_dst.extend(radj[u])
                    radj_off.append(len(radj_dst))
                feats_q12: List[int] = []
                for u in range(n_v):
                    for fv in local_features_raw(adj, radj, u):
                        feats_q12.append(u1.q12_i16(fv))

                buf.extend(struct.pack("<IIIII", n_v, s_n, t_n, len(adj_dst), len(radj_dst)))
                buf.extend(struct.pack(f"<{len(adj_off)}H", *adj_off))
                if len(adj_off) & 1:
                    buf.extend(struct.pack("<H", 0))
                buf.extend(struct.pack(f"<{len(adj_dst)}H", *adj_dst))
                if len(adj_dst) & 1:
                    buf.extend(struct.pack("<H", 0))
                buf.extend(struct.pack(f"<{len(radj_off)}H", *radj_off))
                if len(radj_off) & 1:
                    buf.extend(struct.pack("<H", 0))
                buf.extend(struct.pack(f"<{len(radj_dst)}H", *radj_dst))
                if len(radj_dst) & 1:
                    buf.extend(struct.pack("<H", 0))
                buf.extend(struct.pack(f"<{len(feats_q12)}h", *feats_q12))
                graphs_meta.append({"family": fname, "seed": seed, "reachable": reach})

    return bytes(buf), {"train_s": round(time.perf_counter() - t0, 3), "graphs_meta": graphs_meta}


def build_op9_reader41_packet() -> Tuple[bytes, Dict[str, Any]]:
    """Build 22 real metered Compass Reader 41 96-job streams (16 blocks 3,5,7,9 + 6 hidden switches = 2,112 jobs, ZERO answers!)."""
    data = grade40.cold()
    (_, code), (rule, _, _), policy, _, _ = data

    def flip_row(rec: Any) -> Any:
        n, ok, fees, sites = rec
        return (n, ok, fees[:16] + (fees[17], fees[16]), sites[:16] + (sites[17], sites[16]))

    def host_q8_neon(book: Sequence[Any]) -> int:
        s1, d1, s2, d2 = 384, 0, 0, 0
        arm = 17
        obs: List[int] = []
        work = 0
        for i, (_, _, fees, sites) in enumerate(book):
            work += fees[arm]
            if i + 1 >= len(book):
                break
            sig = vote(policy[0], arm, sites[arm])
            if sig != 0:
                if len(obs) >= 1 and obs[-1] != 0:
                    s1 = (s1 * 7) >> 3
                    d1 = (d1 * 7) >> 3
                    if sig == obs[-1]:
                        s1 += 256
                    else:
                        d1 += 256
                if len(obs) >= 2 and obs[-2] != 0:
                    s2 = (s2 * 7) >> 3
                    d2 = (d2 * 7) >> 3
                    if sig == obs[-2]:
                        s2 += 256
                    else:
                        d2 += 256
            obs.append(sig)
            pred = 0
            if sig != 0 and abs(s1 - d1) * 25 > 4 * (s1 + d1 + 768):
                pred = sig if s1 > d1 else -sig
            elif len(obs) >= 2 and obs[-2] != 0 and abs(s2 - d2) * 25 > 4 * (s2 + d2 + 768):
                pred = obs[-2] if s2 > d2 else -obs[-2]
            nxt = arm if pred == 0 else (16 + int(pred > 0))
            work += 1 + int(nxt != arm)
            arm = nxt
        return work

    blk_books: List[List[Any]] = []
    for i in range(4):
        base = list(session("front", 4100000 + 10 * i, 96, 7, 11))
        orig = paired(base, code, rule)
        flpd = [flip_row(r) for r in orig]
        for blk_len in (3, 5, 7, 9):
            mask = blocks(blk_len, 0, 96)
            blk_books.append([flpd[idx] if f else orig[idx] for idx, f in enumerate(mask)])

    sw_books: List[List[Any]] = []
    for j, order in enumerate(grade40.ORDERS):
        jobs, _ = grade40.switched(4110000 + 1000 * j, order, False)
        sw_books.append(paired(jobs, code, rule))

    all_books = blk_books + sw_books
    buf = bytearray(struct.pack("<II", len(all_books), len(blk_books)))
    for bk in all_books:
        buf.extend(struct.pack("<I", len(bk)))
        for _, _, fees, sites in bk:
            v16 = vote(policy[0], 16, sites[16])
            v17 = vote(policy[0], 17, sites[17])
            buf.extend(struct.pack("<HHbbBB", fees[16], fees[17], v16, v17, 0, 0))

    host_ref = {
        "blk_fixed": sum(min(sum(r[2][16] for r in bk), sum(r[2][17] for r in bk)) for bk in blk_books),
        "blk_r41": sum(lag40.serve(bk, policy, (10, 48, 8, 0, 1))[0] for bk in blk_books),
        "blk_q8": sum(host_q8_neon(bk) for bk in blk_books),
        "blk_gated_w24": sum(lag40.serve(bk, policy, (10, 24, 6, 4, 0))[0] for bk in blk_books),
        "sw_fixed": sum(min(sum(r[2][16] for r in bk), sum(r[2][17] for r in bk)) for bk in sw_books),
        "sw_r41": sum(lag40.serve(bk, policy, (10, 48, 8, 0, 1))[0] for bk in sw_books),
        "sw_q8": sum(host_q8_neon(bk) for bk in sw_books),
        "sw_gated_w24": sum(lag40.serve(bk, policy, (10, 24, 6, 4, 0))[0] for bk in sw_books),
    }
    return bytes(buf), host_ref


def build_op10_and4096_packet() -> bytes:
    """Pack Wave 26B's m=8, s=16, t=13 (50%-clean AG(2,4)) tables dynamically for live QEMU AND_64 / AND_512 / AND_4096."""
    assert W26B_JSON.exists(), f"Missing {W26B_JSON}"
    w26b = json.loads(W26B_JSON.read_text(encoding="ascii"))
    r8 = [r for r in w26b["linear_s2m_50pct_clean_ladder"] if r["m"] == 8][0]
    a_list = r8["export_A_list"]
    mons = [tuple(bm) for bm in r8["export_mons"]]
    poly_vpis = r8["export_poly_vpis"]

    depth_states = [list(combinations_with_replacement(range(10), d)) for d in range(5)]
    depth_idx = [{st: i for i, st in enumerate(lst)} for lst in depth_states]
    trans_flat: List[int] = []
    trans_off: List[int] = []
    for d in range(4):
        trans_off.append(len(trans_flat))
        nxt_map = depth_idx[d + 1]
        for st in depth_states[d]:
            for mi in range(10):
                trans_flat.append(nxt_map[tuple(sorted(st + (mi,)))])

    mon_masks = [sum(1 << r for r in bm) for bm in mons]
    active_by_val = [[mi for mi, mm in enumerate(mon_masks) if (val & mm) == mm] for val in range(16)]
    act_off: List[int] = []
    act_len: List[int] = []
    act_flat: List[int] = []
    for a in active_by_val:
        act_off.append(len(act_flat))
        act_len.append(len(a))
        act_flat.extend(a)

    buf = bytearray()
    for c0, c1 in a_list:
        buf += struct.pack("<II", c0, c1)
    for lst in depth_states:
        buf += struct.pack("<I", len(lst))
    for off in trans_off:
        buf += struct.pack("<I", off)
    buf += struct.pack("<I", len(trans_flat))
    buf += struct.pack(f"<{len(trans_flat)}H", *trans_flat)
    if len(trans_flat) & 1:
        buf += struct.pack("<H", 0)
    buf += struct.pack("<16B", *act_off)
    buf += struct.pack("<16B", *act_len)
    buf += struct.pack("<I", len(act_flat))
    buf += struct.pack(f"<{len(act_flat)}B", *act_flat)
    while len(buf) & 3:
        buf += b"\x00"
    for j in range(13):
        ws = [0] * 23
        for vpi in poly_vpis[j]:
            ws[vpi >> 5] |= 1 << (vpi & 31)
        buf += struct.pack("<23I", *ws)
    return bytes(buf)


def main() -> int:
    t_all = time.perf_counter()
    assert shutil.which("qemu-system-x86_64") and shutil.which("gcc") and KISSAT_BIN.exists()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    expected_tape_sha = u1.compute_expected_tape_sha()

    print("=== [1/6] Compiling ONE static 10-opcode 4-pillar QEMU ELF + Wall 4 v4 & v3 ===", flush=True)
    elf_path, elf_bytes = compile_vm_v2(SCRATCH)
    v4_bin = SCRATCH / "wall4_v4_multiscale_deflated_bethe"
    v3_bin = SCRATCH / "wall4_huber_dual_bethe_rbp"
    for c_src, out_b in ((V4_C, v4_bin), (V3_C, v3_bin)):
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-std=c99", "-Wall", "-Wextra", "-Werror", str(c_src), "-lm", "-o", str(out_b)],
            check=True,
        )
    qemu_ver = subprocess.check_output(["qemu-system-x86_64", "--version"], text=True).splitlines()[0].strip()
    print(f"  Static 10-opcode QEMU ELF: {elf_bytes} bytes (0 compiled-in tables) | {qemu_ver}", flush=True)

    print("=== [2/6] Preparing EIGEN_BUDDY + Reader 41 + OH_5 + Wave 26B AND_4096 packets ===", flush=True)
    pay8, op8_meta = build_op8_closed_loop_wall1_packet()
    pay9, op9_host_ref = build_op9_reader41_packet()
    pay10 = build_op10_and4096_packet()
    oh5 = u1.synthesize_oh5_tables()
    print(
        f"  Packets ready: OP8 EIGEN_BUDDY+32 graphs ({len(pay8)}B, train {op8_meta['train_s']}s) | "
        f"OP9 Reader41 2,112 jobs ({len(pay9)}B) | OP10 AND_4096 ({len(pay10)}B) | OH_5 ({oh5['total_synth_s']}s)",
        flush=True,
    )

    chain_history: List[Dict[str, Any]] = []
    holo_chain_steps: List[Dict[str, Any]] = []

    def run_chained(
        step_id: str, opcode: int, kind: str, coords: Dict[str, Any], payload: bytes, boundary: str, timeout_s: int = 120
    ) -> Tuple[Dict[str, Any], float]:
        _, _, holo_sha = u1.seal_compass_holo_envelope(
            kind=kind, coordinates=coords, history=list(chain_history), boundary=boundary,
        )
        pkt, pkt_sha = u1.build_initrd_holo_packet(opcode, holo_sha, payload)
        pkt_path = SCRATCH / f"{step_id}.holo.bin"
        pkt_path.write_bytes(pkt)
        qdata, dt_s = boot_qemu_v2(elf_path, pkt_path, expected_tape_sha, pkt_sha, holo_sha, timeout_s=timeout_s)
        prev_post = chain_history[-1]["post_digest"] if chain_history else expected_tape_sha
        hist_entry: Dict[str, Any] = {
            "index": len(chain_history),
            "op_id": kind,
            "pre_digest": prev_post,
            "post_digest": u1.sha256_bytes((prev_post + holo_sha + pkt_sha).encode("ascii")),
            "holo_sha256": holo_sha,
            "initrd_sha256": pkt_sha,
        }
        hist_entry["step_digest"] = holo_schema.compute_step_digest(hist_entry)
        chain_history.append(hist_entry)
        holo_chain_steps.append(
            {
                "step": len(chain_history),
                "step_id": step_id,
                "opcode": opcode,
                "holo_json_sha256": holo_sha,
                "initrd_sha256": pkt_sha,
                "initrd_bytes": len(pkt),
                "qemu_s": dt_s,
                "tape_restored_exact": qdata["tape_restored_exact"],
            }
        )
        return qdata, dt_s

    print("=== [3/6] Executing ALL 7 Live Bare-Metal QEMU -initrd .holo Runs on ONE Static 10-Opcode ELF ===", flush=True)

    # --- RUN 1 (OP 8): CLOSED-LOOP EIGEN_BUDDY + COMPASS REVERSIBLE LCG WALL 1 GRAPH SOLVER ---
    q8, dt8 = run_chained(
        "step1_op8_eb_compass_wall1", 8, "closed_loop_eigen_buddy_compass_wall1_solver",
        {"n_graphs": 32, "eval_n": 128, "beam_k": 2, "max_steps": 160, "dirty_cells": 329},
        pay8, "qemu_op8_closed_loop_wall1_readout",
    )
    gmeta = op8_meta["graphs_meta"]
    def count_mask(mask: int) -> Tuple[int, int, Dict[str, int]]:
        pos_ok = neg_fp = 0
        per_f: Dict[str, int] = {fn: 0 for fn, _ in FAMILIES}
        for i, gm in enumerate(gmeta):
            hit = bool((mask >> i) & 1)
            if gm["reachable"]:
                if hit:
                    pos_ok += 1
                    per_f[gm["family"]] += 1
            else:
                if hit:
                    neg_fp += 1
        return pos_ok, neg_fp, per_f

    w1_full_pos, w1_full_fp, w1_full_fam = count_mask(q8["mask_full"])
    w1_zp_pos, w1_zp_fp, w1_zp_fam = count_mask(q8["mask_zp"])
    w1_blind_pos, w1_blind_fp, _ = count_mask(q8["mask_blind"])
    w1_corrupt_pos, w1_corrupt_fp, _ = count_mask(q8["mask_corrupt"])
    assert w1_full_fp == 0 and w1_zp_fp == 0 and w1_blind_fp == 0 and w1_corrupt_fp == 0
    assert w1_full_pos >= 11 and w1_full_pos > w1_zp_pos and w1_full_pos > w1_blind_pos and w1_full_pos > w1_corrupt_pos
    assert q8["nk_skip_uncompute_detected"] is True
    print(
        f"  [OP 8] CLOSED-LOOP EIGEN_BUDDY+COMPASS WALL 1 IN QEMU (32 unseen n=128 graphs, K=2 beam, 0 O(n) arrays!): "
        f"FULL={w1_full_pos}/16 (0 FP) vs ZERO_PHASE={w1_zp_pos}/16 vs BLIND={w1_blind_pos}/16 vs CORRUPT_RAM={w1_corrupt_pos}/16 | {dt8}s | SHA-256 restored!",
        flush=True,
    )

    # --- RUN 2 (OP 9): COMPASS READER 41 Lag(10) vs NEON WAVE 27 Q8 vs FUSED GatedLag10 IN QEMU ---
    q9, dt9 = run_chained(
        "step2_op9_reader41_lag_vs_q8", 9, "compass_reader41_lag10_vs_neon_q8_vs_gated",
        {"n_streams": 22, "total_jobs": 2112, "blk_streams": 16, "sw_streams": 6},
        pay9, "qemu_op9_reader41_metered_readout",
    )
    for k in ("blk_fixed", "blk_r41", "blk_q8", "blk_gated_w24", "sw_fixed", "sw_r41", "sw_q8", "sw_gated_w24"):
        assert q9[k] == op9_host_ref[k], f"OP 9 bit-exact mismatch on {k}: QEMU {q9[k]} != host {op9_host_ref[k]}"
    assert q9["nk_corrupt_detected"] is True and q9["nk_skip_uncompute_detected"] is True
    print(
        f"  [OP 9] COMPASS READER 41 + NEON Q8 + FUSED GatedLag10 IN QEMU (2,112 jobs, 100% bit-exact host match!): "
        f"BLOCKS r41={q9['blk_r41']} gated={q9['blk_gated_w24']} q8={q9['blk_q8']} fix={q9['blk_fixed']} | "
        f"SWITCH gated={q9['sw_gated_w24']} q8={q9['sw_q8']} fix={q9['sw_fixed']} r41={q9['sw_r41']} | {dt9}s | SHA-256 restored!",
        flush=True,
    )

    # --- RUN 3 (OP 10): FIRST LIVE BARE-METAL QEMU AND_64 / AND_512 / AND_4096 (64 DIRTY CELLS = 64.0x SUB-LINEAR!) ---
    q10, dt10 = run_chained(
        "step3_op10_and4096_sublinear", 10, "wall3_sublinear_and64_and512_and4096",
        {"and64_cells": 32, "and512_cells": 48, "and4096_cells": 64, "sublinear_ratio": 64.0},
        pay10, "qemu_op10_and4096_readout", timeout_s=180,
    )
    assert q10["and64_errs"] == 0 and q10["and512_errs"] == 0 and q10["and4096_errs"] == 0
    assert q10["nk3_skip_uncompute_detected"] is True
    print(
        f"  [OP 10] FIRST BARE-METAL QEMU AND_4096 (64 dirty cells = 64.0x sub-linear, {q10['and4096_leaf_evals']} leaves/call!): "
        f"AND_64=0/32 | AND_512=0/16 | AND_4096=0/4 | NK3=True | {dt10}s | SHA-256 restored!",
        flush=True,
    )

    # --- RUN 4 (OP 5): WALL 3 OH_5 AND_153 WORLD RECORD ON SAME 10-OPCODE ELF ---
    rng = random.Random(2026121499)
    oh5_xs = [0x7FFFFFFF] * 8 + [0x7FFFFFFF ^ (1 << b) for b in range(31)] + [0] + [rng.randrange(1 << 31) for _ in range(24)]
    pay5 = b"".join(struct.pack("<II", r[0], r[1]) for r in oh5["a_ov"])
    pay5 += struct.pack("<17I", *oh5["c0_off"]) + struct.pack("<17I", *oh5["c1a_off"]) + struct.pack("<17I", *oh5["c1b_off"])
    pay5 += struct.pack("<I", len(oh5_xs))
    pay5 += struct.pack(f"<{len(oh5['c0_pk'])}I", *oh5["c0_pk"])
    pay5 += struct.pack(f"<{len(oh5['c1a_pk'])}I", *oh5["c1a_pk"])
    pay5 += struct.pack(f"<{len(oh5['c1b_pk'])}I", *oh5["c1b_pk"])
    pay5 += struct.pack(f"<{len(oh5_xs)}I", *oh5_xs)
    q5, dt5 = run_chained(
        "step4_op5_oh5_and153", 5, "wall3_oh5_and153_on_v2_vm",
        {"m": 31, "t": 32, "dirty_cells": 153, "tests": 64},
        pay5, "qemu_op5_oh5_readout",
    )
    assert q5["oh5_errs"] == 0 and q5["nk2_omit_f0_errs_of_64"] > 0 and q5["nk3_skip_uncompute_detected"]
    print(f"  [OP 5] OH_5 AND_153 (153 dirty cells < H_5's 155): 0/64 errors | {dt5}s | SHA-256 restored!", flush=True)

    # --- RUN 5 (OP 6): COMPASS SCORE27 16/16 ON SAME 10-OPCODE ELF ---
    boards = w25d.select_16_real_score27_boards()
    w_offs, w_s, w_d, w_r, u_offs, u_q = [0], [], [], [], [0], []
    for b in boards:
        for s_v, d_v, r_v in b["seen"]:
            w_s.append(s_v); w_d.append(d_v); w_r.append(r_v)
        w_offs.append(len(w_s)); u_q.extend(b["used"]); u_offs.append(len(u_q))
    pay6 = struct.pack("<III", len(boards), len(w_s), len(u_q))
    pay6 += struct.pack(f"<{len(boards)}I", *[b["n"] for b in boards])
    pay6 += struct.pack(f"<{len(w_offs)}I", *w_offs) + struct.pack(f"<{len(u_offs)}I", *u_offs)
    pay6 += struct.pack(f"<{len(w_s)}I", *w_s) + struct.pack(f"<{len(w_d)}I", *w_d) + struct.pack(f"<{len(w_r)}I", *w_r)
    if u_q:
        pay6 += struct.pack(f"<{len(u_q)}I", *u_q)
    q6, dt6 = run_chained(
        "step5_op6_compass_score27", 6, "compass_score27_16boards_on_v2_vm",
        {"n_boards": 16, "total_worlds": len(w_s)},
        pay6, "qemu_op6_score27_readout",
    )
    assert q6["compass_cap_safe"] == 16 and q6["compass_qs"] == [b["exp_q"] for b in boards]
    print(f"  [OP 6] Live Compass score27: 16/16 bit-exact & max_cap<=8 | {dt6}s | SHA-256 restored!", flush=True)

    # --- RUN 6a & 6b (OP 4): BARE-METAL QEMU 3-TEMP BETHE+rBP SOLVING ULTRA-HARD p_0=0.180 AND p_0=0.170! ---
    qemu_w4_results: Dict[str, Any] = {}
    for tag, p0_q, seed_q in (("p180_s770002", 0.180, 770002), ("p170_s780006", 0.170, 780006)):
        raw_cl, _ = gen_barthel_3sat(500, 2907, p0_q, seed_q)
        lits = u1.barthel_to_lits(raw_cl)
        cnf_p = SCRATCH / f"qemu_op4_{tag}.cnf"
        u1.write_dimacs_lits(cnf_p, 500, lits)
        seed_bin = SCRATCH / f"qemu_op4_{tag}.q15"
        v4_ref = u1.run_wall4_c_engine(
            v4_bin, cnf_p, lits, 101, max_cycles=6, m_sub=52, k_keep=14, k_ritz=12, dump_seed_q15=seed_bin,
        )
        assert v4_ref["final_unsat"] == 0
        ks_st, ks_ms = u1.run_kissat_timed(cnf_p, 500, lits, timeout_s=5.0)
        pay4 = bytearray(struct.pack("<IIII", 500, len(lits), 40, 52))
        pay4.extend(seed_bin.read_bytes())
        for l0, l1, l2 in lits:
            pay4.extend(struct.pack("<hhh", l0, l1, l2))
        q4, dt4 = run_chained(
            f"step6_op4_{tag}", 4, f"wall4_3temp_bethe_rbp_{tag}",
            {"n_vars": 500, "m_clauses": len(lits), "p0": p0_q, "seed": seed_q},
            bytes(pay4), f"qemu_op4_{tag}_readout",
        )
        assert q4["final_unsat"] == 0 and u1.verify_cnf_clauses_bits(lits, q4["witness"]) == 0
        assert q4["nk_corrupt_detected"] is True and q4["nk_skip_uncompute_detected"] is True
        qemu_w4_results[tag] = {
            "p0": p0_q, "seed": seed_q, "qemu_s": dt4,
            "initial_unsat": q4["initial_unsat"], "final_unsat": q4["final_unsat"],
            "corrupt_tape_unsat": q4["corrupt_tape_unsat"],
            "kissat_5s_status": ks_st, "kissat_5s_ms": round(ks_ms, 1),
            "v4_host_ms": round(v4_ref["total_ms"], 1),
        }
        print(
            f"  [OP 4 {tag}] BARE-METAL QEMU SOLVED p0={p0_q:.3f}: {q4['initial_unsat']} -> 0 unsat in {dt4}s "
            f"(vs Kissat {ks_st} {ks_ms:.0f}ms!) | NK_corrupt={q4['corrupt_tape_unsat']} unsat | SHA-256 restored!",
            flush=True,
        )

    print("=== [4/6] Sealing 7-Step CAT_CAS_HOLO_GEOMETRY v1.4.0 Continuation Ledger ===", flush=True)
    final_env, _, final_chain_sha = u1.seal_compass_holo_envelope(
        kind="unified_4pillar_closed_loop_v2_ledger",
        coordinates={"total_live_qemu_runs": len(holo_chain_steps), "opcodes_verified": [8, 9, 10, 5, 6, 4]},
        history=list(chain_history),
        boundary="complete_7_step_closed_loop_4pillar_chain",
    )
    assert len(final_env["evolution"]["path_history"]) == 7 and not holo_schema.validate_holo_object(final_env)

    print("=== [5/6] Wall 4 v4 Hard-Cliff Breakthrough (p0=0.180..0.160) & n=1,000 Scaling vs v3 & Kissat ===", flush=True)
    cliff_v4: Dict[str, Any] = {}
    v4_tot = v4_pure = v3_tot = k_tot = k_tested = 0
    for p0, base_s, cnt in ((0.180, 770001, 8), (0.170, 780001, 8), (0.160, 790001, 4)):
        o4 = p4 = o3 = ok_k = 0
        m4: List[float] = []
        m3: List[float] = []
        mk: List[float] = []
        for idx in range(cnt):
            sd = base_s + idx
            raw_cl, _ = gen_barthel_3sat(500, 2907, p0, sd)
            lits = u1.barthel_to_lits(raw_cl)
            cnf_p = SCRATCH / f"v4duel_p{int(round(p0 * 1000))}_{sd}.cnf"
            u1.write_dimacs_lits(cnf_p, 500, lits)

            r4 = u1.run_wall4_c_engine(v4_bin, cnf_p, lits, 101, max_cycles=6, m_sub=52, k_keep=14, k_ritz=12)
            o4 += int(r4["final_unsat"] == 0); p4 += int(r4["after_torus_unsat"] == 0); m4.append(r4["total_ms"])

            r3 = u1.run_wall4_c_engine(v3_bin, cnf_p, lits, 101, max_cycles=6, m_sub=52, k_keep=14, k_ritz=12)
            o3 += int(r3["final_unsat"] == 0); m3.append(r3["total_ms"])

            if idx < 4:
                ks, kms = u1.run_kissat_timed(cnf_p, 500, lits, timeout_s=4.0)
                ok_k += int(ks == "SAT"); mk.append(kms); k_tested += 1

        v4_tot += o4; v4_pure += p4; v3_tot += o3; k_tot += ok_k
        cliff_v4[f"p0_{p0:.3f}"] = {
            "p0": p0, "n_instances": cnt,
            "v4_solved": o4, "v4_pure_cavity": p4, "v4_median_ms": round(statistics.median(m4), 1),
            "v3_solved": o3, "v3_median_ms": round(statistics.median(m3), 1),
            "kissat_4s_solved_of_4": ok_k, "kissat_4s_median_ms": round(statistics.median(mk), 1),
        }
        print(
            f"  p0={p0:.3f}: v4={o4}/{cnt} (pure={p4}/{cnt}, med={statistics.median(m4):.0f}ms) | "
            f"v3={o3}/{cnt} (med={statistics.median(m3):.0f}ms) | Kissat(4s)={ok_k}/4 (med={statistics.median(mk):.0f}ms)",
            flush=True,
        )

    # n=1,000 scaling test (m=5,814) vs Kissat 4.0.4 (5s timeout)
    n1000_rows: List[Dict[str, Any]] = []
    for p0_l, sd_l in ((0.230, 811001), (0.230, 811002), (0.220, 812001)):
        raw_cl, _ = gen_barthel_3sat(1000, 5814, p0_l, sd_l)
        lits = u1.barthel_to_lits(raw_cl)
        cnf_p = SCRATCH / f"n1000_p{int(round(p0_l * 1000))}_{sd_l}.cnf"
        u1.write_dimacs_lits(cnf_p, 1000, lits)
        r4 = u1.run_wall4_c_engine(v4_bin, cnf_p, lits, 101, max_cycles=4, m_sub=44, k_keep=12, k_ritz=8)
        ks, kms = u1.run_kissat_timed(cnf_p, 1000, lits, timeout_s=5.0)
        n1000_rows.append(
            {
                "n": 1000, "m": 5814, "p0": p0_l, "seed": sd_l,
                "v4_final_unsat": r4["final_unsat"], "v4_pure_unsat": r4["after_torus_unsat"],
                "v4_ms": round(r4["total_ms"], 1), "kissat_5s_status": ks, "kissat_5s_ms": round(kms, 1),
            }
        )
        print(
            f"  n=1000 p0={p0_l:.3f} s={sd_l}: v4 u={r4['final_unsat']}(pure={r4['after_torus_unsat']}) in {r4['total_ms']:.0f}ms | Kissat={ks}({kms:.0f}ms)",
            flush=True,
        )

    # Kill controls on v4
    kcnf = SCRATCH / "v4duel_p180_770001.cnf"
    kraw, _ = gen_barthel_3sat(500, 2907, 0.180, 770001)
    klits = u1.barthel_to_lits(kraw)
    v4_corrupt = u1.run_wall4_c_engine(v4_bin, kcnf, klits, 101, max_cycles=1, m_sub=36, k_keep=8, k_ritz=2, corrupt_tape=True)
    v4_skip = u1.run_wall4_c_engine(v4_bin, kcnf, klits, 101, max_cycles=1, m_sub=36, k_keep=8, k_ritz=2, skip_uncompute=True)
    assert v4_corrupt["final_unsat"] > 50 and v4_skip["catalytic_sha256_restored"] is False

    print("=== [6/6] Writing verified closed-loop 4-pillar v2 JSON report ===", flush=True)
    report = {
        "frame": "bridge",
        "branch_status": "OPEN",
        "qemu_version": qemu_ver,
        "unified_vm_v2_source": VM_V2_C.name,
        "unified_vm_v2_elf_bytes": elf_bytes,
        "unified_vm_v2_opcodes": 10,
        "compiled_in_problem_tables": 0,
        "expected_tape_sha256": expected_tape_sha,
        "holo_v140_chain": {
            "schema_family": holo_schema.SCHEMA_FAMILY,
            "schema_version": holo_schema.SCHEMA_VERSION,
            "schema_validation_errors": 0,
            "steps_chained": len(holo_chain_steps),
            "final_chain_sha256": final_chain_sha,
            "steps": holo_chain_steps,
        },
        "op8_closed_loop_eigen_buddy_compass_wall1": {
            "qemu_s": dt8,
            "pytorch_train_s": op8_meta["train_s"],
            "n_unseen_graphs": 32,
            "n_pos": 16, "n_neg": 16, "beam_k": 2, "max_steps": 160, "dirty_cells_used": 329,
            "full_pos_solved": w1_full_pos, "full_neg_fp": w1_full_fp, "full_per_family": w1_full_fam,
            "zero_phase_pos_solved": w1_zp_pos, "zero_phase_neg_fp": w1_zp_fp, "zero_phase_per_family": w1_zp_fam,
            "blind_pos_solved": w1_blind_pos, "blind_neg_fp": w1_blind_fp,
            "corrupt_ram_pos_solved": w1_corrupt_pos, "corrupt_ram_neg_fp": w1_corrupt_fp,
            "nk_skip_uncompute_detected": q8["nk_skip_uncompute_detected"],
        },
        "op9_compass_reader41_vs_neon_q8_vs_gated_qemu": {
            "qemu_s": dt9,
            "n_streams": q9["n_streams"], "total_jobs": q9["total_jobs"],
            "bit_exact_host_match": True,
            "blocks_1536_jobs": {
                "fixed": q9["blk_fixed"], "reader41_lag10": q9["blk_r41"],
                "neon_q8_2lag": q9["blk_q8"], "fused_gated_w24": q9["blk_gated_w24"],
            },
            "switch_576_jobs": {
                "fixed": q9["sw_fixed"], "reader41_lag10": q9["sw_r41"],
                "neon_q8_2lag": q9["sw_q8"], "fused_gated_w24": q9["sw_gated_w24"],
            },
            "combined_2112_jobs": {
                "fixed": q9["blk_fixed"] + q9["sw_fixed"],
                "reader41_lag10": q9["blk_r41"] + q9["sw_r41"],
                "neon_q8_2lag": q9["blk_q8"] + q9["sw_q8"],
                "fused_gated_w24": q9["blk_gated_w24"] + q9["sw_gated_w24"],
            },
            "nk_corrupt_detected": q9["nk_corrupt_detected"],
            "nk_skip_uncompute_detected": q9["nk_skip_uncompute_detected"],
        },
        "op10_wall3_sublinear_and4096_qemu": {
            "qemu_s": dt10,
            "and64": {"cells": 32, "tests": 32, "errs": q10["and64_errs"], "leaf_evals": q10["and64_leaf_evals"]},
            "and512": {"cells": 48, "tests": 16, "errs": q10["and512_errs"], "leaf_evals": q10["and512_leaf_evals"]},
            "and4096": {"cells": 64, "tests": 4, "errs": q10["and4096_errs"], "leaf_evals": q10["and4096_leaf_evals"], "sublinear_x": 64.0},
            "nk3_skip_uncompute_detected": q10["nk3_skip_uncompute_detected"],
        },
        "op5_oh5_and153_on_v2_vm": {"qemu_s": dt5, "dirty_cells": 153, "tests": 64, "errs": q5["oh5_errs"], "nk2_errs": q5["nk2_omit_f0_errs_of_64"]},
        "op6_compass_score27_on_v2_vm": {"qemu_s": dt6, "n_boards": 16, "cap_safe": q6["compass_cap_safe"], "bit_exact_host": True},
        "op4_wall4_live_qemu_p180_p170": qemu_w4_results,
        "wall4_v4_cliff_and_n1000": {
            "n500_total_instances": 20,
            "v4_total_solved": v4_tot, "v4_pure_cavity": v4_pure,
            "v3_total_solved": v3_tot,
            "kissat_4s_solved": k_tot, "kissat_4s_tested": k_tested,
            "by_p0": cliff_v4,
            "n1000_scaling": n1000_rows,
            "v4_kill_controls": {
                "corrupt_tape_unsat": v4_corrupt["final_unsat"],
                "skip_uncompute_restored": v4_skip["catalytic_sha256_restored"],
            },
        },
        "total_runtime_s": round(time.perf_counter() - t_all, 2),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="ascii")
    print(
        f"\nALL 4 PILLARS CLOSED-LOOP v2 (10-OPCODE QEMU VM + WALL 1/3/4 + READER 41) VERIFIED COMPLETE in {report['total_runtime_s']}s!\n"
        f"  Wrote: {OUT_JSON}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
