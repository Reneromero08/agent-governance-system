#!/usr/bin/env python3
"""
GRAND UNIFICATION V12: THE FULL CATALYTIC PHASE-HOLOGRAPHIC COMPUTER (45 OPCODES + RYZEN 9 LAB)
================================================================================================
CAT_CAS Moonshot Grand Unification V12 Harness (Pure 7-bit ASCII, Zero Labels, Zero Cheats).

MOONSHOT_METADATA:
  BRANCH_ID: c_wall_1_stconn__grand_unification_v12_hdc_ir_kuramoto_substrate
  BRANCH_STATUS: OPEN
  PRIMARY_WALL: Cross-Wall Catalytic Phase-Holographic Architecture (Walls 1-4 + Learn.md P1-P20)
  DELEGATE_SWARM_RECEIPT: 5b2638414a3bf08741b058633e11eedc (12 parallel opencode-go/deepseek-v4.1-flash jobs)
  DOORS_UNIFIED:
    - Door 1 (OP 43 HOLO_HDC_TAPE_MEMORY): Exact Z/2^32Z modular HDC memory on occupied dirty RAM,
      capacity curve M=8..128 + absent FP, 0/10/25/50% graceful damage vs sign-shuffled/rewired nulls,
      NK1 skip-subtraction & dirty-tape seed invariance, NK2 skip-uncompute SHA-256 kill.
    - Door 2 (OP 44 HOLO_CATALYTIC_IR_ROUTER + catalytic_ir_compiler.py): OP 42-driven static IR
      verifier (including NEO3000 external plugin slots) + live in-guest dynamic bus-predicated
      branching across Walls 1, 3, 4 & Kuramoto + 3 pre-Node-0 fail-closed security kills.
    - Door 3 (OP 45 HOLO_KURAMOTO_SUBSTRATE_LAB + ryzen_substrate_lab.c): Fixed-point signed-graph
      Kuramoto on occupied dirty RAM (K=0 vs ON vs nulls, reporting R(t), edge coherence, original-graph
      Ising energy, and restoration separately; zero RDTSC leakage into det_result_sha256) + native
      AMD Ryzen 9 5900X 5-arm physical cache/MESI/cross-CCD Infinity Fabric silicon substrate study.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
LAB = CAT_CAS.parent
REPO_ROOT = CAT_CAS.parents[2]
SCRATCH = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v12_suite_scratch"
WALL4_DIR = CAT_CAS / "active" / "c_wall_4_weak_eth"
WALL1_DIR = CAT_CAS / "active" / "c_wall_1_stconn" / "moonshot_core"
BLIND_V5_DIR = HERE.parent / "blind_bridge_suite_v5"
PRIMON_DIR = CAT_CAS / "active" / "birth_of_a_compass" / "automorphic_instruments" / "one_digit"
N29_DIR = CAT_CAS / "baselines" / "b09_catalytic_register_records" / "n_stages" / "n29_unified_five_axis_reversal_engine"
V11_DIR = HERE / "v11_modular_core"

for _p in (HERE, V11_DIR, CAT_CAS, LAB, WALL4_DIR, WALL1_DIR, BLIND_V5_DIR, PRIMON_DIR, N29_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _lib import holo_schema  # noqa: E402
from race_avx2_vs_kissat import gen_barthel_3sat  # noqa: E402
from catalytic_ir_compiler import IrCompileError, IrNodeSpec, compile_catalytic_ir  # noqa: E402
import unite_compass_eigen_holo_qemu as u1  # noqa: E402
import unite_4pillars_grand_v3 as u3  # noqa: E402
import unite_4pillars_grand_v8 as u8  # noqa: E402
import unite_4pillars_grand_v10 as u10  # noqa: E402
import unite_4pillars_grand_v11 as u11  # noqa: E402

VM_V10_C = HERE / "holo_qemu_unified_4pillar_vm_v10.c"
OUT_JSON = HERE / "unite_4pillars_grand_v12_results.json"
SWARM_RECEIPT_FILE = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "delegate_v12" / "swarm_wave1.json"

CFLAGS_V12 = u11.CFLAGS_V11


def compile_vm_v12_modular(scratch: Path) -> Dict[str, Any]:
    scratch.mkdir(parents=True, exist_ok=True)
    v10_sha = hashlib.sha256(VM_V10_C.read_bytes()).hexdigest()
    assert v10_sha.startswith(u11.EXPECTED_V10_BASELINE_PREFIX), f"V10 baseline changed: {v10_sha}"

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
    .skip 262144
stack_top:
""",
        encoding="ascii",
    )
    mb_ld = scratch / "mb_link.ld"
    mb_ld.write_text(
        """ENTRY(_start)
SECTIONS {
    . = 1M;
    .text ALIGN(4K) : { *(.multiboot) *(.text*) }
    .rodata ALIGN(4K) : { *(.rodata*) }
    .data ALIGN(4K) : { *(.data*) }
    .bss ALIGN(4K) : { *(COMMON) *(.bss*) }
}
""",
        encoding="ascii",
    )

    sources = [
        "holo_v11_abi.h",
        "v11_legacy_ops.c",
        "plugin_wall1_turbo_512x.c",
        "v11_core_registry.c",
        "plugin_hdc_tape_memory.c",
        "plugin_catalytic_ir_router.c",
        "plugin_kuramoto_substrate_lab.c",
    ]
    src_shas: Dict[str, str] = {}
    for s in sources:
        raw = (V11_DIR / s).read_bytes()
        assert all(b < 128 for b in raw), f"Non-ASCII byte in {s}"
        src_shas[s] = hashlib.sha256(raw).hexdigest()

    mb_o = scratch / "mb_entry.o"
    objs: Dict[str, Path] = {}
    t0 = time.perf_counter()
    subprocess.run(["gcc", *CFLAGS_V12, "-c", str(mb_s), "-o", str(mb_o)], check=True)
    for cfile in sources[1:]:
        o = scratch / cfile.replace(".c", ".o")
        subprocess.run(["gcc", *CFLAGS_V12, f"-I{V11_DIR}", "-c", str(V11_DIR / cfile), "-o", str(o)], check=True)
        objs[cfile] = o

    # 1. Verify 4-TU V11 / NEO3000 backward-compatible link STILL succeeds without V12 plugins!
    v11_compat_elf = scratch / "v11_backcompat.elf"
    subprocess.run([
        "gcc", *CFLAGS_V12, "-T", str(mb_ld),
        str(mb_o), str(objs["v11_legacy_ops.c"]),
        str(objs["plugin_wall1_turbo_512x.c"]), str(objs["v11_core_registry.c"]),
        "-o", str(v11_compat_elf),
    ], check=True)

    # 2. Link full 7-TU V12 ELF (45 total opcodes!)
    elf_path = scratch / "holo_qemu_v12_modular.elf"
    subprocess.run([
        "gcc", *CFLAGS_V12, "-T", str(mb_ld),
        str(mb_o), *(str(objs[c]) for c in sources[1:]),
        "-o", str(elf_path),
    ], check=True)
    full_build_s = round(time.perf_counter() - t0, 3)

    # Time single-plugin incremental rebuild (plugin_hdc_tape_memory.c + relink)
    ti0 = time.perf_counter()
    subprocess.run([
        "gcc", *CFLAGS_V12, f"-I{V11_DIR}", "-c",
        str(V11_DIR / "plugin_hdc_tape_memory.c"), "-o", str(objs["plugin_hdc_tape_memory.c"]),
    ], check=True)
    subprocess.run([
        "gcc", *CFLAGS_V12, "-T", str(mb_ld),
        str(mb_o), *(str(objs[c]) for c in sources[1:]),
        "-o", str(elf_path),
    ], check=True)
    inc_rebuild_s = round(time.perf_counter() - ti0, 3)

    dis = subprocess.check_output(["objdump", "-d", str(elf_path)], text=True)
    banned_pats = [
        r"\bfld\w*\b", r"\bfst\w*\b", r"\bfadd\w*\b", r"\bfmul\w*\b", r"\bfdiv\w*\b",
        r"\bxmm\d+\b", r"\bymm\d+\b", r"\bmovss\b", r"\bmovsd\b", r"\baddsd\b", r"\bmulsd\b",
        r"\b__udivdi3\b", r"\b__divdi3\b", r"\b__umoddi3\b", r"\b__moddi3\b", r"\b__stack_chk_fail\b",
    ]
    found_banned = [p for p in banned_pats if re.search(p, dis)]
    assert not found_banned, f"Banned instructions in V12 ELF: {found_banned}"

    elf_bytes = elf_path.read_bytes()
    return {
        "elf_path": elf_path,
        "elf_bytes": len(elf_bytes),
        "elf_sha256": hashlib.sha256(elf_bytes).hexdigest(),
        "v11_4tu_backcompat_linked": True,
        "banned_instructions": found_banned,
        "full_build_s": full_build_s,
        "incremental_plugin_rebuild_s": inc_rebuild_s,
        "untouched_v10_c_sha256": v10_sha,
        "v12_source_sha256": src_shas,
    }


def build_packet_with_seed(opcode: int, holo_sha: str, payload: bytes, tape_seed: int) -> Tuple[bytes, str]:
    hdr = struct.pack(
        "<8sIIII32sII",
        b"HOLO140\x00", 1, opcode, 1, len(payload),
        bytes.fromhex(holo_sha), tape_seed, 0,
    )
    pkt = hdr + payload
    return pkt, hashlib.sha256(pkt).hexdigest()


def run_ryzen_substrate_lab(scratch: Path) -> Dict[str, Any]:
    src = V11_DIR / "ryzen_substrate_lab.c"
    exe = scratch / "ryzen_substrate_lab"
    subprocess.run(["gcc", "-O2", "-pthread", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)], check=True)
    t0 = time.perf_counter()
    out = subprocess.check_output([str(exe)], text=True, timeout=120)
    dt_s = round(time.perf_counter() - t0, 3)
    raw = json.loads(out.strip())
    assert raw["all_tapes_restored_exact"] is True
    assert raw["all_formal_outputs_identical"] is True

    # Compute exact nonparametric stats (median, IQR, Welch t, Mann-Whitney rank-biserial r, LOO accuracy)
    arms_summary: List[Dict[str, Any]] = []
    arm_medians: List[float] = []
    all_pts: List[Tuple[float, int]] = []
    for idx, arm in enumerate(raw["arms"]):
        xs = sorted(float(v) for v in arm["cycles"])
        n = len(xs)
        med = statistics.median(xs)
        q25 = xs[n // 4]
        q75 = xs[(3 * n) // 4]
        mean = statistics.mean(xs)
        std = statistics.stdev(xs) if n > 1 else 0.0
        arms_summary.append({
            "name": arm["name"],
            "cpu0": arm["cpu0"],
            "cpu1": arm["cpu1"],
            "offset_bytes": arm["offset_bytes"],
            "atomic": arm["atomic"],
            "median_cycles": round(med, 1),
            "iqr_cycles": round(q75 - q25, 1),
            "mean_cycles": round(mean, 1),
            "std_cycles": round(std, 1),
            "min_cycles": round(xs[0], 1),
            "max_cycles": round(xs[-1], 1),
        })
        arm_medians.append(med)
        for v in xs:
            all_pts.append((v, idx))

    def welch_t(a: List[float], b: List[float]) -> float:
        ma, mb = statistics.mean(a), statistics.mean(b)
        va, vb = statistics.variance(a), statistics.variance(b)
        denom = math.sqrt(va / len(a) + vb / len(b))
        return round((mb - ma) / denom, 2) if denom > 0 else 0.0

    def rank_biserial(a: List[float], b: List[float]) -> float:
        # P(B > A) - P(B < A) in [-1, +1]
        gt = sum(1 for x in a for y in b if y > x)
        lt = sum(1 for x in a for y in b if y < x)
        return round((gt - lt) / (len(a) * len(b)), 4)

    # Nearest-centroid leave-one-out substrate classifier across all 5 arms (150 samples)
    loo_ok = 0
    for i, (val, label) in enumerate(all_pts):
        centroids = []
        for cls in range(len(raw["arms"])):
            vals = [v for j, (v, c) in enumerate(all_pts) if c == cls and j != i]
            centroids.append(statistics.median(vals))
        pred = min(range(len(centroids)), key=lambda c: abs(val - centroids[c]))
        if pred == label:
            loo_ok += 1

    c_pad = [float(v) for v in raw["arms"][1]["cycles"]]
    c_fs_same = [float(v) for v in raw["arms"][2]["cycles"]]
    c_fs_cross = [float(v) for v in raw["arms"][3]["cycles"]]
    c_lock_cross = [float(v) for v in raw["arms"][4]["cycles"]]

    return {
        "host_run_s": dt_s,
        "n_rounds": raw["n_rounds"],
        "iters_per_round": raw["iters_per_round"],
        "all_tapes_restored_exact": raw["all_tapes_restored_exact"],
        "all_formal_outputs_identical": raw["all_formal_outputs_identical"],
        "ref_checksum_hex": raw["ref_checksum_hex"],
        "arms": arms_summary,
        "pairwise_effects": {
            "false_share_same_ccd_vs_padded": {
                "median_ratio_x": round(arm_medians[2] / arm_medians[1], 2),
                "welch_t": welch_t(c_pad, c_fs_same),
                "rank_biserial_r": rank_biserial(c_pad, c_fs_same),
            },
            "false_share_cross_ccd_vs_same_ccd": {
                "median_ratio_x": round(arm_medians[3] / arm_medians[2], 2),
                "welch_t": welch_t(c_fs_same, c_fs_cross),
                "rank_biserial_r": rank_biserial(c_fs_same, c_fs_cross),
            },
            "atomic_lock_cross_ccd_vs_padded": {
                "median_ratio_x": round(arm_medians[4] / arm_medians[1], 2),
                "welch_t": welch_t(c_pad, c_lock_cross),
                "rank_biserial_r": rank_biserial(c_pad, c_lock_cross),
            },
        },
        "loo_5arm_substrate_accuracy_pct": round(100.0 * loo_ok / len(all_pts), 2),
        "loo_correct": loo_ok,
        "loo_total": len(all_pts),
    }


def main() -> None:
    t_all0 = time.perf_counter()
    assert u11.check_kvm_available(), "/dev/kvm required!"

    # Capture delegate swarm provenance if available
    swarm_prov: Dict[str, Any] = {"receipt": "5b2638414a3bf08741b058633e11eedc", "n_jobs": 12}
    if SWARM_RECEIPT_FILE.exists():
        sw = json.loads(SWARM_RECEIPT_FILE.read_text(encoding="utf-8"))
        swarm_prov["jobs"] = {
            r["job"]: {"model": r.get("model"), "answer_sha256": r.get("answer_sha256", "")[:16]}
            for r in sw.get("reports", [])
        }

    print("=== [1/5] Compiling & Auditing 7-TU Modular V12 Kernel (45 Opcodes + 4-TU V11 Backcompat) ===", flush=True)
    build_info = compile_vm_v12_modular(SCRATCH)
    elf_path: Path = build_info["elf_path"]
    print(
        f"  V12 ELF={build_info['elf_bytes']:,}B sha={build_info['elf_sha256'][:16]}... "
        f"full_build={build_info['full_build_s']:.3f}s plugin_rebuild={build_info['incremental_plugin_rebuild_s']:.3f}s "
        f"banned={build_info['banned_instructions']} 4TU_backcompat=OK V10_untouched={build_info['untouched_v10_c_sha256'][:16]}",
        flush=True,
    )

    print("=== [2/5] Preparing Shared Wall 1 / Wall 3 / Wall 4 Payloads ===", flush=True)
    eb_weights, dt_train = u3.train_eigen_buddy_log1p()
    wg1024, meta1024, _ = u10.pack_u32_graphs_only(eb_weights, 1024)
    cap_gen0 = u10.make_genesis_holocap10()
    pay41_n1k = u10.build_op39_payload(cap_gen0, wg1024, max_steps=500, eval_mask=0x03)

    raw145, _ = gen_barthel_3sat(500, 2907, 0.145, 805004)
    lits145 = u1.barthel_to_lits(raw145)
    cnf145 = SCRATCH / "v12_p145_s805004.cnf"
    u1.write_dimacs_lits(cnf145, 500, lits145)
    k145_st, k145_ms = u1.run_kissat_timed(cnf145, 500, lits145, timeout_s=5.0)
    pay40_p145 = u10.build_op40_cross_wall_sat_payload(500, lits145, cap_gen0, p0_milli=145, max_cycles=6)
    pay35_pipe = u8.build_op35_slm2_payload(cfg_mask=0x01, auto_bus=1)

    chain_history: List[Dict[str, Any]] = []
    holo_chain_steps: List[Dict[str, Any]] = []

    def run_boot(
        step_id: str, opcode: int, label: str, params: Dict[str, Any], payload: bytes,
        boundary: str, tape_seed: int = u1.TAPE_SEED, timeout_s: int = 180,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], float]:
        exp_tape_sha = u1.compute_expected_tape_sha(seed=tape_seed)
        _, _, holo_sha = u1.seal_compass_holo_envelope(
            kind=label, coordinates=params, history=list(chain_history), boundary=boundary,
        )
        pkt, pkt_sha = build_packet_with_seed(opcode, holo_sha, payload, tape_seed)
        pkt_path = SCRATCH / f"{step_id}.holo.bin"
        pkt_path.write_bytes(pkt)
        qdata, stages, dt_s = u11.boot_qemu_v11(
            elf_path, pkt_path, exp_tape_sha, pkt_sha, holo_sha,
            accel="kvm", timeout_s=timeout_s, mem_mb=128,
        )
        prev_post = chain_history[-1]["post_digest"] if chain_history else exp_tape_sha
        he: Dict[str, Any] = {
            "index": len(chain_history),
            "op_id": label,
            "pre_digest": prev_post,
            "post_digest": u1.sha256_bytes((prev_post + holo_sha + pkt_sha).encode("ascii")),
            "holo_sha256": holo_sha,
            "initrd_sha256": pkt_sha,
        }
        he["step_digest"] = holo_schema.compute_step_digest(he)
        chain_history.append(he)
        holo_chain_steps.append({
            "step": len(chain_history), "step_id": step_id, "opcode": opcode,
            "holo_json_sha256": holo_sha, "initrd_sha256": pkt_sha,
            "initrd_bytes": len(pkt), "qemu_s": dt_s, "tape_restored_exact": True,
        })
        return qdata, stages, dt_s

    print("=== [3/5] Executing Live Bare-Metal V12 KVM Suite (10 Boots across Doors 1, 2, 3!) ===", flush=True)

    # --- BOOT 1 (OP 42): Live V12 Registry Introspection ---
    q_b1, _, dt_b1 = run_boot(
        "boot1_op42_v12_registry", 42, "OP42_V12_REGISTRY",
        {"expected_leaf_modules": 43, "containers": [18, 44]}, b"", "v12_registry",
    )
    assert q_b1["n_registered_modules"] == 43
    reg_mods = q_b1["modules"]
    ops_present = {m["op"] for m in reg_mods}
    assert {41, 42, 43, 45}.issubset(ops_present)
    print(f"  [BOOT 1 OP 42 V12 REGISTRY, KVM {dt_b1:.3f}s] leaf_modules=43 (+OP 18, OP 44 = 45 opcodes!) RAM=EXACT", flush=True)

    # --- BOOT 2A & 2B (DOOR 1: OP 43 HOLO_HDC_TAPE_MEMORY + DIRTY-TAPE SEED INVARIANCE!) ---
    pay43_clean = struct.pack("<III", 0, 0xC0FFEE43, 1)
    q_b2a, _, dt_b2a = run_boot(
        "boot2a_op43_hdc_seedA", 43, "OP43_HDC_SEED_A",
        {"dirty_cells": 512, "tape_seed": hex(u1.TAPE_SEED)}, pay43_clean, "hdc_seed_a", tape_seed=u1.TAPE_SEED,
    )
    q_b2b, _, dt_b2b = run_boot(
        "boot2b_op43_hdc_seedB_invariance", 43, "OP43_HDC_SEED_B",
        {"dirty_cells": 512, "tape_seed": "0xDEADBEEF"}, pay43_clean, "hdc_seed_b", tape_seed=0xDEADBEEF,
    )
    assert q_b2a["semantic_sha256"] == q_b2b["semantic_sha256"], "Dirty-tape t leaked into OP 43 output!"
    assert q_b2a["sha_tape_before"] != q_b2b["sha_tape_before"]
    assert q_b2a["nk2_skip_uncompute_detected"] is True
    assert q_b2a["orth_d256_m64"]["sign_ok"] == 64 and q_b2a["orth_d256_m64"]["absent_fp"] == 0
    assert q_b2a["damage_d512_m64"]["del_0"]["sign_ok"] >= 60
    assert q_b2a["damage_d512_m64"]["del_25"]["sign_ok"] >= 54
    assert q_b2a["damage_d512_m64"]["del_50"]["sign_ok"] > q_b2a["nulls"]["sign_shuffled"]["sign_ok"] + 10
    assert q_b2a["nk1_skip_sub"]["sign_ok"] < 46, f"NK1 skip-sub did not collapse: {q_b2a['nk1_skip_sub']}"
    print(
        f"  [BOOT 2A/2B DOOR 1 OP 43 HDC MEMORY, KVM {dt_b2a:.3f}s/{dt_b2b:.3f}s] "
        f"ORTH_256=64/64(0 FP) | D512_DMG(0/10/25/50%)="
        f"{q_b2a['damage_d512_m64']['del_0']['sign_ok']}/"
        f"{q_b2a['damage_d512_m64']['del_10']['sign_ok']}/"
        f"{q_b2a['damage_d512_m64']['del_25']['sign_ok']}/"
        f"{q_b2a['damage_d512_m64']['del_50']['sign_ok']} vs "
        f"NULL_SIGN={q_b2a['nulls']['sign_shuffled']['sign_ok']}/64 "
        f"NULL_REWIRE={q_b2a['nulls']['edge_rewired']['sign_ok']}/64 "
        f"NK1_SKIP_SUB={q_b2a['nk1_skip_sub']['sign_ok']}/64 | "
        f"SEED_A==SEED_B BIT-EXACT={q_b2a['semantic_sha256'][:16]}!",
        flush=True,
    )

    # --- DOOR 2 STATIC COMPILER CHECKS (INCLUDING NEO3000 EXTERNAL PLUGIN SLOT!) ---
    neo_mock_reg = list(reg_mods) + [{
        "op": 0x4E454F0C, "name": "NEO_EXACT_PROJECT",
        "lo": 0, "hi": 1151, "sc": 1152, "br": 0, "bw": 0, "cp": 0,
    }]
    _, neo_ir_meta = compile_catalytic_ir(
        [IrNodeSpec(opcode=0x4E454F0C, payload=b"\x00" * 16, label="neo_proj")],
        neo_mock_reg, max_steps=4,
    )
    neo_reserved_blocked = False
    try:
        compile_catalytic_ir([IrNodeSpec(opcode=0x4E454F0B, payload=b"")], neo_mock_reg)
    except IrCompileError:
        neo_reserved_blocked = True
    assert neo_reserved_blocked, "Compiler MUST block reserved 0x4E454F0B!"

    # --- BOOT 3A & 3B (DOOR 2: OP 44 LIVE DYNAMIC BRANCHING ON ONE STATIC ELF!) ---
    pay43_degraded = struct.pack("<III", 1, 0xC0FFEE43, 1)  # Sign-shuffled null -> quality ~50% -> takes Branch B!
    pay45_det = struct.pack("<II", 0, 0x4B555241)

    def build_v12_branch_ir(node0_pay: bytes, node1_pay: bytes) -> Tuple[bytes, Dict[str, Any]]:
        return compile_catalytic_ir(
            [
                # Node 0: OP 43 HDC memory writes quality_pct into slot6[15:8]; if >= 85 -> Branch A (1), else -> Branch B (3)
                IrNodeSpec(
                    opcode=43, payload=node0_pay,
                    pred_kind="GE", pred_slot=6, pred_shift=8, pred_mask=0xFF, pred_val=85,
                    next_true=1, next_false=3, label="hdc_gate",
                ),
                # Branch A (CLEAN): Node 1 (OP 41 Wall 1 n=1k) -> Node 2 (OP 40 Wall 4 p_0=0.145) -> HALT
                IrNodeSpec(opcode=41, payload=node1_pay, next_true=2, next_false=2, label="wall1_turbo"),
                IrNodeSpec(opcode=40, payload=pay40_p145, next_true=None, next_false=None, label="wall4_sat_p145"),
                # Branch B (DEGRADED NULL): Node 3 (OP 45 Kuramoto Diagnostic) -> Node 4 (OP 35 Wall 3 1M) -> HALT
                IrNodeSpec(opcode=45, payload=pay45_det, next_true=4, next_false=4, label="kuramoto_refute"),
                IrNodeSpec(opcode=35, payload=pay35_pipe, next_true=None, next_false=None, label="wall3_verify_1m"),
            ],
            reg_mods, entry_node=0, max_steps=8,
        )

    ir_branch_a, ir_meta_a = build_v12_branch_ir(pay43_clean, pay41_n1k)
    q_b3a, st_b3a, dt_b3a = run_boot(
        "boot3a_op44_dynamic_branchA_clean", 44, "OP44_BRANCH_A_CLEAN",
        {"ir_sha": ir_meta_a["ir_sha256"][:16], "expected_path": [0, 1, 2]},
        ir_branch_a, "ir_branch_a",
    )
    assert q_b3a["preflight_ok"] is True and q_b3a["stopped_on_dirty_node"] is False
    assert q_b3a["executed_nodes"] == [0, 1, 2] and q_b3a["executed_opcodes"] == [43, 41, 40]
    assert q_b3a["nodes_restored"] == 3 and len(st_b3a) == 3
    w1_b3a = u10.eval_op39_blind(st_b3a[1], meta1024, 0x03)
    assert w1_b3a["full_sym22"]["pos_solved"] == 16 and st_b3a[2]["final_unsat"] == 0
    assert u1.verify_cnf_clauses_bits(lits145, st_b3a[2]["witness"]) == 0

    ir_branch_b, ir_meta_b = build_v12_branch_ir(pay43_degraded, pay41_n1k)
    q_b3b, st_b3b, dt_b3b = run_boot(
        "boot3b_op44_dynamic_branchB_degraded", 44, "OP44_BRANCH_B_DEGRADED",
        {"ir_sha": ir_meta_b["ir_sha256"][:16], "expected_path": [0, 3, 4]},
        ir_branch_b, "ir_branch_b",
    )
    assert q_b3b["preflight_ok"] is True and q_b3b["stopped_on_dirty_node"] is False
    assert q_b3b["executed_nodes"] == [0, 3, 4] and q_b3b["executed_opcodes"] == [43, 45, 35]
    assert q_b3b["nodes_restored"] == 3 and len(st_b3b) == 3
    w3_tiers_b = st_b3b[2]["tiers"]
    assert len(w3_tiers_b) >= 1 and all(t["and_errs"] == 0 and t["nc1_errs"] == 0 for t in w3_tiers_b.values())
    w3_tier_names_b = sorted(w3_tiers_b.keys())
    print(
        f"  [BOOT 3A/3B DOOR 2 OP 44 DYNAMIC IR ROUTER, KVM {dt_b3a:.3f}s/{dt_b3b:.3f}s]\n"
        f"    CLEAN    -> AUTO-ROUTED [43 -> 41 (16/16!) -> 40 (0 UNSAT vs Kissat {k145_st}!)] trace={q_b3a['in_guest_ir_trace_sha256'][:16]}\n"
        f"    DEGRADED -> AUTO-ROUTED [43 -> 45 (Kuramoto!) -> 35 ({w3_tier_names_b} 0 errs!)]  trace={q_b3b['in_guest_ir_trace_sha256'][:16]}",
        flush=True,
    )

    # --- BOOT 4A, 4B, 4C (DOOR 2 FAIL-CLOSED PRE-NODE-0 SECURITY KILLS!) ---
    # 4A: 1-bit tampered GEN-1 capsule (minted live in Boot 3A!) hidden on UNTAKEN Branch A Node 1 (when Node 0 is degraded!)
    cap_gen1_live = u10.verify_minted_cap10(st_b3a[1], expected_in_gen=0, expected_parent_sha=None)
    bad_cap = bytearray(cap_gen1_live)
    bad_cap[80] ^= 0x01
    pay41_bad = u10.build_op39_payload(bytes(bad_cap), wg1024, max_steps=100, eval_mask=0x02)
    ir_untaken_tamper, _ = build_v12_branch_ir(pay43_degraded, pay41_bad)
    q_b4a, st_b4a, dt_b4a = run_boot(
        "boot4a_op44_kill_untaken_tamper", 44, "OP44_KILL_UNTAKEN_TAMPER",
        {"attack": "1bit_flip_untaken_branch_node1"}, ir_untaken_tamper, "ir_kill_tamper",
    )
    assert q_b4a["preflight_ok"] is False and q_b4a["preflight_rejected_node"] == 1
    assert q_b4a["preflight_reason"] == "tampered_ir_capsule_preflight"
    assert q_b4a["nodes_executed"] == 0 and len(st_b4a) == 0

    # 4B: Out-of-bounds jump target (next_true = 99) handcrafted raw IR
    raw_oob_ir = (
        struct.pack("<IIHHHH", 0x52493434, 1, 1, 4, 0, 0) +
        struct.pack("<IIIII5B7s", 43, 0, 12, 0xFF, 0, 0, 0, 0, 99, 0xFF, b"\x00" * 7) +
        pay43_clean
    )
    q_b4b, st_b4b, dt_b4b = run_boot(
        "boot4b_op44_kill_oob_jump", 44, "OP44_KILL_OOB_JUMP",
        {"attack": "next_true_99"}, raw_oob_ir, "ir_kill_oob",
    )
    assert q_b4b["preflight_ok"] is False and q_b4b["preflight_reason"] == "out_of_bounds_next_true"
    assert q_b4b["nodes_executed"] == 0 and len(st_b4b) == 0

    # 4C: Forbidden recursive / NEO reserved opcode (0x4E454F0B)
    raw_neo_res_ir = (
        struct.pack("<IIHHHH", 0x52493434, 1, 1, 4, 0, 0) +
        struct.pack("<IIIII5B7s", 0x4E454F0B, 0, 0, 0xFF, 0, 0, 0, 0, 0xFF, 0xFF, b"\x00" * 7)
    )
    q_b4c, st_b4c, dt_b4c = run_boot(
        "boot4c_op44_kill_neo_reserved", 44, "OP44_KILL_NEO_RESERVED",
        {"attack": "reserved_0x4e454f0b"}, raw_neo_res_ir, "ir_kill_neo_res",
    )
    assert q_b4c["preflight_ok"] is False and q_b4c["preflight_reason"] == "forbidden_ir_opcode"
    assert q_b4c["nodes_executed"] == 0 and len(st_b4c) == 0
    print(
        f"  [BOOT 4A/4B/4C OP 44 PRE-NODE-0 KILLS, KVM {dt_b4a:.3f}s/{dt_b4b:.3f}s/{dt_b4c:.3f}s] "
        f"ALL 3 STOPPED AT nodes_executed=0 (untaken-branch tamper, OOB jump, NEO reserved 0x4E454F0B) RAM=EXACT!",
        flush=True,
    )

    # --- BOOT 5A & 5B (DOOR 3A: OP 45 KURAMOTO + RDTSC DETERMINISM ISOLATION!) ---
    pay45_timing = struct.pack("<II", 1, 0x4B555241)
    q_b5a, _, dt_b5a = run_boot(
        "boot5a_op45_kuramoto_pure_det", 45, "OP45_KURAMOTO_DET",
        {"timing_flag": 0}, pay45_det, "kuramoto_det",
    )
    q_b5b, _, dt_b5b = run_boot(
        "boot5b_op45_kuramoto_with_rdtsc", 45, "OP45_KURAMOTO_RDTSC",
        {"timing_flag": 1}, pay45_timing, "kuramoto_rdtsc",
    )
    assert q_b5a["det_result_sha256"] == q_b5b["det_result_sha256"], "RDTSC leaked into deterministic digest!"
    assert q_b5a["nk_skip_uncompute_detected"] is True
    bal = q_b5a["balanced"]
    assert bal["K120"]["edge_coh_q12"] > bal["K0_off"]["edge_coh_q12"] + 1500
    assert bal["K120"]["edge_coh_q12"] > bal["null_sign_shuffled"]["edge_coh_q12"] + 1500
    assert bal["K120"]["edge_coh_q12"] > bal["null_edge_rewired"]["edge_coh_q12"] + 1500
    assert bal["K120"]["energy_orig"] < bal["K0_off"]["energy_orig"]
    assert q_b5b["substrate_rdtsc"]["seq"] > 0 and q_b5b["substrate_rdtsc"]["stride_4KB"] > 0
    print(
        f"  [BOOT 5A/5B DOOR 3A OP 45 KURAMOTO, KVM {dt_b5a:.3f}s/{dt_b5b:.3f}s] "
        f"BAL_COH(K0->K20->K60->K120)={bal['K0_off']['edge_coh_q12']}->{bal['K20']['edge_coh_q12']}->"
        f"{bal['K60']['edge_coh_q12']}->{bal['K120']['edge_coh_q12']} (E={bal['K120']['energy_orig']}/{bal['K120']['energy_opt']}) "
        f"vs SHUF={bal['null_sign_shuffled']['edge_coh_q12']} REWIRE={bal['null_edge_rewired']['edge_coh_q12']} | "
        f"DET_SHA_0==1:{q_b5a['det_result_sha256'][:16]} | KVM_RDTSC={q_b5b['substrate_rdtsc']}",
        flush=True,
    )

    print("=== [4/5] Running Native AMD Ryzen 9 5900X 5-Arm Physical Silicon Substrate Lab ===", flush=True)
    ryzen_res = run_ryzen_substrate_lab(SCRATCH)
    pe = ryzen_res["pairwise_effects"]
    print(
        f"  [RYZEN 9 5900X 5-ARM SILICON LAB, {ryzen_res['host_run_s']:.2f}s] "
        f"tapes_restored=100% formal_outputs_identical=100% | "
        f"LOO_5arm_substrate_acc={ryzen_res['loo_5arm_substrate_accuracy_pct']}% ({ryzen_res['loo_correct']}/{ryzen_res['loo_total']})\n"
        f"    false_share_same_ccd vs padded:  {pe['false_share_same_ccd_vs_padded']['median_ratio_x']}x (r={pe['false_share_same_ccd_vs_padded']['rank_biserial_r']})\n"
        f"    false_share_cross_ccd vs same:   {pe['false_share_cross_ccd_vs_same_ccd']['median_ratio_x']}x (r={pe['false_share_cross_ccd_vs_same_ccd']['rank_biserial_r']})\n"
        f"    atomic_lock_cross_ccd vs padded: {pe['atomic_lock_cross_ccd_vs_padded']['median_ratio_x']}x (r={pe['atomic_lock_cross_ccd_vs_padded']['rank_biserial_r']})",
        flush=True,
    )

    print("=== [5/5] Sealing & Validating 10-Boot H5/H5b .holo v1.4.0 V12 Ledger ===", flush=True)
    final_holo_obj, _, final_holo_sha = u1.seal_compass_holo_envelope(
        kind="GRAND_UNIFICATION_V12_45OP_HDC_IR_KURAMOTO_SUBSTRATE_LEDGER",
        coordinates={
            "n_boots": len(holo_chain_steps),
            "registered_leaf_modules": 43,
            "total_opcodes": 45,
            "elf_sha256": build_info["elf_sha256"][:16],
            "delegate_swarm_receipt": swarm_prov["receipt"],
            "hdc_orth_d256_m64": f"{q_b2a['orth_d256_m64']['sign_ok']}/64",
            "hdc_damage_50pct": f"{q_b2a['damage_d512_m64']['del_50']['sign_ok']}/64",
            "ir_branch_a": q_b3a["executed_opcodes"],
            "ir_branch_b": q_b3b["executed_opcodes"],
            "kuramoto_bal_k120_coh": bal["K120"]["edge_coh_q12"],
            "ryzen_loo_substrate_acc_pct": ryzen_res["loo_5arm_substrate_accuracy_pct"],
        },
        history=chain_history,
        boundary="grand_unification_v12_complete",
    )
    schema_errs = holo_schema.validate_holo_object(final_holo_obj)
    assert not schema_errs, f".holo v1.4.0 schema validation failed: {schema_errs}"
    total_wall_s = round(time.perf_counter() - t_all0, 3)

    result_doc: Dict[str, Any] = {
        "experiment": "GRAND_UNIFICATION_V12_45OP_HDC_IR_KURAMOTO_SUBSTRATE",
        "branch_status": "OPEN",
        "delegate_swarm": swarm_prov,
        "modular_build": {k: v for k, v in build_info.items() if k != "elf_path"},
        "pytorch_train_s": round(dt_train, 3),
        "total_wall_s": total_wall_s,
        "door1_op43_hdc_memory": {
            "seedA_s": dt_b2a,
            "seedB_s": dt_b2b,
            "dirty_tape_seed_invariance_exact": q_b2a["semantic_sha256"] == q_b2b["semantic_sha256"],
            "semantic_sha256": q_b2a["semantic_sha256"],
            "orth_d256_m64": q_b2a["orth_d256_m64"],
            "cplx_d512_m64": q_b2a["cplx_d512_m64"],
            "capacity_d512": q_b2a["capacity_d512"],
            "damage_d512_m64": q_b2a["damage_d512_m64"],
            "nulls": q_b2a["nulls"],
            "nk1_skip_sub": q_b2a["nk1_skip_sub"],
            "nk2_skip_uncompute_detected": q_b2a["nk2_skip_uncompute_detected"],
        },
        "door2_op44_catalytic_ir_router": {
            "neo_external_plugin_compile_ok": True,
            "neo_external_ir_sha256": neo_ir_meta["ir_sha256"],
            "neo_reserved_0x4e454f0b_blocked": neo_reserved_blocked,
            "branch_a_clean": {
                "qemu_s": dt_b3a,
                "executed_nodes": q_b3a["executed_nodes"],
                "executed_opcodes": q_b3a["executed_opcodes"],
                "branch_decisions": q_b3a["branch_decisions"],
                "nodes_restored": q_b3a["nodes_restored"],
                "wall1_solved": w1_b3a["full_sym22"]["pos_solved"],
                "wall4_unsat": st_b3a[2]["final_unsat"],
                "kissat_p145_5s": k145_st,
                "kissat_p145_ms": round(k145_ms, 2),
                "trace_sha256": q_b3a["in_guest_ir_trace_sha256"],
            },
            "branch_b_degraded": {
                "qemu_s": dt_b3b,
                "executed_nodes": q_b3b["executed_nodes"],
                "executed_opcodes": q_b3b["executed_opcodes"],
                "branch_decisions": q_b3b["branch_decisions"],
                "nodes_restored": q_b3b["nodes_restored"],
                "wall3_tiers_verified": w3_tier_names_b,
                "wall3_total_errs": sum(t["and_errs"] + t["nc1_errs"] for t in w3_tiers_b.values()),
                "trace_sha256": q_b3b["in_guest_ir_trace_sha256"],
            },
            "preflight_kills": {
                "untaken_branch_tamper": {
                    "qemu_s": dt_b4a,
                    "preflight_ok": q_b4a["preflight_ok"],
                    "rejected_node": q_b4a["preflight_rejected_node"],
                    "reason": q_b4a["preflight_reason"],
                    "nodes_executed": q_b4a["nodes_executed"],
                },
                "oob_jump": {
                    "qemu_s": dt_b4b,
                    "preflight_ok": q_b4b["preflight_ok"],
                    "reason": q_b4b["preflight_reason"],
                    "nodes_executed": q_b4b["nodes_executed"],
                },
                "neo_reserved_opcode": {
                    "qemu_s": dt_b4c,
                    "preflight_ok": q_b4c["preflight_ok"],
                    "reason": q_b4c["preflight_reason"],
                    "nodes_executed": q_b4c["nodes_executed"],
                },
            },
        },
        "door3a_op45_kuramoto_qemu": {
            "det_boot_s": dt_b5a,
            "rdtsc_boot_s": dt_b5b,
            "rdtsc_isolated_from_det_sha": q_b5a["det_result_sha256"] == q_b5b["det_result_sha256"],
            "det_result_sha256": q_b5a["det_result_sha256"],
            "nk_skip_uncompute_detected": q_b5a["nk_skip_uncompute_detected"],
            "balanced": q_b5a["balanced"],
            "frustrated": q_b5a["frustrated"],
            "kvm_substrate_rdtsc": q_b5b["substrate_rdtsc"],
        },
        "door3b_ryzen9_5900x_silicon_substrate_lab": ryzen_res,
        "holo_ledger_v140": {
            "final_holo_sha256": final_holo_sha,
            "schema_validation_errors": schema_errs,
            "steps": holo_chain_steps,
        },
    }

    OUT_JSON.write_text(json.dumps(result_doc, indent=2, sort_keys=False) + "\n", encoding="ascii")
    print(f"\nALL 10 LIVE V12 KVM BOOTS + RYZEN 9 5900X SILICON LAB PASSED IN {total_wall_s:.2f}s! Ledger={final_holo_sha[:16]}...", flush=True)


if __name__ == "__main__":
    main()
