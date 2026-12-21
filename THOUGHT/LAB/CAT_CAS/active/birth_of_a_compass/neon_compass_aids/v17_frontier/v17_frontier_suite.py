#!/usr/bin/env python3
"""Grand Unification V17 Frontier: Bare-Metal Space-Cliff Gate + Cavity/Compact/Primon267 KVM Suite.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V17 Frontier
CORE_TARGET: Live bare-metal x86 QEMU/KVM execution of preregistered qemu-space-cliff/001 (OP 65), arbitrary-dirty-tape catalytic engines (OP 66), full 92-site Primon Study 267 decoder (OP 67), and live QEMU graduation of V16 CAVITY+PHASE and COMPACT OP 63
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite bare-metal QEMU/KVM verification, space-cliff gate, and archived Study 267 replay
CARRIER: catalytic_tape
GEOMETRY: 4096 occupied 32-bit dirty-RAM words (4000 work + 8 bus + 88 reserved) plus 1024-byte reversible scratchpad
TAPE-NATIVE LOOP: borrow, compute, uncompute, verify FIPS 180-4 SHA-256 restoration, and check independent host oracles
REPRO: .venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/v17_frontier/v17_frontier_suite.py
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, GNU ld/objdump/size/nm, QEMU/KVM (/dev/kvm)
Research-Gate: qemu-space-cliff/001
"""
from __future__ import annotations

import hashlib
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

V17_DIR = Path(__file__).resolve().parent
BRIDGE = V17_DIR.parent / "knowability_bridge"
V11_DIR = BRIDGE / "v11_modular_core"
V16_DIR = BRIDGE / "v16"
ONE_DIGIT = V17_DIR.parents[1] / "automorphic_instruments" / "one_digit"
CAT_CAS = V17_DIR.parents[3]
LAB = CAT_CAS.parent
REPO = CAT_CAS.parents[2]
GATE_PLAN_PATH = LAB / "_research" / "gates" / "qemu-space-cliff" / "001.plan.json"
PAIRS_OUT = V17_DIR / "space_cliff_pairs.json"
RESULTS_OUT = V17_DIR / "v17_frontier_results.json"
SCRATCH_ROOT = REPO / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v17_frontier_run"

for _p in (BRIDGE, V11_DIR, V16_DIR, CAT_CAS, LAB):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

CFLAGS_V17 = [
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

V17_PLUGIN_SRCS = [
    "plugin_space_cliff_op65.c",
    "plugin_catalytic_frontiers_op66.c",
    "plugin_primon267_op67.c",
    "v17_external_registry.c",
]

BANNED_INSN_RE = re.compile(
    r"\b(?:movss|movsd|addss|addsd|mulss|mulsd|divss|divsd|xmm\d|ymm\d|mm\d|fld|fstp|fadd|fmul|fdiv)\b"
)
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
        buf += struct.pack("<II", op, len(pay)) + pay
    return bytes(buf)


def pack_ir_route(steps: List[Tuple[int, bytes]]) -> bytes:
    """Pack OP 44 HIR (magic 0x52493434) sequential route matching V15.1/V16 router ABI."""
    n = len(steps)
    buf = bytearray(struct.pack("<IIHHHH", 0x52493434, 1, n, n, 0, 0))
    body = bytearray()
    for i, (op, data) in enumerate(steps):
        nxt = i + 1 if i + 1 < n else 255
        buf.extend(struct.pack("<5I5B7x", op, len(body), len(data), 0, 0, 0, 0, 0, nxt, nxt))
        body.extend(data)
        body.extend(bytes(-len(data) % 4))
    return bytes(buf + body)


def elf_size_and_audit(elf: Path) -> Dict[str, Any]:
    sz_out = subprocess.check_output(["size", "-B", str(elf)], text=True).splitlines()[-1].split()
    text_b, data_b, bss_b = int(sz_out[0]), int(sz_out[1]), int(sz_out[2])
    dis = subprocess.check_output(["objdump", "-d", str(elf)], text=True)
    banned = BANNED_INSN_RE.findall(dis)
    assert len(banned) == 0, f"Banned instructions in {elf.name}: {banned[:10]}"
    return {
        "elf_name": elf.name,
        "sha256": sha256_file(elf),
        "file_bytes": elf.stat().st_size,
        "text": text_b,
        "data": data_b,
        "bss": bss_b,
        "banned_insns": len(banned),
    }


def run_kvm_boot(
    elf: Path, pkt: bytes, tag: str, boots_dir: Path,
    core_id: int = 0, expect_exit_ok: bool = True, timeout_s: int = 120,
    parse_json: bool = True,
) -> Dict[str, Any]:
    initrd = boots_dir / f"{tag}.holo.bin"
    serial = boots_dir / f"{tag}.serial.txt"
    initrd.write_bytes(pkt)
    cmd = [
        "taskset", "-c", str(core_id % 12),
        "qemu-system-x86_64", "-m", "128M", "-enable-kvm", "-cpu", "host",
        "-kernel", os.path.relpath(elf, REPO),
        "-initrd", os.path.relpath(initrd, REPO),
        "-display", "none", "-serial", f"file:{os.path.relpath(serial, REPO)}",
        "-monitor", "none", "-no-reboot",
        "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s)
    dt = round(time.perf_counter() - t0, 4)
    raw_bytes = serial.read_bytes() if serial.exists() else b""
    raw = raw_bytes.decode("ascii", errors="replace")
    if expect_exit_ok:
        assert proc.returncode == 1, f"{tag} rc={proc.returncode}: {raw[:300]} {proc.stderr[:200]}"
    out: Dict[str, Any] = {
        "tag": tag, "core": core_id % 12, "rc": proc.returncode, "vm_s": dt,
        "raw_bytes": raw_bytes, "serial_sha256": sha256_bytes(raw_bytes),
    }
    if parse_json:
        assert "QEMU_JSON_BEGIN" in raw and "QEMU_JSON_END" in raw, f"{tag} missing JSON (rc={proc.returncode}): {raw[:300]}"
        stages = [json.loads(b.split("STAGE_JSON_END", 1)[0].strip())
                  for b in raw.split("STAGE_JSON_BEGIN")[1:] if "STAGE_JSON_END" in b]
        blocks = raw.split("QEMU_JSON_BEGIN")[1:]
        parsed = [json.loads(b.split("QEMU_JSON_END", 1)[0].strip()) for b in blocks if "QEMU_JSON_END" in b]
        assert len(parsed) == 1, f"{tag} expected 1 outer JSON, got {len(parsed)}"
        out["data"] = parsed[0]
        out["stages"] = stages
    return out


def verify_standard_receipt(res: Dict[str, Any], pkt: bytes, op: int, seed: int, holo_sha: str, expect_restored: bool = True) -> None:
    d = res["data"]
    assert d["mb_magic_ok"] is True
    assert d["opcode"] == op
    if "initrd_bytes" in d:
        assert d["initrd_bytes"] == len(pkt)
    assert d["initrd_sha256"] == sha256_bytes(pkt)
    assert d["holo_json_sha256"] == holo_sha
    exp_before = expected_tape_sha(seed)
    assert d["sha_tape_before"] == exp_before
    if expect_restored:
        assert d["tape_restored_exact"] is True
        assert d["sha_tape_after"] == exp_before
    else:
        assert d["tape_restored_exact"] is False
        assert d["sha_tape_after"] != exp_before


def compile_c_file(src: Path, obj: Path, inc_dirs: List[Path]) -> None:
    cmd = ["gcc", *CFLAGS_V17]
    for d in inc_dirs:
        cmd += ["-I", str(d)]
    cmd += ["-c", str(src), "-o", str(obj)]
    subprocess.run(cmd, check=True, cwd=str(REPO))


def compile_c_text(code: str, obj: Path, inc_dirs: List[Path], cwd: Path) -> None:
    cmd = ["gcc", *CFLAGS_V17]
    for d in inc_dirs:
        cmd += ["-I", str(d)]
    cmd += ["-x", "c", "-", "-c", "-o", str(obj)]
    subprocess.run(cmd, input=code, text=True, check=True, cwd=str(cwd))


def build_all_v17_kernels(build_dir: Path) -> Tuple[Dict[str, Path], Dict[str, Any]]:
    """Build 3 real linked 32-bit Multiboot ELFs:
      1. v151_ctrl: unmodified guarded V15.1 rev2 baseline (BSS 19,503,264 B)
      2. v17_cavity_frontier: V16 CAVITY (prefix+signed+occupied=True, includes PHASE+BASIS+MULT)
         + V16 packed OP 56 + guarded V15.1 plugins + NEW V17 OP 65, OP 66, OP 67 (60 leaves + 2 routers!)
      3. v17_compact_op63: V16 COMPACT single-bank OP 63 (32,767 vars in shared 9.71 MB bank!)
    """
    import cavity_guard as cg
    import flip_build
    import check_live_compact as clc

    build_dir.mkdir(parents=True, exist_ok=True)
    lds = build_dir / "linker.ld"
    boot_s = build_dir / "boot.S"
    boot_o = build_dir / "boot.o"
    lds.write_text(LINKER_LDS_TEXT, encoding="ascii")
    boot_s.write_text(BOOT_ASM_TEXT, encoding="ascii")
    subprocess.run(["gcc", "-m32", "-c", str(boot_s), "-o", str(boot_o)], check=True)

    # Compile shared unmodified V11 core objects once
    base_obj_dir = build_dir / "base_objs"
    base_obj_dir.mkdir(exist_ok=True)
    base_objs: Dict[str, Path] = {}
    for name in V11_CORE_SRCS:
        o = base_obj_dir / (Path(name).stem + ".o")
        compile_c_file(V11_DIR / name, o, [V11_DIR, BRIDGE])
        base_objs[name] = o

    # Compile our 4 brand-new V17 Frontier plugin TUs
    v17_obj_dir = build_dir / "v17_objs"
    v17_obj_dir.mkdir(exist_ok=True)
    v17_objs: List[Path] = []
    for name in V17_PLUGIN_SRCS:
        o = v17_obj_dir / (Path(name).stem + ".o")
        compile_c_file(V17_DIR / name, o, [V17_DIR, V11_DIR, BRIDGE])
        v17_objs.append(o)

    def link_elf(objs: List[Path], out_elf: Path) -> None:
        subprocess.run(
            ["ld", "-m", "elf_i386", "-T", str(lds), "-nostdlib", "-o", str(out_elf),
             str(boot_o), *(str(o) for o in objs)],
            check=True,
        )

    # 1. Control baseline ELF (unmodified V15.1 rev2)
    elf_ctrl = build_dir / "v151_guarded_ctrl.elf"
    link_elf([base_objs[s] for s in V11_CORE_SRCS], elf_ctrl)

    # 2. V17 Cavity+Phase+PackedOP56 + OP 65/66/67 Frontier ELF
    cav_dir = build_dir / "cavity_objs"
    cav_dir.mkdir(exist_ok=True)
    cav_legacy_o = cav_dir / "v11_legacy_ops.o"
    cav_reg_o = cav_dir / "v11_core_registry.o"
    cav_op56_o = cav_dir / "plugin_wall4_gf2_probsat.o"
    compile_c_text(cg.source("prefix", "signed"), cav_legacy_o, [V11_DIR, BRIDGE, V16_DIR], V11_DIR)
    compile_c_text(cg.core(), cav_reg_o, [V11_DIR, BRIDGE, V16_DIR], V11_DIR)
    compile_c_text(flip_build.plugin("wide_blocks"), cav_op56_o, [V11_DIR, BRIDGE, V16_DIR], V11_DIR)

    cav_link_objs = []
    for s in V11_CORE_SRCS:
        if s == "v11_legacy_ops.c":
            cav_link_objs.append(cav_legacy_o)
        elif s == "v11_core_registry.c":
            cav_link_objs.append(cav_reg_o)
        elif s == "plugin_wall4_gf2_probsat.c":
            cav_link_objs.append(cav_op56_o)
        else:
            cav_link_objs.append(base_objs[s])
    cav_link_objs.extend(v17_objs)
    elf_v17 = build_dir / "v17_cavity_frontier.elf"
    link_elf(cav_link_objs, elf_v17)

    # 3. V17 Compact Single-Bank OP 63 ELF (graduating V16 COMPACT to live QEMU/KVM!)
    cmp_dir = build_dir / "compact_objs"
    cmp_dir.mkdir(exist_ok=True)
    cmp_reg_o = cmp_dir / "v11_core_registry.o"
    cmp_leg_o = cmp_dir / "v11_legacy_ops.o"
    compile_c_text(clc.host.checked.core(), cmp_reg_o, [V11_DIR, BRIDGE, V16_DIR], V16_DIR)
    compile_c_text(clc.d.legacy(), cmp_leg_o, [V11_DIR, BRIDGE, V16_DIR], V16_DIR)
    cmp_link_objs = []
    for s in V11_CORE_SRCS:
        if s == "v11_core_registry.c":
            cmp_link_objs.append(cmp_reg_o)
        elif s == "v11_legacy_ops.c":
            cmp_link_objs.append(cmp_leg_o)
        else:
            cmp_link_objs.append(base_objs[s])
    elf_compact = build_dir / "v17_compact_op63.elf"
    link_elf(cmp_link_objs, elf_compact)

    audits = {
        "v151_ctrl": elf_size_and_audit(elf_ctrl),
        "v17_cavity_frontier": elf_size_and_audit(elf_v17),
        "v17_compact_op63": elf_size_and_audit(elf_compact),
    }
    # Check exact single shared bank symbol on compact ELF
    nm_cmp = subprocess.check_output(["nm", "-S", "--defined-only", str(elf_compact)], text=True)
    shared_m = re.findall(r"^[0-9a-f]+ ([0-9a-f]+) [Bb] shared$", nm_cmp, re.M)
    assert len(shared_m) == 1 and int(shared_m[0], 16) == clc.d.POOL, "Compact ELF missing exact shared bank"
    audits["v17_compact_op63"]["shared_bank_bytes"] = int(shared_m[0], 16)
    audits["v17_cavity_frontier"]["bss_saved_bytes"] = audits["v151_ctrl"]["bss"] - audits["v17_cavity_frontier"]["bss"]
    audits["v17_cavity_frontier"]["bss_reduction_pct"] = round(
        100.0 * audits["v17_cavity_frontier"]["bss_saved_bytes"] / audits["v151_ctrl"]["bss"], 2
    )
    audits["v17_compact_op63"]["bss_saved_bytes"] = audits["v151_ctrl"]["bss"] - audits["v17_compact_op63"]["bss"]
    audits["v17_compact_op63"]["bss_reduction_pct"] = round(
        100.0 * audits["v17_compact_op63"]["bss_saved_bytes"] / audits["v151_ctrl"]["bss"], 2
    )
    assert audits["v17_cavity_frontier"]["bss_saved_bytes"] > 10_000_000, "Expected >10 MB linked BSS reduction on V17 Cavity"
    assert audits["v17_compact_op63"]["bss_saved_bytes"] > 7_500_000, "Expected >7.5 MB linked BSS reduction on Compact OP63"

    return {"ctrl": elf_ctrl, "v17": elf_v17, "compact": elf_compact}, audits


# ==============================================================================
# PILLAR 1: Preregistered Research Gate qemu-space-cliff/001 (OP 65)
# ==============================================================================
def make_depth7_automaton(r: int, seed: int, family: str) -> Tuple[List[List[int]], List[int], int]:
    """Deterministic bounded-diameter 4-action automaton generator with opaque hashed state tokens."""
    rng = random.Random(seed)
    tr = [[0] * 4 for _ in range(r)]
    if r <= 20:
        nxt = 1
        for s in range(r):
            acts = [0, 1, 2, 3]
            rng.shuffle(acts)
            for a in acts:
                if nxt < r:
                    tr[s][a] = nxt
                    nxt += 1
                else:
                    tr[s][a] = rng.randrange(r)
    else:
        if family == "layered_random":
            sizes = [1, 3, 5, 7, 8, 6, 4, max(2, r - 34)]
            while sum(sizes) < r:
                sizes[rng.choice([2, 3, 4, 5, 6])] += 1
            while sum(sizes) > r:
                idx = max(range(2, 7), key=lambda k: sizes[k])
                sizes[idx] -= 1
        elif family == "funnel_alias":
            sizes = [1, 4, 8, 8, 4, 4, 4, max(3, r - 33)]
            while sum(sizes) < r:
                sizes[rng.choice([2, 3, 7])] += 1
            while sum(sizes) > r:
                idx = max([2, 3, 7], key=lambda k: sizes[k])
                sizes[idx] -= 1
        else:  # braid_corridor
            sizes = [1, 3, 4, 5, 6, 6, 6, max(5, r - 31)]
            while sum(sizes) < r:
                sizes[rng.choice([3, 4, 5, 6, 7])] += 1
            while sum(sizes) > r:
                idx = max([3, 4, 5, 6, 7], key=lambda k: sizes[k])
                sizes[idx] -= 1
        layers: List[List[int]] = []
        cur = 0
        for sz in sizes:
            layers.append(list(range(cur, cur + sz)))
            cur += sz
        used = [0] * r
        for L in range(1, 8):
            parents = list(layers[L - 1])
            for child in layers[L]:
                cands = [p for p in parents if used[p] < 4]
                p = rng.choice(cands)
                tr[p][used[p]] = child
                used[p] += 1
        for L in range(8):
            allowed = [x for k in range(0, min(8, L + 2)) for x in layers[k]]
            for s in layers[L]:
                while used[s] < 4:
                    tr[s][used[s]] = rng.choice(allowed)
                    used[s] += 1
                rng.shuffle(tr[s])
    perm = [0] + rng.sample(range(1, r), r - 1)
    out = [[0] * 4 for _ in range(r)]
    for s in range(r):
        out[perm[s]] = [perm[tr[s][a]] for a in range(4)]

    # Verify connectivity and exact shortest-path diameter with independent host BFS
    dist = {0: 0}
    q = [0]
    for u in q:
        for a in range(4):
            v = out[u][a]
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    assert len(dist) == r, f"Disconnected automaton seed={seed}"
    max_d = max(dist.values())
    if r > 20:
        assert max_d == 7, f"Expected exact diameter 7, got {max_d} for seed={seed}"

    # Distinct 32-bit cryptographic opaque state tokens
    tokens: List[int] = []
    seen_tok = set()
    for s in range(r):
        nonce = 0
        while True:
            dig = hashlib.sha256(f"V17_OP65_TOK:{seed}:{s}:{nonce}".encode("ascii")).digest()
            tok = struct.unpack_from("<I", dig, 0)[0]
            if tok != 0 and tok not in seen_tok:
                seen_tok.add(tok)
                tokens.append(tok)
                break
            nonce += 1
    return out, tokens, max_d


def pack_op65_payload(mode: int, r: int, latch_depth: int, seed: int, trans: List[List[int]], tokens: List[int]) -> bytes:
    buf = bytearray(struct.pack("<4sBBBBII", b"S651", mode, r, latch_depth, 0, seed & 0xFFFFFFFF, 0))
    for row in trans:
        buf.extend(row)
    for tok in tokens:
        buf += struct.pack("<I", tok)
    return bytes(buf)


def run_pillar1_space_cliff_gate(elf_v17: Path, boots_dir: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    plan_bytes = GATE_PLAN_PATH.read_bytes()
    plan_sha = sha256_bytes(plan_bytes)
    plan = json.loads(plan_bytes.decode("utf-8"))

    strata_specs = [
        ("virgin_r36_layered_s91000", 36, "layered_random", list(range(91000, 91012))),
        ("virgin_r42_funnel_s92000", 42, "funnel_alias", list(range(92000, 92012))),
        ("virgin_r48_braid_s93000", 48, "braid_corridor", list(range(93000, 93012))),
    ]
    t_crit_df11 = 2.201  # exact 95% two-sided Student-t critical value for df=11

    gate_rows: Dict[str, Any] = {}
    detailed_strata: Dict[str, Any] = {}
    total_boots = 0

    for name, r, family, seeds in strata_specs:
        t_stratum_start = time.perf_counter()
        instances = [make_depth7_automaton(r, s, family) for s in seeds]
        # Submit all 48 KVM boots (12 instances x 4 modes) in parallel across 12 Ryzen cores
        jobs = []
        for idx, (seed, (trans, tokens, max_d)) in enumerate(zip(seeds, instances)):
            exp_xor = 0
            exp_add = 0
            for tok in tokens:
                exp_xor ^= tok
                exp_add = (exp_add + tok) & 0xFFFFFFFF
            for mode in (0, 1, 2, 3):
                pay = pack_op65_payload(mode, r, 7, seed, trans, tokens)
                tseed = (0x65000000 + seed * 17 + mode) & 0xFFFFFFFF
                tag = f"op65_{name}_s{seed}_m{mode}"
                pkt, _, hsha = pack_holo_pkt(65, pay, tseed, tag)
                jobs.append((idx, seed, mode, pkt, tseed, hsha, tag, exp_xor, exp_add, max_d))

        per_inst: Dict[Tuple[int, int], Dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = {
                ex.submit(run_kvm_boot, elf_v17, pkt, tag, boots_dir, (j_i % 12), True, 60, True):
                (idx, seed, mode, pkt, tseed, hsha, exp_xor, exp_add, max_d)
                for j_i, (idx, seed, mode, pkt, tseed, hsha, tag, exp_xor, exp_add, max_d) in enumerate(jobs)
            }
            for fut in as_completed(futs):
                idx, seed, mode, pkt, tseed, hsha, exp_xor, exp_add, max_d = futs[fut]
                res = fut.result()
                total_boots += 1
                verify_standard_receipt(res, pkt, 65, tseed, hsha, expect_restored=(mode != 3))
                per_inst[(idx, mode)] = {
                    "data": res["data"], "vm_s": res["vm_s"],
                    "exp_xor": exp_xor, "exp_add": exp_add, "max_d": max_d,
                }

        stratum_wall_s = round(time.perf_counter() - t_stratum_start, 3)
        base_acts, cand_acts, kill2_acts, diffs, signals = [], [], [], [], []
        noise_count = 0
        all_valid = True
        max_clean_cand = 0
        max_clean_base = 0
        max_dirty_cand = 0
        max_dirty_base = 0

        inst_records = []
        for idx, seed in enumerate(seeds):
            d0 = per_inst[(idx, 0)]["data"]
            d1 = per_inst[(idx, 1)]["data"]
            d2 = per_inst[(idx, 2)]["data"]
            d3 = per_inst[(idx, 3)]["data"]
            exor = per_inst[(idx, 0)]["exp_xor"]
            eadd = per_inst[(idx, 0)]["exp_add"]

            # Strict independent host-oracle validation on both arms + kill controls
            ok0 = (d0["n_found"] == r and d0["audit_reached"] == r and d0["overflow"] is True
                   and d0["state_xor"] == exor and d0["state_add"] == eadd
                   and d0["tape_restored_exact"] is True and d0["scratch_restored_exact"] is True)
            ok1 = (d1["n_found"] == r and d1["audit_reached"] == r and d1["overflow"] is False
                   and d1["state_xor"] == exor and d1["state_add"] == eadd
                   and d1["rev_mismatch"] == 0 and d1["scratch_changed_fwd"] is True
                   and d1["scratch_restored_exact"] is True and d1["tape_restored_exact"] is True)
            ok2 = (d2["n_found"] == r and d2["overflow"] is True
                   and d2["state_xor"] == exor and d2["tape_restored_exact"] is True)
            ok3_caught = (d3["scratch_restored_exact"] is False and d3["tape_restored_exact"] is False
                          and d3["scratch_nonzero_after"] > 0)
            if not (ok0 and ok1 and ok2):
                all_valid = False
                noise_count += 1
            if not ok3_caught:
                noise_count += 1

            max_clean_base = max(max_clean_base, d0["clean_ram_bytes"])
            max_clean_cand = max(max_clean_cand, d1["clean_ram_bytes"])
            max_dirty_base = max(max_dirty_base, d0["scratch_nonzero_after"] * 8)
            max_dirty_cand = max(max_dirty_cand, d1["scratch_nonzero_after"] * 8)

            b_a = d0["total_actions"]
            c_a = d1["total_actions"]
            k2_a = d2["total_actions"]
            base_acts.append(b_a)
            cand_acts.append(c_a)
            kill2_acts.append(k2_a)
            diffs.append(b_a - c_a)
            signals.append(k2_a - c_a)
            inst_records.append({
                "seed": seed, "max_d": per_inst[(idx, 0)]["max_d"],
                "base_actions": b_a, "cand_actions": c_a, "kill2_actions": k2_a,
                "saved_actions": b_a - c_a, "kill3_caught": ok3_caught,
                "sha_tape": d1["sha_tape_after"][:16],
            })

        n = len(diffs)
        mean_base = sum(base_acts) / n
        mean_cand = sum(cand_acts) / n
        mean_diff = sum(diffs) / n
        mean_sig = sum(signals) / n
        var_diff = sum((x - mean_diff) ** 2 for x in diffs) / (n - 1)
        half_width = t_crit_df11 * math.sqrt(var_diff / n)

        gate_rows[name] = {
            "candidate": {
                "value": round(mean_cand, 3),
                "costs": {
                    "clean_ram_bytes": max_clean_cand,
                    "net_dirty_bits": max_dirty_cand,
                    "extra_oracle_info": 0,
                    "qemu_stratum_seconds": stratum_wall_s,
                },
            },
            "baseline": {
                "value": round(mean_base, 3),
                "costs": {
                    "clean_ram_bytes": max_clean_base,
                    "net_dirty_bits": max_dirty_base,
                    "extra_oracle_info": 0,
                    "qemu_stratum_seconds": stratum_wall_s,
                },
            },
            "signal": round(mean_sig, 3),
            "noise": noise_count,
            "valid": all_valid,
            "uncertainty": round(half_width, 3),
        }
        detailed_strata[name] = {
            "r": r, "family": family, "n_instances": n, "wall_s": stratum_wall_s,
            "mean_base": round(mean_base, 2), "mean_cand": round(mean_cand, 2),
            "mean_saved": round(mean_diff, 2), "uncertainty_95_t": round(half_width, 2),
            "conservative_gain": round(mean_diff - half_width, 2),
            "speedup_ratio": round(mean_base / mean_cand, 3),
            "mean_causal_signal": round(mean_sig, 2),
            "noise": noise_count, "valid": all_valid,
            "instances": inst_records,
        }

    # Auxiliary honest sub-cliff control (R=16 <= 24: clean baseline must win!)
    subcliff_recs = []
    for i, seed in enumerate(range(90000, 90006)):
        trans, tokens, max_d = make_depth7_automaton(16, seed, "subcliff")
        exp_xor = 0
        for tok in tokens:
            exp_xor ^= tok
        r0 = run_kvm_boot(elf_v17, pack_holo_pkt(65, pack_op65_payload(0, 16, 7, seed, trans, tokens), 0x659000 + i, f"sub16_s{seed}_m0")[0],
                          f"sub16_s{seed}_m0", boots_dir, i % 12)
        r1 = run_kvm_boot(elf_v17, pack_holo_pkt(65, pack_op65_payload(1, 16, 7, seed, trans, tokens), 0x659100 + i, f"sub16_s{seed}_m1")[0],
                          f"sub16_s{seed}_m1", boots_dir, (i + 6) % 12)
        total_boots += 2
        d0, d1 = r0["data"], r1["data"]
        assert d0["overflow"] is False and d0["n_found"] == 16 and d0["state_xor"] == exp_xor
        assert d1["overflow"] is False and d1["n_found"] == 16 and d1["state_xor"] == exp_xor
        assert d0["total_actions"] < d1["total_actions"]
        subcliff_recs.append({"seed": seed, "base_actions": d0["total_actions"], "cand_actions": d1["total_actions"]})

    pairs_obj = {
        "plan_sha256": plan_sha,
        "trials": ["v17_op65_reversible_bfs_trial1"],
        "rows": gate_rows,
    }
    assert set(gate_rows.keys()) == set(plan["holdouts"])
    return pairs_obj, {
        "total_boots": total_boots,
        "strata": detailed_strata,
        "subcliff_r16_control": {
            "n_instances": len(subcliff_recs),
            "baseline_mean_actions": round(sum(x["base_actions"] for x in subcliff_recs) / len(subcliff_recs), 2),
            "candidate_mean_actions": round(sum(x["cand_actions"] for x in subcliff_recs) / len(subcliff_recs), 2),
            "baseline_wins_all": all(x["base_actions"] < x["cand_actions"] for x in subcliff_recs),
        },
    }


# ==============================================================================
# PILLAR 2: True Arbitrary Unknown Dirty-Tape Frontiers (OP 66)
# ==============================================================================
def py_bilinear_tree_oracle(leaves: List[List[int]], a: int, b: int) -> List[int]:
    cur = [[w & 0xFFFFFFFF for w in leaf] for leaf in leaves]
    while len(cur) > 1:
        nxt = []
        for idx in range(0, len(cur), 2):
            L, R = cur[idx], cur[idx + 1]
            node = []
            for i in range(8):
                val = (L[i] * R[i] + a * L[(i + 1) & 7] + b * R[(i + 2) & 7]) & 0xFFFFFFFF
                node.append(val)
            nxt.append(node)
        cur = nxt
    return cur[0]


def run_pillar2_catalytic_frontiers(elf_v17: Path, boots_dir: Path) -> Dict[str, Any]:
    # Submode 0: Arbitrary Unknown Dirty-Tape Bilinear TreeEval (H=2, 3, 4, 5) + kills
    tree_results = []
    boots = 0
    for h in (2, 3, 4, 5):
        rng = random.Random(66000 + h)
        a_c = rng.randrange(1, 2**32) | 1
        b_c = rng.randrange(1, 2**32) | 1
        leaves = [[rng.randrange(0, 2**32) for _ in range(8)] for _ in range(1 << h)]
        exp_root = py_bilinear_tree_oracle(leaves, a_c, b_c)

        def make_pay(kill: int) -> bytes:
            buf = bytearray(struct.pack("<4sBBBBII", b"C661", 0, h, kill, 0, a_c, b_c))
            for lf in leaves:
                buf += struct.pack("<8I", *lf)
            return bytes(buf)

        tseed = 0xC6600000 + h * 101
        pkt, _, hsha = pack_holo_pkt(66, make_pay(0), tseed, f"op66_tree_h{h}")
        res = run_kvm_boot(elf_v17, pkt, f"op66_tree_h{h}", boots_dir, h % 12)
        boots += 1
        verify_standard_receipt(res, pkt, 66, tseed, hsha, expect_restored=True)
        assert res["data"]["root_words"] == exp_root, f"TreeEval H={h} mismatch!"
        assert res["data"]["clean_vector_bytes"] == 0
        rec = {
            "height": h, "leaf_visits": res["data"]["leaf_visits"],
            "black_pebble_min_bytes": res["data"]["black_pebble_min_bytes"],
            "root_exact_match": True, "tape_restored_exact": True, "vm_s": res["vm_s"],
        }
        if h == 5:
            # Causal suppress-write kill + omit-uncompute kill at H=5
            pkt_k1, _, hsha1 = pack_holo_pkt(66, make_pay(1), tseed + 1, "op66_tree_h5_kill1")
            res1 = run_kvm_boot(elf_v17, pkt_k1, "op66_tree_h5_kill1", boots_dir, 6)
            boots += 1
            verify_standard_receipt(res1, pkt_k1, 66, tseed + 1, hsha1, expect_restored=True)
            assert res1["data"]["root_words"] != exp_root and res1["data"]["root_words"] == [0] * 8

            pkt_k2, _, hsha2 = pack_holo_pkt(66, make_pay(2), tseed + 2, "op66_tree_h5_kill2")
            res2 = run_kvm_boot(elf_v17, pkt_k2, "op66_tree_h5_kill2", boots_dir, 7)
            boots += 1
            verify_standard_receipt(res2, pkt_k2, 66, tseed + 2, hsha2, expect_restored=False)
            rec["suppress_write_diverged"] = True
            rec["omit_uncompute_caught"] = True
        tree_results.append(rec)

    # Submode 1: Wave 45C 4-clean-byte dirty-tape k-order parity folder (k=4, 6, 8)
    parity_results = []
    for idx, (k, pa, pb) in enumerate([(4, 0.5625, 0.4375), (6, 0.5450, 0.4550), (8, 0.5797, 0.5035)]):
        n_shots = 4096
        rng = random.Random(45660 + k)
        sa_words, sb_words = [], []
        exp_a = exp_b = 0
        for _ in range(n_shots):
            for is_b, prob in ((0, pa), (1, pb)):
                low = rng.randrange(0, 1 << (k - 1))
                y = 1 if rng.random() < prob else 0
                word = low | ((y ^ (low.bit_count() & 1)) << (k - 1))
                if is_b == 0:
                    sa_words.append(word); exp_a += y
                else:
                    sb_words.append(word); exp_b += y
        body = struct.pack("<4sBBBBII", b"C661", 1, k, 0, 0, n_shots, 0)
        body += struct.pack(f"<{n_shots}H", *sa_words) + struct.pack(f"<{n_shots}H", *sb_words)
        tseed = 0xC6610000 + k
        pkt, _, hsha = pack_holo_pkt(66, body, tseed, f"op66_par_k{k}")
        res = run_kvm_boot(elf_v17, pkt, f"op66_par_k{k}", boots_dir, idx % 12)
        boots += 1
        verify_standard_receipt(res, pkt, 66, tseed, hsha, expect_restored=True)
        d = res["data"]
        assert d["ones_a"] == exp_a and d["ones_b"] == exp_b and d["restored_shots"] == 2 * n_shots
        assert d["ones_a"] > d["ones_b"]
        # Unrestored negative control at k=8
        neg_caught = None
        if k == 8:
            body_neg = struct.pack("<4sBBBBII", b"C661", 1, k, 1, 0, n_shots, 0) + body[16:]
            pkt_n, _, hsha_n = pack_holo_pkt(66, body_neg, tseed + 9, "op66_par_k8_neg")
            res_n = run_kvm_boot(elf_v17, pkt_n, "op66_par_k8_neg", boots_dir, 9)
            boots += 1
            verify_standard_receipt(res_n, pkt_n, 66, tseed + 9, hsha_n, expect_restored=False)
            neg_caught = (res_n["data"]["tape_restored_exact"] is False)
        parity_results.append({
            "k": k, "n_shots": n_shots, "ones_a": d["ones_a"], "ones_b": d["ones_b"],
            "exact_host_match": True, "tape_restored_exact": True, "unrestored_neg_caught": neg_caught,
        })

    # Submode 2: Wave 42 10-byte online consequence gauge (compass-gauge/001) in bare-metal QEMU
    rng_g = random.Random(42660)
    n_ev, cal_n = 4800, 256
    events = bytearray()
    for _ in range(n_ev):
        true_good = rng_g.randrange(2)
        # 68% informative signal on true_good, 32% flipped
        pred = true_good if rng_g.random() < 0.68 else (1 - true_good)
        ok0 = 1 if true_good == 0 else 0
        ok1 = 1 if true_good == 1 else 0
        events.append((pred & 1) | ((ok0 & 1) << 1) | ((ok1 & 1) << 2))
    g_pay = struct.pack("<4sBBHII", b"C661", 2, 0, cal_n, n_ev, 0) + bytes(events)
    g_seed = 0xC6620001
    pkt_g, _, hsha_g = pack_holo_pkt(66, g_pay, g_seed, "op66_gauge10b")
    res_g = run_kvm_boot(elf_v17, pkt_g, "op66_gauge10b", boots_dir, 10)
    boots += 1
    verify_standard_receipt(res_g, pkt_g, 66, g_seed, hsha_g, expect_restored=True)
    dg = res_g["data"]
    assert dg["gauge_clean_bytes"] == 10
    assert dg["lock_aligned"] == 1 and dg["lock_inverted"] == 2
    assert dg["aligned_repairs"] > 3000 and dg["inverted_repairs"] > 3000

    return {
        "total_boots": boots,
        "arbitrary_dirty_bilinear_treeeval": tree_results,
        "wave45c_4b_dirty_parity": parity_results,
        "wave42_10b_online_gauge": {
            "gauge_clean_bytes": dg["gauge_clean_bytes"],
            "n_events": n_ev, "cal_n": cal_n,
            "aligned_repairs": dg["aligned_repairs"],
            "inverted_repairs": dg["inverted_repairs"],
            "lock_aligned": dg["lock_aligned"],
            "lock_inverted": dg["lock_inverted"],
            "tape_restored_exact": dg["tape_restored_exact"],
        },
    }


# ==============================================================================
# PILLAR 3: Real 92-Site Primon Study 267 Full Bare-Metal Decoder (OP 67)
# ==============================================================================
def extract_primon267_public_inputs() -> Dict[str, Any]:
    """Load strictly public Study 267 device parameters (ZERO reference answers or pick267.json!)."""
    w37_hdr = (BRIDGE / "study_records" / "wave37e" / "wave37_primon267_pkt.h.txt").read_text(encoding="ascii")
    # Parse PKT_W (9 x 92 int64) and PKT_BIAS_U128 (9 x 4 uint32)
    w_match = re.search(r"PKT_W\[PKT_NPROJ\]\[PKT_NSITES\]\s*=\s*\{(.*?)\n\};", w37_hdr, re.S)
    b_match = re.search(r"PKT_BIAS_U128\[PKT_NPROJ\]\[4\]\s*=\s*\{(.*?)\n\};", w37_hdr, re.S)
    assert w_match and b_match
    w_vals = [int(x) for x in re.findall(r"-?\d+(?=LL)", w_match.group(1))]
    b_vals = [int(x, 16) for x in re.findall(r"0x([0-9A-Fa-f]+)U", b_match.group(1))]
    assert len(w_vals) == 9 * 92 and len(b_vals) == 9 * 4
    weights = [w_vals[p * 92:(p + 1) * 92] for p in range(9)]
    bias_u128 = [b_vals[p * 4:(p + 1) * 4] for p in range(9)]
    assert all(sum(row) == 0 for row in weights)

    # Read raw ticks from off267.json and public geometry from shape267.json
    off = json.loads((ONE_DIGIT / "off267.json").read_text(encoding="utf-8"))
    shape = json.loads((ONE_DIGIT / "shape267.json").read_text(encoding="utf-8"))
    normals_s = [[(x + 5000) // 10000 if x >= 0 else -((-x + 5000) // 10000) for x in n] for n in shape["normals"]]
    widths = [x // 2 - 2 for x in shape["linear"]]

    # Derive the 5 complex Q12 quadratic shift constants directly from public device267.json
    # in a clean subprocess so one_digit's panel.py never collides with v16's sys.modules.
    helper_code = (
        "import json, os, sys; "
        f"sys.path.insert(0, {str(BRIDGE)!r}); "
        "import compass_wave37e_primon267_qemu_port as w37e; w37e._install_mpmath_flint_shim(); "
        f"os.chdir({str(ONE_DIGIT)!r}); sys.path.insert(0, {str(ONE_DIGIT)!r}); "
        "from shape267 import instrument, interp; "
        "dev = json.load(open('device267.json')); "
        "m = instrument(dev)[0]; f = m.f; ia2 = 1 / f.a2; pairs = interp(f); "
        "cq12 = lambda z: [int(round(float(z.real._v)*10**12)), int(round(float(z.imag._v)*10**12))]; "
        "print(json.dumps(cq12(ia2) + cq12(pairs[0][0]) + cq12(pairs[0][1]) + cq12(pairs[1][0]) + cq12(pairs[1][1])))"
    )
    qconst = json.loads(subprocess.check_output([sys.executable, "-B", "-c", helper_code], text=True))

    return {
        "columns": off["columns"],
        "weights": weights,
        "bias_u128": bias_u128,
        "normals_s": normals_s,
        "widths": widths,
        "linear_cap": int(shape["summary"]["linear"]),
        "after_add": int(shape["nonlinear"]["after"]),
        "threshold_ticks": 30980000,
        "qconst": qconst,
    }


def pack_op67_payload(pub: Dict[str, Any], kill_mode: int) -> bytes:
    cols = pub["columns"]
    buf = bytearray(struct.pack(
        "<4sBBBBIIII",
        b"P671", len(cols), 92, 9, kill_mode,
        pub["linear_cap"], pub["after_add"], pub["threshold_ticks"], 0,
    ))
    for q in pub["qconst"]:
        buf += struct.pack("<q", q)
    for n in pub["normals_s"]:
        buf += struct.pack("<qq", n[0], n[1])
    for w in pub["widths"]:
        buf += struct.pack("<q", w)
    for b4 in pub["bias_u128"]:
        buf += struct.pack("<4I", *b4)
    for row in pub["weights"]:
        buf += struct.pack("<92q", *row)
    for col in cols:
        buf += struct.pack("<92q", *col)
    return bytes(buf)


def run_pillar3_primon267_decoder(elf_v17: Path, boots_dir: Path) -> Dict[str, Any]:
    pub = extract_primon267_public_inputs()

    # Independent host-only 90-projection control
    t0_host = time.perf_counter()
    host_centers = []
    for col in pub["columns"]:
        first = col[0]
        mv = [x - first for x in col]
        row_c = []
        for p in range(9):
            b4 = pub["bias_u128"][p]
            u = b4[0] | (b4[1] << 32) | (b4[2] << 64) | (b4[3] << 96)
            acc = u - (1 << 128) if (u >> 127) else u
            for j in range(92):
                acc += mv[j] * pub["weights"][p][j]
            den = 10**9
            val = (acc + den // 2) // den if acc >= 0 else -((-acc + den // 2) // den)
            row_c.append(val)
        host_centers.append(row_c)
    host_s = round(time.perf_counter() - t0_host, 4)

    # Boot 3 KVM VMs: normal, kill_mode=1 (suppress dirty-tape writes), kill_mode=2 (omit uncompute)
    results = {}
    for km in (0, 1, 2):
        pay = pack_op67_payload(pub, km)
        tseed = 0x67267000 + km
        tag = f"op67_primon267_k{km}"
        pkt, _, hsha = pack_holo_pkt(67, pay, tseed, tag)
        res = run_kvm_boot(elf_v17, pkt, tag, boots_dir, km % 12)
        verify_standard_receipt(res, pkt, 67, tseed, hsha, expect_restored=(km != 2))
        results[km] = res

    # INDEPENDENT POST-HOC GRADING against pick267.json (loaded ONLY AFTER decoding!)
    pick = json.loads((ONE_DIGIT / "pick267.json").read_text(encoding="utf-8"))
    d0 = results[0]["data"]
    d1 = results[1]["data"]
    d2 = results[2]["data"]

    proj_exact = 0
    lin_exact = 0
    contacts_exact = 0
    plain_exact = 0
    bound_exact = 0
    max_est_err = 0
    kill1_proj_matches = 0
    for c_i, rec_ref in enumerate(pick["records"]):
        ref = rec_ref["result"]
        got = d0["records"][c_i]
        got_k1 = d1["records"][c_i]
        assert got["centers"] == host_centers[c_i], f"Guest vs host control mismatch col {c_i}"
        for p in range(9):
            if got["centers"][p] == ref["centers"][p]:
                proj_exact += 1
            if got_k1["centers"][p] == ref["centers"][p]:
                kill1_proj_matches += 1
        if got["linear"] == ref["linear"]:
            lin_exact += 1
        if got["contacts"] == ref["contacts"]:
            contacts_exact += 1
        if got["plain"] == ref["plain"]["offset"]:
            plain_exact += 1
        if got["bound"] == ref["estimate"]["bound"]:
            bound_exact += 1
        e_err = max(abs(got["est"][0] - ref["estimate"]["offset"][0]),
                    abs(got["est"][1] - ref["estimate"]["offset"][1]))
        max_est_err = max(max_est_err, e_err)

    assert proj_exact == 90, f"Expected 90/90 Study 267 projections, got {proj_exact}"
    assert lin_exact == 10 and contacts_exact == 10 and plain_exact == 10 and bound_exact == 10
    assert max_est_err <= 1, f"Expected quadratic shift error <= 1 tick, got {max_est_err}"
    assert d0["valid_cols"] == 10 and d0["pass_threshold_cols"] == 6
    assert kill1_proj_matches == 0, f"Suppress-write kill leaked {kill1_proj_matches}/90 centers!"
    assert d2["tape_restored_exact"] is False

    return {
        "total_boots": 3,
        "guest_vm_s": results[0]["vm_s"],
        "host_control_s": host_s,
        "proj_exact_90": proj_exact,
        "linear_rad_exact_10": lin_exact,
        "contacts_exact_10": contacts_exact,
        "plain_offset_exact_10": plain_exact,
        "bound_exact_10": bound_exact,
        "max_quadratic_est_tick_err": max_est_err,
        "valid_cols": d0["valid_cols"],
        "pass_30980000_cols": d0["pass_threshold_cols"],
        "proj_sha256": d0["proj_sha256"],
        "tape_restored_exact": d0["tape_restored_exact"],
        "kill1_suppress_write_matches": kill1_proj_matches,
        "kill2_omit_uncompute_caught": (d2["tape_restored_exact"] is False),
    }


# ==============================================================================
# PILLAR 4: Live QEMU Graduation of V16 CAVITY+PHASE, Packed OP56, Guarded OP57,
#           V17 Router Composition (OP 18/44), AND V16 COMPACT Single-Bank OP 63!
# ==============================================================================
def run_pillar4_v16_graduation(elves: Dict[str, Path], boots_dir: Path) -> Dict[str, Any]:
    import check_live_phase as clp
    import check_live_cavity as clv
    import check_live_compact as clc

    elf_ctrl, elf_v17, elf_compact = elves["ctrl"], elves["v17"], elves["compact"]
    boots = 0

    # 4A. OP 42 Registry check on v17_cavity_frontier.elf (must report 60 leaves = 57 + 65,66,67!)
    pkt42, _, h42 = pack_holo_pkt(42, b"", 0x42170001, "v17_op42")
    r42 = run_kvm_boot(elf_v17, pkt42, "v17_op42", boots_dir, 0)
    boots += 1
    verify_standard_receipt(r42, pkt42, 42, 0x42170001, h42)
    reg_ops = [m["op"] for m in r42["data"]["modules"]]
    assert r42["data"]["n_registered_modules"] == 60 and reg_ops[-3:] == [65, 66, 67]

    # 4B. Paired byte-identical QEMU parity: V17 Cavity+Phase ELF vs V15.1 rev2 Control ELF
    #     across ALL 19 PHASE direct jobs + 2 PHASE multi-stage pipelines + ALL 15 CAVITY held jobs!
    phase_jobs = list(clp.direct()) + list(clp.pipelines())
    cavity_jobs = list(clv.held())
    pair_tasks = []
    for idx, (code, seed, pkt, steps, _) in enumerate(phase_jobs):
        pair_tasks.append(("phase", idx, code, seed, pkt))
    for idx, (job, problem, row) in enumerate(cavity_jobs):
        pair_tasks.append(("cavity", idx, job.code, row["seed"], job.pkt))

    def run_pair(item):
        kind, idx, code, seed, pkt = item
        tag_c = f"p4_{kind}_{idx}_ctrl"
        tag_v = f"p4_{kind}_{idx}_v17"
        rc = run_kvm_boot(elf_ctrl, pkt, tag_c, boots_dir, (idx * 2) % 12, True, 120, True)
        rv = run_kvm_boot(elf_v17, pkt, tag_v, boots_dir, (idx * 2 + 1) % 12, True, 120, True)
        assert rc["serial_sha256"] == rv["serial_sha256"], f"Serial mismatch on {kind} #{idx} op={code}"
        return kind, idx, code, rc["vm_s"], rv["vm_s"]

    phase_ok = cavity_ok = 0
    cavity_ctrl_s = cavity_v17_s = 0.0
    with ThreadPoolExecutor(max_workers=6) as ex:
        for kind, idx, code, tc, tv in ex.map(run_pair, pair_tasks):
            boots += 2
            if kind == "phase":
                phase_ok += 1
            else:
                cavity_ok += 1
                cavity_ctrl_s += tc
                cavity_v17_s += tv

    # 4C. Guarded OP 57 exposed-B verification on v17_cavity_frontier.elf
    import v16_build as v16b
    diag = v16b.live.bs.gf.diag
    pay57 = diag.fixture(diag.B, diag.A, expose=True)
    pkt57, _, h57 = pack_holo_pkt(57, pay57, 0xACCED, "v17_op57_B")
    r57 = run_kvm_boot(elf_v17, pkt57, "v17_op57_B", boots_dir, 2)
    boots += 1
    verify_standard_receipt(r57, pkt57, 57, 0xACCED, h57)
    assert r57["data"]["guarded_feedback"]["dense_fallback_mask"] == 15

    # 4D. Multi-stage OP 18 & OP 44 router composition of NEW V17 plugins (OP 65 -> OP 66 -> OP 42)
    #     plus fail-closed router refusal & rollback when OP 65 mode 3 (omit-uncompute) is staged!
    tr16, tok16, _ = make_depth7_automaton(16, 88001, "subcliff")
    p65_ok = pack_op65_payload(1, 16, 7, 88001, tr16, tok16)
    p65_dirty = pack_op65_payload(3, 16, 7, 88001, tr16, tok16)
    rng_t = random.Random(6688)
    lf2 = [[rng_t.randrange(0, 2**32) for _ in range(8)] for _ in range(4)]
    p66_ok = bytearray(struct.pack("<4sBBBBII", b"C661", 0, 2, 0, 0, 17, 29))
    for lf in lf2:
        p66_ok += struct.pack("<8I", *lf)
    p66_ok = bytes(p66_ok)

    # OP 18 pipeline: OP 65 -> OP 66 -> OP 42
    pkt_pipe, _, h_pipe = pack_holo_pkt(18, pack_pipeline([(65, p65_ok), (66, p66_ok), (42, b"")]), 0x18170001, "v17_op18_chain")
    r_pipe = run_kvm_boot(elf_v17, pkt_pipe, "v17_op18_chain", boots_dir, 3)
    boots += 1
    assert r_pipe["data"]["stages_ok"] == 3 and r_pipe["data"]["tape_restored_exact"] is True

    # OP 44 IR route: OP 65 -> OP 66 -> OP 42
    ir_ok = pack_ir_route([(65, p65_ok), (66, p66_ok), (42, b"")])
    pkt_ir, _, h_ir = pack_holo_pkt(44, ir_ok, 0x44170001, "v17_op44_chain")
    r_ir = run_kvm_boot(elf_v17, pkt_ir, "v17_op44_chain", boots_dir, 4)
    boots += 1
    assert (r_ir["data"]["preflight_ok"] is True and r_ir["data"]["nodes_executed"] == 3
            and r_ir["data"]["nodes_restored"] == 3 and r_ir["data"]["tape_restored_exact"] is True)

    # Fail-closed OP 18 refusal & rollback on dirty OP 65 mode 3 before OP 42!
    pkt_bad, _, _ = pack_holo_pkt(18, pack_pipeline([(65, p65_dirty), (42, b"")]), 0x18170002, "v17_op18_dirty_rollback")
    r_bad = run_kvm_boot(elf_v17, pkt_bad, "v17_op18_dirty_rollback", boots_dir, 5, expect_exit_ok=False)
    boots += 1
    assert r_bad["data"]["stages_ok"] == 0 and r_bad["data"]["tape_restored_exact"] is True
    assert len(r_bad["stages"]) == 1  # OP 42 NEVER ran after dirty OP 65!

    # 4E. Live QEMU/KVM graduation of V16 COMPACT Single-Bank OP 63 (all 28 official V16 answers up to 32,767 vars!)
    cmp_answers = list(clc.answers())
    def run_cmp_case(args):
        i, (pkt, frame, proof) = args
        tag = f"cmp63_{i}"
        seed = struct.unpack_from("<I", pkt, 56)[0]
        res = run_kvm_boot(elf_compact, pkt, tag, boots_dir, i % 12, True, 180, True)
        verify_standard_receipt(res, pkt, 63, seed, pkt[24:56].hex(), expect_restored=True)
        actual = clc.tests.proof.verify(pkt, res["raw_bytes"])
        assert actual == proof and res["serial_sha256"] == frame, f"Compact OP63 mismatch #{i}"
        return i, actual["status"], res["vm_s"]

    cmp_verdicts: Dict[str, int] = {}
    cmp_total_s = 0.0
    with ThreadPoolExecutor(max_workers=12) as ex:
        for i, verd, dt in ex.map(run_cmp_case, enumerate(cmp_answers)):
            boots += 1
            cmp_verdicts[verd] = cmp_verdicts.get(verd, 0) + 1
            cmp_total_s += dt

    # Also test alternating legacy OP 11/14/22 parity on v17_compact_op63.elf (sharing the 9.71 MB bank!)
    cmp_leg_ok = 0
    for idx, (code, seed, pkt, steps, _) in enumerate(list(clp.pipelines())):
        rc = run_kvm_boot(elf_ctrl, pkt, f"cmpleg_{idx}_c", boots_dir, idx % 12)
        rv = run_kvm_boot(elf_compact, pkt, f"cmpleg_{idx}_v", boots_dir, (idx + 2) % 12)
        boots += 2
        assert rc["serial_sha256"] == rv["serial_sha256"]
        cmp_leg_ok += 1

    # Nested OP 63 refusal inside OP 18 on v17_compact_op63.elf
    valid63 = cmp_answers[2][0]
    pkt_n63, _, _ = pack_holo_pkt(18, pack_pipeline([(63, valid63[64:]), (42, b"")]), 0x63180001, "cmp63_nested_refuse")
    r_n63 = run_kvm_boot(elf_compact, pkt_n63, "cmp63_nested_refuse", boots_dir, 11, expect_exit_ok=False)
    boots += 1
    assert r_n63["data"]["stages_ok"] == 0 and r_n63["data"]["tape_restored_exact"] is True

    return {
        "total_boots": boots,
        "op42_registered_leaves": r42["data"]["n_registered_modules"],
        "v17_new_opcodes": [65, 66, 67],
        "phase_paired_byte_identical": f"{phase_ok}/{len(phase_jobs)}",
        "cavity_paired_byte_identical": f"{cavity_ok}/{len(cavity_jobs)}",
        "cavity_ctrl_total_vm_s": round(cavity_ctrl_s, 3),
        "cavity_v17_total_vm_s": round(cavity_v17_s, 3),
        "op57_guarded_B_mask": r57["data"]["guarded_feedback"]["dense_fallback_mask"],
        "op18_v17_chain_3stages_ok": True,
        "op44_v17_chain_3stages_ok": True,
        "op18_dirty_op65_rollback_ok": True,
        "compact_op63_live_verified": f"{len(cmp_answers)}/{len(cmp_answers)}",
        "compact_op63_verdicts": cmp_verdicts,
        "compact_op63_total_vm_s": round(cmp_total_s, 3),
        "compact_legacy_pipeline_parity": f"{cmp_leg_ok}/2",
        "compact_nested_op63_refused": True,
    }


def main() -> None:
    t0 = time.perf_counter()
    # Verify frozen V10 & V16 baselines are 100% untouched!
    v10_sha = sha256_file(BRIDGE / "holo_qemu_unified_4pillar_vm_v10.c")[:16]
    assert v10_sha == "b6717206614077cb", f"V10 baseline changed: {v10_sha}"
    import v16_verify
    v16_check = v16_verify.verify()
    assert v16_check["verified"] is True

    # Prepare clean disk-backed scratch inside repo-sanctioned _tmp root
    if SCRATCH_ROOT.exists():
        shutil.rmtree(SCRATCH_ROOT)
    build_dir = SCRATCH_ROOT / "build"
    boots_dir = SCRATCH_ROOT / "boots"
    build_dir.mkdir(parents=True)
    boots_dir.mkdir(parents=True)

    print("[V17] Building 3 bare-metal x86 Multiboot ELFs (Control, V17 Cavity+Frontier, V17 Compact OP63)...", flush=True)
    elves, elf_audits = build_all_v17_kernels(build_dir)
    print(f"[V17] Linked BSS: ctrl={elf_audits['v151_ctrl']['bss']:,}B -> "
          f"v17_cavity={elf_audits['v17_cavity_frontier']['bss']:,}B (-{elf_audits['v17_cavity_frontier']['bss_reduction_pct']}%), "
          f"v17_compact_op63={elf_audits['v17_compact_op63']['bss']:,}B (-{elf_audits['v17_compact_op63']['bss_reduction_pct']}%)",
          flush=True)

    print("[V17] Pillar 1: Executing preregistered Research Gate qemu-space-cliff/001 (OP 65, 156 KVM boots)...", flush=True)
    pairs_obj, p1_res = run_pillar1_space_cliff_gate(elves["v17"], boots_dir)
    PAIRS_OUT.write_text(json.dumps(pairs_obj, indent=2, sort_keys=True) + "\n", encoding="ascii")
    for k, st in p1_res["strata"].items():
        print(f"  {k}: base={st['mean_base']:.1f}, cand={st['mean_cand']:.1f}, "
              f"saved={st['mean_saved']:.1f} (+/-{st['uncertainty_95_t']:.1f}), "
              f"ratio={st['speedup_ratio']}x, sig={st['mean_causal_signal']:.1f}, noise={st['noise']}, valid={st['valid']}",
              flush=True)

    print("[V17] Pillar 2: Executing arbitrary-unknown-dirty-tape frontiers (OP 66: Bilinear TreeEval + Wave 45C + Wave 42 10B)...", flush=True)
    p2_res = run_pillar2_catalytic_frontiers(elves["v17"], boots_dir)
    print(f"  OP 66 passed ({p2_res['total_boots']} KVM boots, H=2..5 exact, k=4/6/8 parity exact, 10B gauge exact!)", flush=True)

    print("[V17] Pillar 3: Executing full 92-site Primon Study 267 bare-metal decoder (OP 67)...", flush=True)
    p3_res = run_pillar3_primon267_decoder(elves["v17"], boots_dir)
    print(f"  OP 67 passed ({p3_res['proj_exact_90']}/90 projections, {p3_res['linear_rad_exact_10']}/10 linear rad, "
          f"{p3_res['bound_exact_10']}/10 bounds, {p3_res['pass_30980000_cols']}/10 <= 30.98M, "
          f"max_est_err={p3_res['max_quadratic_est_tick_err']} tick, kill1={p3_res['kill1_suppress_write_matches']}/90!)",
          flush=True)

    print("[V17] Pillar 4: Graduating V16 CAVITY+PHASE (36 paired) + V17 routers + COMPACT OP 63 (28 live up to 32,767 vars)...", flush=True)
    p4_res = run_pillar4_v16_graduation(elves, boots_dir)
    print(f"  Pillar 4 passed ({p4_res['total_boots']} KVM boots: PHASE={p4_res['phase_paired_byte_identical']}, "
          f"CAVITY={p4_res['cavity_paired_byte_identical']}, COMPACT_OP63={p4_res['compact_op63_live_verified']}!)",
          flush=True)

    total_boots = p1_res["total_boots"] + p2_res["total_boots"] + p3_res["total_boots"] + p4_res["total_boots"]
    wall_s = round(time.perf_counter() - t0, 2)

    summary = {
        "schema": "V17_FRONTIER_1.0",
        "research_gate": "qemu-space-cliff/001",
        "v10_untouched_sha16": v10_sha,
        "v16_release_verified": True,
        "total_kvm_boots": total_boots,
        "total_wall_seconds": wall_s,
        "pairs_sha256": sha256_file(PAIRS_OUT),
        "plan_sha256": pairs_obj["plan_sha256"],
        "elf_audits": elf_audits,
        "pillar1_space_cliff_gate": p1_res,
        "pillar2_arbitrary_dirty_op66": p2_res,
        "pillar3_primon267_op67": p3_res,
        "pillar4_v16_live_graduation": p4_res,
    }
    RESULTS_OUT.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(f"\n[V17] VERIFIED COMPLETE: {total_boots} live bare-metal QEMU/KVM boots in {wall_s}s!", flush=True)
    print(f"[V17] pairs_sha256 = {summary['pairs_sha256']}", flush=True)


if __name__ == "__main__":
    main()
