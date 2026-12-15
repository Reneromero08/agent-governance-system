#!/usr/bin/env python3
"""Wave 36D: Static Freestanding Bare-Metal x86 QEMU 10.2.1 -initrd Mega-VM Executing ALL FOUR
Wave 36 Engines Live on 65,536 Bytes of Physical Dirty RAM at 0x04000000 (Zero Floats/SSE/x87,
Zero 64-Bit Div, Zero Libc, Zero Compiled-In Answers, objdump-Audited, 5 Live Boots + NK3 Kill!).

FRAME: bridge
CARRIER: phase_cavity
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: wave36d_single_static_baremetal_qemu_4pillar_dirty_ram_vm
BRANCH_STATUS: OPEN
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_qemu_wave36_vm.py
CONSTRUCTION INPUTS: single freestanding 32-bit x86 Multiboot kernel qemu_wave36_sky_vm.c compiled ONCE with gcc -m32 -ffreestanding -O2 -fno-builtin -nostdlib -fno-pie -no-pie -mno-sse -mno-sse2 -mno-mmx -mno-80387 -Wall -Wextra -Werror, objdump-audited for ZERO x87/SSE/64-bit-div symbols, Wave 36A1/36B/36C1/36C2 JSON qemu_vectors packed dynamically via -initrd
VERIFICATION INPUTS: live in-guest FIPS 180-4 SHA-256 "abc" self-test, -initrd packet SHA-256 match, independent host-verified pre/post 65,536-byte physical dirty RAM SHA-256 at 0x04000000 across 5 live QEMU boots (OP1 B_16 16/16 exact incl. k=0 anchor glitches, OP2 Primon 101-site pure-int64 zero-mass gain invariance & Chebyshev midpoint, OP3 C-Wall 1 Gen-5 mutual-SCC hopper 2/2 exact 0 FP, OP4 C-Wall 3 W_{4,11} 32,768/32,768 exact + NK1=15,104, and Boot 5 standalone NK3 skip-uncompute kill proving TAPE_RESTORED=0!)
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
GUEST_C = HERE / "qemu_wave36_sky_vm.c"
W36A1_JSON = HERE / "compass_wave36a_quintillion_faultproof_results.json"
W36B_JSON = HERE / "compass_wave36b_primon_sparse_chebyshev_wall_results.json"
W36C1_JSON = HERE / "compass_wave36c1_cwall3_nonlinear_t4_strike_results.json"
W36C2_JSON = HERE / "compass_wave36c2_cwall1_gen5_supervertex_results.json"
OUT_JSON = HERE / "compass_qemu_wave36_vm_results.json"
SHA_ABC_EXPECTED = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def _scratch_parent() -> Path:
    env_tmp = os.environ.get("TMPDIR", "")
    if env_tmp and not env_tmp.startswith(("/dev/shm", "/run/shm", "/tmp")):
        p = Path(env_tmp)
        p.mkdir(parents=True, exist_ok=True)
        return p
    p = HERE.parents[3] / "experiments" / "_scratch"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _expected_tape_sha(seed: int) -> str:
    st = (seed & 0xFFFFFFFF) or 0x9E3779B9
    words: List[int] = []
    for _ in range(16384):
        st = (st ^ ((st << 13) & 0xFFFFFFFF)) & 0xFFFFFFFF
        st = (st ^ (st >> 17)) & 0xFFFFFFFF
        st = (st ^ ((st << 5) & 0xFFFFFFFF)) & 0xFFFFFFFF
        words.append(st)
    return hashlib.sha256(struct.pack("<16384I", *words)).hexdigest()


def _wrap_packet(opcode: int, controls: int, tape_seed: int, payload: bytes) -> bytes:
    hdr = struct.pack("<8sIIIII", b"NEONVM36", 1, opcode, controls, tape_seed, len(payload))
    return hdr + payload


def build_op1_b16_packet() -> Tuple[bytes, Dict[str, Any]]:
    w36a = json.loads(W36A1_JSON.read_text(encoding="ascii"))
    cases = w36a["qemu_vectors"]["b16_self_correcting_cases"]
    buf = bytearray()
    buf += struct.pack("<I", len(cases))
    n_anchor = 0
    for c in cases:
        assert c["d"] == 16
        buf += bytes(int(x) for x in c["perm"])
        buf += bytes(int(x) for x in c["signs"])
        h_byte = 1 if int(c["h"]) == 1 else 0
        f_idx = int(c["fault_idx"])
        if f_idx == 0:
            n_anchor += 1
        buf += struct.pack(
            "<BbBBH",
            h_byte,
            f_idx,
            int(c["fault_add"]),
            int(c["expected_delta_anchor"]),
            int(c["expected_contacts"]),
        )
    pkt = _wrap_packet(1, 0, 0x36013601, bytes(buf))
    return pkt, {
        "packet_bytes": len(pkt),
        "n_cases": len(cases),
        "anchor_cases": n_anchor,
        "tape_seed": 0x36013601,
    }


def build_op2_primon_packet() -> Tuple[bytes, Dict[str, Any]]:
    w36b = json.loads(W36B_JSON.read_text(encoding="ascii"))
    qv = w36b["qemu_vectors"]
    n_sites = int(qv["sites"])
    rows = qv["dual_rows_4"]
    assert len(rows) == 4
    # Build 4 public synthetic int64 tick streams scaled safely inside int64:
    #   base: deterministic bounded ticks y0[j] in [-100000, +100000]
    #   gain_shifted: y0[j] + 500000 (constant log-gain shift! sum(w)==0 cancels it BIT-EXACT!)
    #   plus_eps / minus_eps: opposing perturbations y0[j] +- delta[j] (exact Chebyshev midpoint == base!)
    # Note: weights w[r][j] are ~1e12, ticks ~1e5 -> products ~1e17, sum of 101 terms fits cleanly in int64 (<9e18)!
    # Wait: check max |sum w*y| before packing to guarantee ZERO signed int64 overflow!
    base = [((j * 7919 + 12345) % 4001) - 2000 for j in range(n_sites)]
    shift_const = 2500
    shifted = [v + shift_const for v in base]
    delta = [((j * 3571 + 97) % 501) - 250 for j in range(n_sites)]
    plus_v = [b + d for b, d in zip(base, delta)]
    minus_v = [b - d for b, d in zip(base, delta)]

    # Compute independent host reference int64 digest (checking no int64 overflow!)
    max_abs_acc = 0
    host_digest = 0
    for r in rows:
        w = [int(x) for x in r["weights_int64"]]
        assert sum(w) == 0, "Weight row must be exact zero-mass!"
        d0 = sum(wi * yi for wi, yi in zip(w, base))
        d1 = sum(wi * yi for wi, yi in zip(w, shifted))
        d2 = sum(wi * yi for wi, yi in zip(w, plus_v))
        d3 = sum(wi * yi for wi, yi in zip(w, minus_v))
        assert d0 == d1, "Host constant-gain shift invariance failed!"
        mid = (d2 + d3) >> 1
        assert mid == d0, "Host Chebyshev midpoint failed!"
        for val in (d0, d1, d2, d3):
            max_abs_acc = max(max_abs_acc, abs(val))
        assert max_abs_acc < (1 << 62), f"int64 overflow risk: {max_abs_acc}"
        u0 = d0 & 0xFFFFFFFFFFFFFFFF
        u2 = d2 & 0xFFFFFFFFFFFFFFFF
        rot_u2 = ((u2 << 1) & 0xFFFFFFFFFFFFFFFF) | (u2 >> 63)
        host_digest ^= u0 ^ rot_u2

    buf = bytearray()
    buf += struct.pack("<II", n_sites, len(rows))
    for r in rows:
        buf += struct.pack(f"<{n_sites}q", *(int(x) for x in r["weights_int64"]))
    for vec in (base, shifted, plus_v, minus_v):
        buf += struct.pack(f"<{n_sites}q", *vec)

    pkt = _wrap_packet(2, 0, 0x36023602, bytes(buf))
    return pkt, {
        "packet_bytes": len(pkt),
        "n_sites": n_sites,
        "n_rows": len(rows),
        "host_digest_hex": f"{host_digest:016x}",
        "tape_seed": 0x36023602,
    }


def build_op3_cwall1_packet() -> Tuple[bytes, Dict[str, Any]]:
    w36c2 = json.loads(W36C2_JSON.read_text(encoding="ascii"))
    graphs = w36c2["qemu_vectors"]["graphs"]
    buf = bytearray()
    buf += struct.pack("<I", len(graphs))
    for g in graphs:
        n = int(g["n"])
        assert n == 128 and len(g["out4_flat"]) == 4 * n
        buf += struct.pack("<BBBB", n, int(g["s"]), int(g["t"]), 1 if g["expected_reachable"] else 0)
        buf += bytes(int(v) for v in g["out4_flat"])
    pkt = _wrap_packet(3, 0, 0x36033603, bytes(buf))
    return pkt, {
        "packet_bytes": len(pkt),
        "n_graphs": len(graphs),
        "tape_seed": 0x36033603,
    }


def build_op4_cwall3_packet(nk3_skip: bool = False) -> Tuple[bytes, Dict[str, Any]]:
    w36c1 = json.loads(W36C1_JSON.read_text(encoding="ascii"))
    qv = w36c1["qemu_vectors"]
    mats = qv["matrices"]
    tables = qv["packed_tables_5x256_bytes"]
    assert len(mats) == 4 and len(tables) == 5
    buf = bytearray()
    for row in mats:
        buf += struct.pack("<4H", *(int(c) for c in row))
    for tbl in tables:
        assert len(tbl) == 256
        buf += bytes(int(b) for b in tbl)
    controls = 1 if nk3_skip else 0
    seed = 0x36053605 if nk3_skip else 0x36043604
    pkt = _wrap_packet(4, controls, seed, bytes(buf))
    return pkt, {
        "packet_bytes": len(pkt),
        "witness_name": qv["witness_name"],
        "expected_states": int(qv["exhaustive_states"]),
        "expected_nk1_errs": int(w36c1["part1_m4_dirty_bit_floor"]["kill_controls"]["nk1_omit_f0_errors_of_32768"]),
        "nk3_skip": nk3_skip,
        "tape_seed": seed,
    }


def run_qemu_boot(
    elf: Path,
    pkt_bytes: bytes,
    pkt_name: str,
    tape_seed: int,
    expect_restored: bool = True,
) -> Dict[str, Any]:
    pkt_path = elf.parent / pkt_name
    pkt_path.write_bytes(pkt_bytes)
    expected_pkt_sha = hashlib.sha256(pkt_bytes).hexdigest()
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            "qemu-system-i386",
            "-machine", "pc",
            "-m", "128M",
            "-nographic",
            "-no-reboot",
            "-serial", "stdio",
            "-monitor", "none",
            "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
            "-kernel", elf.name,
            "-initrd", pkt_path.name,
        ],
        cwd=str(elf.parent),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    dt = round(time.perf_counter() - t0, 3)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert "BOOT_NEON_VM_V36" in lines, f"Missing boot banner: {lines}\nstderr={proc.stderr}"
    assert "VM_DONE_OK" in lines, f"VM did not finish cleanly: {lines}\nstderr={proc.stderr}"

    kv: Dict[str, str] = {}
    op_lines: List[str] = []
    for ln in lines:
        if ln.startswith(("SHA_ABC ", "INITRD_BYTES ", "TAPE_BEFORE ", "TAPE_AFTER ", "TAPE_RESTORED ")):
            k, v = ln.split(" ", 1)
            kv[k] = v.strip()
        elif ln.startswith(("OP1_", "OP2_", "OP3_", "OP4_")):
            op_lines.append(ln)

    assert kv.get("SHA_ABC") == SHA_ABC_EXPECTED, f"SHA_ABC mismatch: {kv.get('SHA_ABC')}"
    assert kv.get("INITRD_BYTES") == f"{len(pkt_bytes)} SHA {expected_pkt_sha}", f"INITRD SHA mismatch: {kv.get('INITRD_BYTES')}"
    exp_tape = _expected_tape_sha(tape_seed)
    assert kv.get("TAPE_BEFORE") == exp_tape, f"TAPE_BEFORE mismatch: {kv.get('TAPE_BEFORE')} vs {exp_tape}"
    if expect_restored:
        assert kv.get("TAPE_AFTER") == exp_tape, f"TAPE_AFTER mismatch!"
        assert kv.get("TAPE_RESTORED") == "1"
    else:
        assert kv.get("TAPE_AFTER") != exp_tape, "NK3 kill FAILED: tape unexpectedly matched!"
        assert kv.get("TAPE_RESTORED") == "0"

    return {
        "elapsed_s": dt,
        "initrd_bytes": len(pkt_bytes),
        "initrd_sha256": expected_pkt_sha,
        "tape_before_sha256": kv.get("TAPE_BEFORE"),
        "tape_after_sha256": kv.get("TAPE_AFTER"),
        "tape_restored": kv.get("TAPE_RESTORED") == "1",
        "op_lines": op_lines,
    }


def _parse_kv_tokens(ln: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for tok in ln.split()[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def audit_elf_pure_int(elf: Path) -> Dict[str, Any]:
    dis = subprocess.run(["objdump", "-d", str(elf)], capture_output=True, text=True, check=True).stdout
    bad = (
        "xmm", "ymm", "fld", "fst", "fmul", "fadd", "fdiv",
        "movss", "movsd", "addss", "addsd",
        "__udivdi3", "__divdi3", "__umoddi3", "__moddi3",
    )
    hits = [m for m in bad if m in dis]
    assert not hits, f"ELF contains forbidden float/SSE/64-bit-div instructions: {hits}"
    return {"pure_int_objdump_clean": True, "forbidden_hits": hits}


def main() -> None:
    t0 = time.perf_counter()
    workdir = Path(tempfile.mkdtemp(prefix="neon_wave36_vm_", dir=str(_scratch_parent())))
    try:
        mb_entry = workdir / "mb_entry.S"
        mb_link = workdir / "mb_link.ld"
        elf = workdir / "qemu_wave36_sky_vm.elf"

        mb_entry.write_text(
            ".section .multiboot\n"
            ".align 4\n"
            ".long 0x1BADB002\n"
            ".long 0x00000003\n"
            ".long -(0x1BADB002 + 0x00000003)\n"
            ".section .text\n"
            ".globl _start\n"
            "_start:\n"
            "  movl $stack_top, %esp\n"
            "  pushl %ebx\n"
            "  pushl %eax\n"
            "  call kmain\n"
            "1: cli\n"
            "  hlt\n"
            "  jmp 1b\n"
            ".section .bss\n"
            ".align 16\n"
            "stack_bottom:\n"
            ".skip 65536\n"
            "stack_top:\n",
            encoding="ascii",
        )
        mb_link.write_text(
            "ENTRY(_start)\n"
            "SECTIONS {\n"
            "  . = 0x00100000;\n"
            "  .text : { *(.multiboot) *(.text*) }\n"
            "  .rodata : { *(.rodata*) }\n"
            "  .data : { *(.data*) }\n"
            "  .bss : { *(COMMON) *(.bss*) }\n"
            "}\n",
            encoding="ascii",
        )

        subprocess.run(
            [
                "gcc", "-m32", "-ffreestanding", "-O2", "-fno-builtin", "-nostdlib",
                "-fno-pie", "-no-pie", "-mno-sse", "-mno-sse2", "-mno-mmx", "-mno-80387",
                "-Wall", "-Wextra", "-Werror",
                "-T", str(mb_link), str(mb_entry), str(GUEST_C), "-o", str(elf),
            ],
            check=True,
        )
        elf_bytes = elf.read_bytes()
        elf_sha = hashlib.sha256(elf_bytes).hexdigest()
        elf_audit = audit_elf_pure_int(elf)
        assert len(elf_bytes) < 32768, f"ELF exceeded 32 KB target: {len(elf_bytes)} bytes"

        # BOOT 1 / OP 1: Wave 36A1 Live B_16 (2.74e18 Worlds!) Zero-Table 1-Fault Compass
        p1, m1 = build_op1_b16_packet()
        b1 = run_qemu_boot(elf, p1, "pkt_op1_b16.bin", m1["tape_seed"], expect_restored=True)
        op1 = _parse_kv_tokens(b1["op_lines"][0])
        assert int(op1["exact_worlds"]) == m1["n_cases"] == 16
        assert int(op1["exact_delta"]) == m1["n_cases"] == 16
        assert int(op1["exact_contacts"]) == m1["n_cases"] == 16
        assert op1["anchor_ok"] == f"{m1['anchor_cases']}/{m1['anchor_cases']}"

        # BOOT 2 / OP 2: Wave 36B Live Primon 101-Site Pure-Int64 Zero-Mass Chebyshev Reader
        p2, m2 = build_op2_primon_packet()
        b2 = run_qemu_boot(elf, p2, "pkt_op2_primon.bin", m2["tape_seed"], expect_restored=True)
        op2 = _parse_kv_tokens(b2["op_lines"][0])
        assert int(op2["sites"]) == m2["n_sites"]
        assert int(op2["zero_mass_ok"]) == m2["n_rows"] == 4
        assert int(op2["trans_inv_ok"]) == m2["n_rows"] == 4
        assert int(op2["cheb_mid_ok"]) == m2["n_rows"] == 4
        assert op2["digest"] == m2["host_digest_hex"]

        # BOOT 3 / OP 3: Wave 36C2 Live C-Wall 1 Gen-5 Bidirectional Mutual-SCC Hopper
        p3, m3 = build_op3_cwall1_packet()
        b3 = run_qemu_boot(elf, p3, "pkt_op3_cwall1.bin", m3["tape_seed"], expect_restored=True)
        op3 = _parse_kv_tokens(b3["op_lines"][0])
        assert int(op3["exact_ok"]) == m3["n_graphs"] == 2
        assert int(op3["fp"]) == 0
        assert int(op3["hops"]) > 0

        # BOOT 4 / OP 4: Wave 36C1 Live C-Wall 3 Brand-New W_{4,11} Bijective Catalytic Verifier (32,768/32,768)
        p4, m4 = build_op4_cwall3_packet(nk3_skip=False)
        b4 = run_qemu_boot(elf, p4, "pkt_op4_cwall3.bin", m4["tape_seed"], expect_restored=True)
        op4 = _parse_kv_tokens(b4["op_lines"][0])
        assert int(op4["states_ok"]) == m4["expected_states"] == 32768
        assert int(op4["rest_ok"]) == m4["expected_states"] == 32768
        assert int(op4["nk1_omit_f0_errs"]) == m4["expected_nk1_errs"]
        assert int(op4["nk3_skip_mode"]) == 0

        # BOOT 5 / NK3 KILL: Live Skip-Uncompute Kill Boot Proving TAPE_RESTORED == 0!
        p5, m5 = build_op4_cwall3_packet(nk3_skip=True)
        b5 = run_qemu_boot(elf, p5, "pkt_op5_nk3_kill.bin", m5["tape_seed"], expect_restored=False)
        op5 = _parse_kv_tokens(b5["op_lines"][0])
        assert int(op5["nk3_skip_mode"]) == 1
        assert b5["tape_restored"] is False

        elapsed = round(time.perf_counter() - t0, 3)
        out = {
            "wave": "36D",
            "delegate_receipt": "a36c7785ea973c23c47cf02956974e4a",
            "elf_bytes": len(elf_bytes),
            "elf_under_32kb": len(elf_bytes) < 32768,
            "elf_sha256": elf_sha,
            "elf_audit": elf_audit,
            "dirty_ram_phys_addr": "0x04000000",
            "dirty_ram_bytes": 65536,
            "boot1_op1_b16_compass": {"meta": m1, "boot": b1, "parsed": op1},
            "boot2_op2_primon_chebyshev": {"meta": m2, "boot": b2, "parsed": op2},
            "boot3_op3_cwall1_gen5": {"meta": m3, "boot": b3, "parsed": op3},
            "boot4_op4_cwall3_w411": {"meta": m4, "boot": b4, "parsed": op4},
            "boot5_nk3_skip_uncompute_kill": {"meta": m5, "boot": b5, "parsed": op5, "nk3_kill_detected": True},
            "all_4_normal_boots_tape_restored": (
                b1["tape_restored"] and b2["tape_restored"] and b3["tape_restored"] and b4["tape_restored"]
            ),
            "elapsed_s": elapsed,
        }
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")

        print("=" * 104)
        print(f"WAVE 36D: STATIC BARE-METAL x86 QEMU 10.2.1 -initrd MEGA-VM (5 LIVE BOOTS, {elapsed}s)")
        print(f"Single static ELF: {len(elf_bytes):,d} bytes (< 32 KB!) | SHA-256: {elf_sha[:16]}... | objdump pure-int CLEAN!")
        print("=" * 104)
        for lbl, b in (
            ("BOOT 1 / OP 1 (Wave 36A1 B_16 2.74e18-World 1-Fault Compass)", b1),
            ("BOOT 2 / OP 2 (Wave 36B Primon 101-Site Pure-Int64 Chebyshev)", b2),
            ("BOOT 3 / OP 3 (Wave 36C2 C-Wall 1 Gen-5 Mutual-SCC Hopper)", b3),
            ("BOOT 4 / OP 4 (Wave 36C1 C-Wall 3 W_{4,11} 32,768/32,768)", b4),
            ("BOOT 5 / NK3  (Skip-Uncompute Kill Control: MUST FAIL RESTORE)", b5),
        ):
            print(f"[{lbl} | {b['elapsed_s']}s]")
            for ln in b["op_lines"]:
                print(f"  {ln}")
            print(f"  TAPE_RESTORED={int(b['tape_restored'])} | BEFORE={b['tape_before_sha256'][:16]}... AFTER={b['tape_after_sha256'][:16]}...")
        print("=" * 104)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
