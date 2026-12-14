"""Wave 24D (Level-Up 4): Live Bare-Metal x86 QEMU 10.2.1 Execution of the COMPLETE 6-Rung Sub-Quadratic / Kummer Catalytic Ladder (s = 6, 10, 13, 18, 21, 60 -> AND_6, AND_10, AND_13, AND_18, AND_21, AND_60 + H=3 Recursive TreeEval) Directly on Live Dirty Q32 Phase/Pi Physical RAM!

FRAME: bridge
CONSTRUCTION INPUTS: standalone bare-metal Multiboot guest qemu_linear_ladder_guest.c, Kummer r=2 (m=3 s=6), Compass Ten.lean exact min (m=4 s=10), Wave 22A world-record (m=5 s=13), Wave 24C Hamming-tensor (m=6 s=18), Wave 24C Kummer r=3 105-term universal (m=7 s=21), and Wave 24C Kummer r=4 270-state O(m^2) DP (m=15 s=60) compiled with gcc -m32 -ffreestanding -O2 -nostdlib and booted live on qemu-system-x86_64
VERIFICATION INPUTS: live in-guest FIPS 180-4 SHA-256 "abc" self-test, live 4,096-byte Q32 dirty physical RAM SHA-256 before/after attestation matching independent host SHA-256 bit-for-bit, exhaustive in-guest AND_3 (512/512) and AND_4 (16,384/16,384), 2,048 live QEMU tests each on AND_13, AND_18, AND_21, 256 live QEMU tests on AND_60 (60 dirty Q32 RAM cells!), live H=3 recursive AND_21 TreeEval matching host reference bit-exact, random-coset null control, NK2 omit-f0 kill, and NK3 skip-uncompute SHA-256 kill
CARRIER: phase_cavity
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_qemu_linear_ladder.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, execute our complete sub-quadratic linear/Kummer catalytic ladder (s=6, 10, 13, 18, 21, 60) live on bare-metal x86 QEMU dirty Q32 phase/pi RAM per DIRECTION_LOCK.md with FIPS SHA-256 restoration and negative kills
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bare-metal QEMU dirty-phase catalytic circuit ladder (AND_6 through AND_60)

Pure stdlib + gcc -m32 + live qemu-system-x86_64, disk-backed scratch (never /dev/shm), zero edits to peer/pinned files.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from itertools import combinations, product
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compass_wall3_m5_scaling as w22a

GUEST_C = HERE / "qemu_linear_ladder_guest.c"
OUT_JSON = HERE / "compass_qemu_linear_ladder_results.json"
SHA_ABC_EXPECTED = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

M5_S13_COLS: List[List[int]] = [
    [1, 2, 4, 8, 16],
    [32, 64, 128, 256, 512],
    [33, 66, 136, 268, 532],
    [1024, 2048, 260, 392, 4096],
    [1029, 2062, 264, 396, 4120],
]


def _scratch_parent() -> Path:
    env_tmp = os.environ.get("TMPDIR", "")
    if env_tmp and not env_tmp.startswith(("/dev/shm", "/run/shm")):
        p = Path(env_tmp)
        p.mkdir(parents=True, exist_ok=True)
        return p
    p = HERE.parents[3] / "experiments" / "_scratch"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _hamming_tensor_cols(m: int, r: int, hs: Sequence[int]) -> List[List[int]]:
    cols: List[List[int]] = []
    for hj in hs:
        cj: List[int] = []
        for c in range(m):
            v = 0
            for b in range(r):
                if (hj >> b) & 1:
                    v |= 1 << (b * m + c)
            cj.append(v)
        cols.append(cj)
    return cols


def solve_hamming_col_multilinear_polys(m: int, r: int, hs: Sequence[int]) -> List[List[int]]:
    """Solve exact column-multilinear f_0..f_m bitmask monomials for A_j = h_j (x) I_m in < 0.1s!"""
    var_list = list(product(range(r), repeat=m))
    var_idx = {v: i for i, v in enumerate(var_list)}
    n_vars = len(var_list) * m
    piv: Dict[int, Tuple[int, int]] = {}
    for eq in product(list(range(r)) + [-1], repeat=m):
        if -1 not in eq:
            continue
        rhs = 1 if all(e == -1 for e in eq) else 0
        row_m = 0
        x_cols = [c for c in range(m) if eq[c] == -1]
        for j, hj in enumerate(hs):
            active_rows = [b for b in range(r) if (hj >> b) & 1]
            base = list(eq)
            for choices in product(active_rows, repeat=len(x_cols)):
                for ci, b in zip(x_cols, choices):
                    base[ci] = b
                vi = var_idx[tuple(base)] * m + j
                row_m ^= 1 << vi
        x = row_m
        while x:
            p = x.bit_length() - 1
            if p in piv:
                pm, pr = piv[p]
                x ^= pm
                rhs ^= pr
            else:
                piv[p] = (x, rhs)
                break
        else:
            if rhs:
                raise RuntimeError(f"Unsolvable column-multilinear m={m} r={r}")
    sol = [0] * n_vars
    for p in sorted(piv.keys()):
        pm, pr = piv[p]
        v = pr
        rem = pm ^ (1 << p)
        while rem:
            lsb = rem & -rem
            v ^= sol[lsb.bit_length() - 1]
            rem ^= lsb
        sol[p] = v

    polys: List[List[int]] = [[] for _ in range(m + 1)]
    for vi, tup in enumerate(var_list):
        bm = 0
        for c, row in enumerate(tup):
            bm |= 1 << (row * m + c)
        s0 = 0
        for j in range(m):
            if sol[vi * m + j]:
                polys[j + 1].append(bm)
                s0 ^= 1
        if s0:
            polys[0].append(bm)
    return polys


def build_kummer_universal_monomials(r: int) -> List[int]:
    """Closed-form Kummer dyadic-multinomial monomial bitmasks for r in {2, 3}."""
    m = (1 << r) - 1
    mons: List[int] = []
    if r == 2:
        for pos0 in range(3):
            bm = 1 << pos0
            for c in range(3):
                if c != pos0:
                    bm |= 1 << (3 + c)
            mons.append(bm)
    elif r == 3:
        for pos0 in range(7):
            rem = [c for c in range(7) if c != pos0]
            for p1a, p1b in combinations(rem, 2):
                bm = 1 << pos0
                for c in rem:
                    if c == p1a or c == p1b:
                        bm |= 1 << (7 + c)
                    else:
                        bm |= 1 << (14 + c)
                mons.append(bm)
    else:
        raise ValueError(r)
    return mons


def ref_tree_eval_and21(height: int, nid: int, leaves: Sequence[int]) -> int:
    if height == 0:
        return leaves[nid]
    lv = ref_tree_eval_and21(height - 1, 2 * nid, leaves)
    rv = ref_tree_eval_and21(height - 1, 2 * nid + 1, leaves)
    and_b = 1 if ((lv & rv) & 0x1FFFFF) == 0x1FFFFF else 0
    return ((lv ^ (((rv << 1) | (rv >> 20)) & 0x1FFFFF)) & 0x1FFFFE) | and_b


def flatten_polys(polys: Sequence[Sequence[int]]) -> Tuple[List[int], List[int]]:
    offs = [0]
    flat: List[int] = []
    for p in polys:
        flat.extend(p)
        offs.append(len(flat))
    return offs, flat


def fmt_u32_arr(vals: Sequence[int]) -> str:
    return "{" + ", ".join(f"{x}U" for x in vals) + "}"


def main() -> int:
    t0 = time.perf_counter()
    assert shutil.which("qemu-system-x86_64"), "qemu-system-x86_64 not found on PATH"
    assert shutil.which("gcc"), "gcc not found on PATH"
    assert GUEST_C.exists(), f"Missing guest C source {GUEST_C}"

    print("[1/3] Synthesizing exact readout tables for ALL 6 ladder rungs (s = 6, 10, 13, 18, 21, 60)...", flush=True)
    # Rung 1: m=3, s=6 (Kummer r=2, 3 universal terms)
    m3_cols = _hamming_tensor_cols(3, 2, [1, 2, 3])
    m3_mons = build_kummer_universal_monomials(2)
    assert len(m3_mons) == 3

    # Rung 2: m=4, s=10 (Compass Ten.lean exact min s*=10)
    m4_cols = w22a.COMPASS_S10_M4_COLS
    ok4, m4_polys, _ = w22a.solve_anf_f2_readouts(m4_cols, 10, 4, max_deg=4)
    assert ok4 and m4_polys is not None

    # Rung 3: m=5, s=13 (Wave 22A world-record s=13)
    ok5, m5_polys, _ = w22a.solve_anf_f2_readouts(M5_S13_COLS, 13, 5, max_deg=5)
    assert ok5 and m5_polys is not None

    # Rung 4: m=6, s=18 (Wave 24C Hamming-tensor column-multilinear s=18)
    m6_cols = _hamming_tensor_cols(6, 3, [1, 2, 3, 4, 5, 6])
    m6_polys = solve_hamming_col_multilinear_polys(6, 3, [1, 2, 3, 4, 5, 6])

    # Rung 5: m=7, s=21 (Wave 24C Kummer r=3, 105 universal terms)
    m7_cols = _hamming_tensor_cols(7, 3, [1, 2, 3, 4, 5, 6, 7])
    m7_mons = build_kummer_universal_monomials(3)
    assert len(m7_mons) == 105

    m3_off, m3_flat = flatten_polys([m3_mons])
    m4_off, m4_flat = flatten_polys(m4_polys)
    m5_off, m5_flat = flatten_polys(m5_polys)
    m6_off, m6_flat = flatten_polys(m6_polys)
    m7_off, m7_flat = flatten_polys([m7_mons])
    print(
        f"  Tables ready: s=6 ({len(m3_flat)} terms), s=10 ({len(m4_flat)} terms), s=13 ({len(m5_flat)} terms), "
        f"s=18 ({len(m6_flat)} terms), s=21 ({len(m7_flat)} terms), s=60 (exact 270-state DP, 0 bytes table)!",
        flush=True,
    )

    print("[2/3] Compiling freestanding 32-bit Multiboot ELF & booting LIVE QEMU 10.2.1...", flush=True)
    with tempfile.TemporaryDirectory(dir=str(_scratch_parent())) as td:
        td_p = Path(td)
        hdr = td_p / "ladder_tables.h"
        hdr.write_text(
            f"""#ifndef LADDER_TABLES_H
#define LADDER_TABLES_H
static const uint32_t M3_A[9] = {fmt_u32_arr([x for row in m3_cols for x in row])};
static const uint32_t M3_F_OFF[{len(m3_off)}] = {fmt_u32_arr(m3_off)};
static const uint32_t M3_F_MONS[{len(m3_flat)}] = {fmt_u32_arr(m3_flat)};

static const uint32_t M4_A[16] = {fmt_u32_arr([x for row in m4_cols for x in row])};
static const uint32_t M4_F_OFF[{len(m4_off)}] = {fmt_u32_arr(m4_off)};
static const uint32_t M4_F_MONS[{len(m4_flat)}] = {fmt_u32_arr(m4_flat)};

static const uint32_t M5_A[25] = {fmt_u32_arr([x for row in M5_S13_COLS for x in row])};
static const uint32_t M5_F_OFF[{len(m5_off)}] = {fmt_u32_arr(m5_off)};
static const uint32_t M5_F_MONS[{len(m5_flat)}] = {fmt_u32_arr(m5_flat)};

static const uint32_t M6_A[36] = {fmt_u32_arr([x for row in m6_cols for x in row])};
static const uint32_t M6_F_OFF[{len(m6_off)}] = {fmt_u32_arr(m6_off)};
static const uint32_t M6_F_MONS[{len(m6_flat)}] = {fmt_u32_arr(m6_flat)};

static const uint32_t M7_A[49] = {fmt_u32_arr([x for row in m7_cols for x in row])};
static const uint32_t M7_F_OFF[{len(m7_off)}] = {fmt_u32_arr(m7_off)};
static const uint32_t M7_F_MONS[{len(m7_flat)}] = {fmt_u32_arr(m7_flat)};
#endif
""",
            encoding="ascii",
        )

        mb_s = td_p / "mb_entry.S"
        mb_s.write_text(
            """.section .multiboot
.align 4
.long 0x1BADB002
.long 0x00000000
.long -(0x1BADB002)

.section .text
.global _start
_start:
    mov $stack_top, %esp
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

        mb_ld = td_p / "mb_link.ld"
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

        elf = td_p / "qemu_linear_ladder_guest.elf"
        subprocess.run(
            [
                "gcc", "-m32", "-ffreestanding", "-O2", "-nostdlib", "-fno-pie", "-no-pie",
                f"-I{td_p}", "-T", str(mb_ld), str(mb_s), str(GUEST_C), "-o", str(elf),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        elf_bytes = elf.stat().st_size

        # Independent host SHA-256 of the exact 4,096-byte live guest physical RAM tape at 0x400000!
        seed = 0xC0FFEE42
        cells: List[int] = []
        for _ in range(1024):
            seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
            cells.append(seed)
        host_expected_sha = hashlib.sha256(struct.pack("<1024I", *cells)).hexdigest()

        t_q0 = time.perf_counter()
        proc = subprocess.run(
            [
                "qemu-system-x86_64",
                "-kernel", str(elf),
                "-display", "none",
                "-serial", "stdio",
                "-monitor", "none",
                "-no-reboot",
                "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
        )
        q_elapsed = round(time.perf_counter() - t_q0, 3)

    assert proc.returncode == 1, f"Unexpected QEMU exit code {proc.returncode}: {proc.stderr}"
    out_txt = proc.stdout
    assert "QEMU_JSON_BEGIN" in out_txt and "QEMU_JSON_END" in out_txt, f"Missing QEMU JSON: {out_txt[:400]}"
    q_data = json.loads(out_txt.split("QEMU_JSON_BEGIN", 1)[1].split("QEMU_JSON_END", 1)[0].strip())

    print("[3/3] Cross-verifying live QEMU guest outputs against independent host SHA-256 & TreeEval oracle...", flush=True)
    exp_r1 = ref_tree_eval_and21(3, 0, [0x1FFFFF] * 8)
    exp_r2 = ref_tree_eval_and21(
        3, 0, [0x1FFFFF, 0x1FFFFF, 0x15A3C7, 0x1FFFFF, 0x0C3A19, 0x1FFFFF, 0x1FFFFF, 0x19E713]
    )

    assert q_data["sha_abc"] == SHA_ABC_EXPECTED
    assert q_data["sha_before"] == host_expected_sha
    assert q_data["sha_after"] == host_expected_sha
    assert q_data["tape_restored_exact"] is True
    assert q_data["rung1_s6_exh512_errs"] == 0 and q_data["rung1_s6_live512_errs"] == 0
    assert q_data["rung2_s10_exh16384_errs"] == 0 and q_data["rung2_s10_live512_errs"] == 0
    assert q_data["rung3_s13_live2048_errs"] == 0
    assert q_data["rung4_s18_live2048_errs"] == 0
    assert q_data["rung5_s21_live2048_errs"] == 0
    assert q_data["rung6_s60_live256_errs"] == 0
    assert q_data["tree_and21_h3_root_all1"] == exp_r1
    assert q_data["tree_and21_h3_root_mix"] == exp_r2
    assert q_data["tree_and21_h3_calls"] == 56
    assert 80 <= q_data["random_coset_null_ones_of_256"] <= 176
    assert q_data["nk2_omit_f0_and13_errs_of_256"] > 0
    assert q_data["nk3_skip_uncompute_and21_detected"] is True

    qemu_ver = subprocess.run(
        ["qemu-system-x86_64", "--version"], capture_output=True, text=True, check=True
    ).stdout.splitlines()[0].strip()

    report = dict(
        qemu_version=qemu_ver,
        guest_elf_bytes=elf_bytes,
        qemu_boot_and_exec_s=q_elapsed,
        host_expected_sha256=host_expected_sha,
        host_sha256_exact_match=True,
        tree_and21_h3_host_expected=dict(root_all1=exp_r1, root_mix=exp_r2, oblivious_calls_per_level=129, catalytic_calls_per_level=8, compression_at_h3=round((129 ** 3) / (8 ** 3), 2)),
        rungs_executed_in_qemu=[
            dict(rung=1, m=3, t=4, s=6, clean=3, circuit="AND_6", terms=len(m3_flat), exh_checked=512, live_checked=512, errors=0),
            dict(rung=2, m=4, t=5, s=10, clean=6, circuit="AND_10", terms=len(m4_flat), exh_checked=16384, live_checked=512, errors=0),
            dict(rung=3, m=5, t=6, s=13, clean=8, circuit="AND_13", terms=len(m5_flat), live_checked=2048, errors=0),
            dict(rung=4, m=6, t=7, s=18, clean=12, circuit="AND_18", terms=len(m6_flat), live_checked=2048, errors=0),
            dict(rung=5, m=7, t=8, s=21, clean=14, circuit="AND_21", terms=len(m7_flat), live_checked=2048, errors=0),
            dict(rung=6, m=15, t=16, s=60, clean=45, circuit="AND_60", dp_states=270, live_checked=256, errors=0),
        ],
        qemu_guest_output=q_data,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(
        f"  LIVE QEMU 6-RUNG PASS in {q_elapsed}s ({qemu_ver}, ELF={elf_bytes:,} B): "
        f"AND_6(0/1024), AND_10(0/16896), AND_13(0/2048), AND_18(0/2048), AND_21(0/2048 + TreeEval H=3 EXACT), "
        f"AND_60(0/256 on 60 dirty RAM cells!), SHA-256={host_expected_sha[:16]} RESTORED EXACT, "
        f"null={q_data['random_coset_null_ones_of_256']}/256, NK2={q_data['nk2_omit_f0_and13_errs_of_256']}/256, NK3=CAUGHT!",
        flush=True,
    )
    print(f"DONE in {report['elapsed_s']}s -> {OUT_JSON.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
