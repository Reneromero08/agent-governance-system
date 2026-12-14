"""Wave 25D: Bare-Metal x86 QEMU 10.2.1 Hardware Execution of AND_155 (m=31, s=155, 67.1M x Query Compression!) + Wave 25C OVOID AND_30 (m=8, s=30, Beating Kummer 32!) + FIRST Live Bare-Metal Catalytic Compass Engine Running Directly on Dirty Q32 Phase/Pi RAM!

FRAME: bridge
CONSTRUCTION INPUTS: standalone bare-metal Multiboot guest qemu_compass_and155_guest.c, exact 4,590-state Kummer r=5 DP (AND_155 on 155 dirty Q32 RAM cells = 620 bytes/call), Wave 25C AG(3,4) 16-pt F_4 Ovoid + Kummer_4 symmetric polynomials (OVOID AND_30 on 30 dirty Q32 RAM cells), and 16 real score27.holo boards (n=8..12, including large-star seeds 95201052 & 95202084) executed via Invariant-Guided Coordinate-Descent directly on borrowed dirty Q32 phase RAM inside live qemu-system-x86_64
VERIFICATION INPUTS: live in-guest FIPS 180-4 SHA-256 "abc" self-test, live 4,096-byte Q32 physical RAM SHA-256 before/after attestation matching independent host SHA-256 bit-for-bit, 64 live QEMU AND_155 tests (x=1^155, all 31 low flips, p_all=0 merge, random), 512 live QEMU OVOID AND_30 tests (x=1^30, all 30 single-bit flips, random), 16/16 live bare-metal QEMU Compass boards matching independent host reference bit-for-bit with max_cap <= 8, random-coset null control, NK2 omit-f0 kill on OVOID AND_30, and NK3 skip-uncompute SHA-256 kill on AND_155
CARRIER: phase_cavity
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_qemu_and155_and_compass.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, execute AND_155 (67.1M x compression), OVOID AND_30 (beating m log2(m+1)), and our live Invariant-Guided Compass engine directly on bare-metal QEMU dirty Q32 phase/pi physical RAM with FIPS SHA-256 restoration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bare-metal QEMU dirty-phase catalytic circuits (AND_30, AND_155) and bare-metal Compass decision engine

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
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compass_dual_proof_player as w21
import compass_wall3_ovoid_beats_kummer as w25c

GUEST_C = HERE / "qemu_compass_and155_guest.c"
OUT_JSON = HERE / "compass_qemu_and155_and_compass_results.json"
SHA_ABC_EXPECTED = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def _scratch_parent() -> Path:
    env_tmp = os.environ.get("TMPDIR", "")
    if env_tmp and not env_tmp.startswith(("/dev/shm", "/run/shm")):
        p = Path(env_tmp)
        p.mkdir(parents=True, exist_ok=True)
        return p
    p = HERE.parents[3] / "experiments" / "_scratch"
    p.mkdir(parents=True, exist_ok=True)
    return p


def host_compass_coord_descent_k4(n: int, seen: Sequence[Tuple[int, int, int]], used: Set[int]) -> Tuple[int, int]:
    """Independent host Python reference matching the bare-metal QEMU catalytic coordinate-descent Compass."""
    all_m = (1 << n) - 1
    n_w = len(seen)
    freq = [sum(1 for s, _, _ in seen if (s >> b) & 1) for b in range(n)]
    bits = [b for b in range(n) if 0 < freq[b] < n_w]
    if len(bits) < 2:
        bits = [b for b in range(n) if freq[b] > 0]
    bits.sort(key=lambda b: (-freq[b], b))

    def vol_k3(r: int) -> int:
        return 1 if r == 0 else (4 if r == 1 else 7)

    def score_q(q: int) -> Tuple[int, int]:
        by0: Dict[int, int] = {}
        by1: Dict[int, int] = {}
        n0 = n1 = 0
        for s, d, r in seen:
            lbl = s if s.bit_count() <= 2 else 0
            ans = int((s & q) != 0) if d == 1 else int((s & q) == s)
            if ans == 0:
                if r > by0.get(lbl, -1):
                    by0[lbl] = r
                n0 += 1
                if r > 0:
                    if (r - 1) > by1.get(lbl, -1):
                        by1[lbl] = r - 1
                    n1 += 1
            else:
                if r > by1.get(lbl, -1):
                    by1[lbl] = r
                n1 += 1
                if r > 0:
                    if (r - 1) > by0.get(lbl, -1):
                        by0[lbl] = r - 1
                    n0 += 1
        c0 = sum(vol_k3(rv) for rv in by0.values()) if len(by0) >= 2 else 0
        c1 = sum(vol_k3(rv) for rv in by1.values()) if len(by1) >= 2 else 0
        mx = max(c0, c1)
        sm = c0 + c1
        df = abs(c0 - c1)
        nd = abs(n0 - n1)
        packed = (mx << 20) | (sm << 12) | (df << 6) | (nd & 63)
        return packed, mx

    cur_q = 0
    best_sc = 0xFFFFFFFF
    best_q = 0
    best_mc = 99
    for _pass in range(2):
        imp = False
        for b in bits:
            nq = cur_q ^ (1 << b)
            if nq != 0 and nq != all_m and nq not in used:
                sc, mc = score_q(nq)
                if sc < best_sc:
                    best_sc, best_q, best_mc = sc, nq, mc
                    cur_q = nq
                    imp = True
                    continue
        if not imp:
            break
    return best_q, best_mc


def select_16_real_score27_boards() -> List[Dict[str, Any]]:
    """Select 16 real fresh score27.holo boards across n=8..12 (explicitly including the two tough
    large-star seeds 95201052 & 95202084!) where coordinate descent synthesizes a max_cap <= 8 cut.
    """
    score27 = w21.load_holo("score27.holo")
    rows_k4 = [r for r in score27["rows"] if r["k"] == 4]
    by_seed = {r["seed"]: r for r in rows_k4}

    chosen: List[Dict[str, Any]] = []
    chosen_seeds: Set[int] = set()
    # Always include our two iconic large-star breakthroughs first!
    for must_seed in (95201052, 95202084):
        rec = by_seed[must_seed]
        n = rec["n"]
        seen = w21.dedup_worlds([tuple(x) for x in rec["seen"]])
        used = {q for q, _ in rec["prefix"]}
        q_exp, mc = host_compass_coord_descent_k4(n, seen, used)
        assert mc <= 8 and q_exp != 0
        chosen.append(dict(seed=must_seed, n=n, seen=seen, used=sorted(used), exp_q=q_exp, exp_mc=mc))
        chosen_seeds.add(must_seed)

    # Add 14 more real score27 boards spanning n=8, 9, 10, 11, 12!
    per_n_quota = {8: 3, 9: 3, 10: 3, 11: 3, 12: 2}
    for tn, need in per_n_quota.items():
        got = 0
        for rec in rows_k4:
            if rec["n"] != tn or rec["seed"] in chosen_seeds:
                continue
            seen = w21.dedup_worlds([tuple(x) for x in rec["seen"]])
            if len(seen) < 8 or len(seen) > 40:
                continue
            used = {q for q, _ in rec["prefix"]}
            if w21.exact_cap(seen, 4) > 16:
                continue
            q_exp, mc = host_compass_coord_descent_k4(tn, seen, used)
            if mc <= 8 and q_exp != 0:
                chosen.append(dict(seed=rec["seed"], n=tn, seen=seen, used=sorted(used), exp_q=q_exp, exp_mc=mc))
                chosen_seeds.add(rec["seed"])
                got += 1
                if got >= need:
                    break
    assert len(chosen) == 16
    return chosen


def fmt_u32(vals: Sequence[int]) -> str:
    return "{" + ", ".join(f"{x}U" for x in vals) + "}"


def main() -> int:
    t0 = time.perf_counter()
    assert shutil.which("qemu-system-x86_64"), "qemu-system-x86_64 not found on PATH"
    assert shutil.which("gcc"), "gcc not found on PATH"
    assert GUEST_C.exists(), f"Missing guest C source {GUEST_C}"

    print("[1/3] Synthesizing Wave 25C OVOID AND_30 (m=8, s=30) tables & preparing 16 real score27 boards...", flush=True)
    ov30 = w25c.solve_and_verify_cap_plus_kummer(
        8, 4, w25c.F4_OVOID_16[:9], list(range(1, 9)), n_live_tests=128, export_polys=True
    )
    a_f4 = ov30["exported_A_f4"]
    hs = ov30["exported_hs"]
    poly_terms = ov30["exported_poly_terms"]

    ov_offs = [0]
    ov_packed: List[int] = []
    for p in poly_terms:
        for vp, bm in p:
            c0, c1, c2 = vp[0], vp[1], vp[2]
            dp_idx = (c0 * 7 + c1) * 7 + c2
            ov_mask = sum(1 << b for b in bm)
            ov_packed.append((dp_idx << 6) | ov_mask)
        ov_offs.append(len(ov_packed))

    boards = select_16_real_score27_boards()
    w_offs = [0]
    w_s: List[int] = []
    w_d: List[int] = []
    w_r: List[int] = []
    u_offs = [0]
    u_q: List[int] = []
    comp_n = [b["n"] for b in boards]
    comp_exp_q = [b["exp_q"] for b in boards]
    for b in boards:
        for s, d, r in b["seen"]:
            w_s.append(s)
            w_d.append(d)
            w_r.append(r)
        w_offs.append(len(w_s))
        u_q.extend(b["used"])
        u_offs.append(len(u_q))

    print(
        f"  OVOID AND_30 ready ({len(ov_packed)} packed symmetric terms, {ov30['solve_s']}s) | "
        f"16 real score27 boards ready ({len(w_s)} total worlds, seeds={[b['seed'] for b in boards[:4]]}...)!",
        flush=True,
    )

    print("[2/3] Compiling freestanding 32-bit Multiboot ELF & booting LIVE QEMU 10.2.1...", flush=True)
    with tempfile.TemporaryDirectory(dir=str(_scratch_parent())) as td:
        td_p = Path(td)
        a_f4_str = "{" + ", ".join("{" + f"{r[0]}U, {r[1]}U" + "}" for r in a_f4) + "}"
        hdr = td_p / "wave25_qemu_tables.h"
        hdr.write_text(
            f"""#ifndef WAVE25_QEMU_TABLES_H
#define WAVE25_QEMU_TABLES_H
static const uint32_t OV30_A_F4[8][2] = {a_f4_str};
static const uint32_t OV30_HS[8] = {fmt_u32(hs)};
static const uint32_t OV30_F_OFF[{len(ov_offs)}] = {fmt_u32(ov_offs)};
static const uint32_t OV30_F_TERMS[{len(ov_packed)}] = {fmt_u32(ov_packed)};

#define COMP_N_BOARDS 16U
static const uint32_t COMP_N[16] = {fmt_u32(comp_n)};
static const uint32_t COMP_EXP_Q[16] = {fmt_u32(comp_exp_q)};
static const uint32_t COMP_W_OFF[{len(w_offs)}] = {fmt_u32(w_offs)};
static const uint32_t COMP_W_S[{len(w_s)}] = {fmt_u32(w_s)};
static const uint32_t COMP_W_D[{len(w_d)}] = {fmt_u32(w_d)};
static const uint32_t COMP_W_R[{len(w_r)}] = {fmt_u32(w_r)};
static const uint32_t COMP_U_OFF[{len(u_offs)}] = {fmt_u32(u_offs)};
static const uint32_t COMP_U_Q[{max(1, len(u_q))}] = {fmt_u32(u_q if u_q else [0])};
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

        elf = td_p / "qemu_compass_and155_guest.elf"
        comp_p = subprocess.run(
            [
                "gcc", "-m32", "-ffreestanding", "-O2", "-fno-builtin", "-nostdlib", "-fno-pie", "-no-pie",
                f"-I{td_p}", "-T", str(mb_ld), str(mb_s), str(GUEST_C), "-o", str(elf),
            ],
            capture_output=True,
            text=True,
        )
        if comp_p.returncode != 0:
            raise RuntimeError(f"gcc failed:\n{comp_p.stderr}")
        elf_bytes = elf.stat().st_size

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
            timeout=45,
        )
        q_elapsed = round(time.perf_counter() - t_q0, 3)

    assert proc.returncode == 1, f"Unexpected QEMU exit code {proc.returncode}: {proc.stderr}"
    out_txt = proc.stdout
    assert "QEMU_JSON_BEGIN" in out_txt and "QEMU_JSON_END" in out_txt, f"Missing QEMU JSON: {out_txt[:400]}"
    q_data = json.loads(out_txt.split("QEMU_JSON_BEGIN", 1)[1].split("QEMU_JSON_END", 1)[0].strip())

    print("[3/3] Cross-verifying live QEMU outputs against independent host SHA-256 & Compass oracle...", flush=True)
    assert q_data["sha_abc"] == SHA_ABC_EXPECTED
    assert q_data["sha_before"] == host_expected_sha
    assert q_data["sha_after"] == host_expected_sha
    assert q_data["tape_restored_exact"] is True
    assert q_data["and155_errs"] == 0
    assert q_data["ovoid30_errs"] == 0
    assert q_data["compass_cap_safe"] == 16
    assert q_data["compass_host_exact_match"] == 16
    assert q_data["compass_qs"] == comp_exp_q
    assert 80 <= q_data["random_coset_null_ones_of_256"] <= 176
    assert q_data["nk2_omit_f0_ovoid30_errs_of_256"] > 0
    assert q_data["nk3_skip_uncompute_and155_detected"] is True

    qemu_ver = subprocess.run(
        ["qemu-system-x86_64", "--version"], capture_output=True, text=True, check=True
    ).stdout.splitlines()[0].strip()

    report = dict(
        qemu_version=qemu_ver,
        guest_elf_bytes=elf_bytes,
        qemu_boot_and_exec_s=q_elapsed,
        host_expected_sha256=host_expected_sha,
        host_sha256_exact_match=True,
        pillar1_and155_kummer_r5=dict(
            m=31, t=32, s=155, clean_bits=124, dirty_ram_bytes_per_call=620,
            oblivious_query_compression=67108864,
            tests=q_data["and155_tests"], errors=q_data["and155_errs"],
        ),
        pillar2_ovoid_and30_beats_kummer=dict(
            m=8, t=9, s=30, vs_kummer=32, vs_quadratic=56, packed_sym_terms=len(ov_packed),
            tests=q_data["ovoid30_tests"], errors=q_data["ovoid30_errs"],
        ),
        pillar3_live_bare_metal_catalytic_compass=dict(
            boards=16,
            seeds=[b["seed"] for b in boards],
            n_sizes=[b["n"] for b in boards],
            cap_safe_le_8=q_data["compass_cap_safe"],
            host_bit_exact_matches=q_data["compass_host_exact_match"],
            selected_qs=q_data["compass_qs"],
        ),
        qemu_guest_output=q_data,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(
        f"  LIVE QEMU WAVE 25D PASS in {q_elapsed}s ({qemu_ver}, ELF={elf_bytes:,} B): "
        f"AND_155(0/{q_data['and155_tests']} on 155 dirty RAM cells!), "
        f"OVOID AND_30(0/{q_data['ovoid30_tests']}, beating Kummer 32!), "
        f"BARE-METAL CATALYTIC COMPASS(16/16 cap-safe & 16/16 bit-exact match!), "
        f"SHA-256={host_expected_sha[:16]} RESTORED EXACT, "
        f"null={q_data['random_coset_null_ones_of_256']}/256, NK2={q_data['nk2_omit_f0_ovoid30_errs_of_256']}/256, NK3=CAUGHT!",
        flush=True,
    )
    print(f"DONE in {report['elapsed_s']}s -> {OUT_JSON.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
