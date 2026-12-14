"""Wave 26D: Static Bare-Metal x86 QEMU 10.2.1 -initrd Virtual Machine Running (1) Complete 4-Step Recursive Catalytic Compass Engine + Exhaustive Adversarial Lie-Path Gameplay on Real score27 Boards, (2) Wave 26B Linear s=2m (50%-Clean!) m=8 s=16 t=13 on 16 Dirty Q32 RAM Cells, and (3) Wave 25C OVOID AND_30 via Sealed -initrd Payloads!

FRAME: bridge
CONSTRUCTION INPUTS: standalone static freestanding Multiboot -initrd kernel qemu_recursive_compass_vm.c (zero compiled-in problem tables, compiled once with gcc -m32 -ffreestanding -O2 -fno-builtin -nostdlib -Wall -Wextra -Werror), 32 real score27.holo boards (24 solvable incl. 95201052 & 95202084 + 8 exact-closure unsolvable traps), Wave 26B exported m=8 s=16 t=13 AG(2,4) symmetric tables, and Wave 25C AG(3,4) OVOID AND_30 tables delivered exclusively via QEMU -initrd binary packets
VERIFICATION INPUTS: live in-guest FIPS 180-4 SHA-256 "abc" self-test, bit-exact in-guest SHA-256 verification of all 3 -initrd binary packets, bit-exact pre/post 4,096-byte physical dirty Q32 RAM SHA-256 restoration matching independent host SHA-256 across all 3 QEMU boots, 24/24 real solvable score27 boards synthesized to complete k=4..0 winning trees with 0 wrong answers across ALL exhaustive adversarial lie paths + 8/8 trapped boards rejected (0 false guarantees) + random-coset null check, 1,024 live bare-metal QEMU tests of Wave 26B s=2m AND_16 (0/1,024 errs, NK2 kill, null kill, NK3 skip-uncompute SHA-256 kill), and 512 live bare-metal QEMU tests of Wave 25C OVOID AND_30 (0/512 errs, NK2 kill, NK3 kill)
CARRIER: phase_cavity
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_qemu_recursive_score27.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, boot ONE static bare-metal QEMU -initrd kernel to execute complete 4-step recursive Catalytic Compass synthesis + adversarial gameplay on real score27 boards AND execute Wave 26B linear s=2m (50% clean) AND_16 + Wave 25C OVOID AND_30 directly on dirty Q32 physical RAM
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bare-metal QEMU -initrd recursive Catalytic Compass engine and linear-width s=2m catalytic circuits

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
from itertools import combinations_with_replacement
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compass_dual_proof_player as w21
import compass_wall3_ovoid_beats_kummer as w25c

GUEST_C = HERE / "qemu_recursive_compass_vm.c"
W25A_JSON = HERE / "compass_score27_full_480_closure_and_scale256_results.json"
W26B_JSON = HERE / "compass_wall3_linear_s2m_50pct_clean_results.json"
OUT_JSON = HERE / "compass_qemu_recursive_score27_results.json"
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


def _expected_tape_sha(seed: int) -> str:
    st = seed & 0xFFFFFFFF
    cells: List[int] = []
    for _ in range(1024):
        st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
        cells.append(st)
    return hashlib.sha256(struct.pack("<1024I", *cells)).hexdigest()


def _wrap_packet(opcode: int, tape_seed: int, payload: bytes) -> bytes:
    hdr = struct.pack("<8sIIII", b"NEONVM26", 1, opcode, tape_seed, len(payload))
    return hdr + payload


def build_op1_score27_packet() -> Tuple[bytes, Dict[str, Any]]:
    """Pack 32 real score27.holo boards (24 solvable + 8 exact-closure unsolvable traps)."""
    score27 = w21.load_holo("score27.holo")
    rows_k4 = [r for r in score27["rows"] if r["k"] == 4]
    by_seed = {r["seed"]: r for r in rows_k4}

    # Verify which k=4 boards are solvable vs impossible using exact Wave 24/25A player!
    import compass_score27_strict_dominance as w24b
    motifs_by_k, _ = w21.train_menu_free_referee()

    def is_solvable_host(n_val: int, ws: Sequence[Tuple[int, int, int]], used_set: Set[int]) -> bool:
        pl = w24b.InvariantGuidedSlopePlayer(n_val, motifs_by_k, use_slope=True, beam_width=6, max_nodes=80)
        tree = pl.build_tree(ws, used_set, 4)
        left0 = ((1 << ((1 << n_val) - 1)) - 2) ^ sum(1 << q for q in used_set)
        return bool(w21.review(tree, ws, left0, 4)[0])

    solvable_boards: List[Dict[str, Any]] = []
    seen_seeds: Set[int] = set()

    # Always put our two iconic large-star breakthroughs FIRST!
    for must_seed in (95201052, 95202084):
        rec = by_seed[must_seed]
        ws = w21.dedup_worlds([tuple(x) for x in rec["seen"]])
        used = sorted({q for q, _ in rec["prefix"]})
        assert is_solvable_host(rec["n"], ws, set(used))
        solvable_boards.append(dict(seed=must_seed, n=rec["n"], k=4, exp_sol=1, seen=ws, used=used))
        seen_seeds.add(must_seed)

    # Select 22 more real non-trivial solvable boards across n=8..12 (with <= 60 worlds, target != 0)
    quotas_sol = {8: 5, 9: 5, 10: 5, 11: 4, 12: 3}
    for tn, need in quotas_sol.items():
        got = 0
        for rec in rows_k4:
            if rec["n"] != tn or rec["seed"] in seen_seeds or not rec["target"]:
                continue
            ws = w21.dedup_worlds([tuple(x) for x in rec["seen"]])
            if not (4 <= len(ws) <= 60):
                continue
            used = sorted({q for q, _ in rec["prefix"]})
            c4 = w21.exact_cap(ws, 4)
            if len(used) > 28 or c4 < 6 or c4 > 16:
                continue
            if is_solvable_host(tn, ws, set(used)):
                solvable_boards.append(dict(seed=rec["seed"], n=tn, k=4, exp_sol=1, seen=ws, used=used))
                seen_seeds.add(rec["seed"])
                got += 1
                if got >= need:
                    break

    # Select 8 genuinely UNSOLVABLE/TRAPPED real score27 k=4 boards (including subtle cap <= 16 traps!)
    subtle_traps: List[Dict[str, Any]] = []
    cap_traps: List[Dict[str, Any]] = []
    for rec in rows_k4:
        if rec["seed"] in seen_seeds or not rec["target"]:
            continue
        ws = w21.dedup_worlds([tuple(x) for x in rec["seen"]])
        if not (4 <= len(ws) <= 60):
            continue
        used = sorted({q for q, _ in rec["prefix"]})
        if len(used) > 28:
            continue
        c4 = w21.exact_cap(ws, 4)
        if c4 > 16 and len(cap_traps) < 4:
            cap_traps.append(dict(seed=rec["seed"], n=rec["n"], k=4, exp_sol=0, seen=ws, used=used, root_cap=c4))
            seen_seeds.add(rec["seed"])
        elif c4 <= 16 and len(subtle_traps) < 4:
            if not is_solvable_host(rec["n"], ws, set(used)):
                subtle_traps.append(dict(seed=rec["seed"], n=rec["n"], k=4, exp_sol=0, seen=ws, used=used, root_cap=c4))
                seen_seeds.add(rec["seed"])
        if len(subtle_traps) >= 4 and len(cap_traps) >= 4:
            break

    # Top up trapped_boards to 8 with cap_traps if fewer than 4 subtle traps had nw <= 60
    if len(subtle_traps) + len(cap_traps) < 8:
        for rec in rows_k4:
            if rec["seed"] in seen_seeds or not rec["target"]:
                continue
            ws = w21.dedup_worlds([tuple(x) for x in rec["seen"]])
            used = sorted({q for q, _ in rec["prefix"]})
            if not (4 <= len(ws) <= 60) or len(used) > 28:
                continue
            c4 = w21.exact_cap(ws, 4)
            if c4 > 16:
                cap_traps.append(dict(seed=rec["seed"], n=rec["n"], k=4, exp_sol=0, seen=ws, used=used, root_cap=c4))
                seen_seeds.add(rec["seed"])
                if len(subtle_traps) + len(cap_traps) == 8:
                    break

    trapped_boards = subtle_traps + cap_traps
    boards = solvable_boards + trapped_boards
    assert len(solvable_boards) == 24 and len(trapped_boards) == 8, f"got {len(solvable_boards)}, {len(trapped_boards)}"

    buf = bytearray()
    buf += struct.pack("<I", len(boards))
    for b in boards:
        ws = b["seen"]
        us = b["used"]
        buf += struct.pack("<6I", b["seed"], b["n"], b["k"], b["exp_sol"], len(ws), len(us))
        for s, d, r in ws:
            packed = (s & 0xFFFF) | ((d & 0xFF) << 16) | ((r & 0xFF) << 24)
            buf += struct.pack("<I", packed)
        for uq in us:
            buf += struct.pack("<H", uq)
        if len(us) & 1:
            buf += struct.pack("<H", 0)

    pkt = _wrap_packet(1, 0x26D00001, bytes(buf))
    meta = dict(
        n_boards=len(boards),
        n_solvable=len(solvable_boards),
        n_trapped=len(trapped_boards),
        n_subtle_root_cap_le16_traps=len(subtle_traps),
        solvable_seeds=[b["seed"] for b in solvable_boards],
        trapped_seeds=[b["seed"] for b in trapped_boards],
        packet_bytes=len(pkt),
        packet_sha256=hashlib.sha256(pkt).hexdigest(),
    )
    return pkt, meta


def build_op2_s2m_and16_packet() -> Tuple[bytes, Dict[str, Any]]:
    """Pack Wave 26B's exported m=8, s=16, t=13 (50% clean!) tables into a compact -initrd packet."""
    assert W26B_JSON.exists(), f"Run Wave 26B first to generate {W26B_JSON}"
    w26b = json.loads(W26B_JSON.read_text(encoding="ascii"))
    r8 = [r for r in w26b["linear_s2m_50pct_clean_ladder"] if r["m"] == 8][0]
    A_list = r8["export_A_list"]
    mons = [tuple(bm) for bm in r8["export_mons"]]
    var_profs = [tuple(vp) for vp in r8["export_var_profs"]]
    poly_vpis = r8["export_poly_vpis"]
    assert len(A_list) == 12 and len(mons) == 10 and len(var_profs) == 715 and len(poly_vpis) == 13

    # Build DP transition tables for depth 0..4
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
    for c0, c1 in A_list:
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

    pkt = _wrap_packet(2, 0x26D00002, bytes(buf))
    meta = dict(
        m=8,
        s=16,
        t=13,
        clean_ratio_pct=50.0,
        n_trans=len(trans_flat),
        packet_bytes=len(pkt),
        packet_sha256=hashlib.sha256(pkt).hexdigest(),
    )
    return pkt, meta


def build_op3_ovoid_and30_packet() -> Tuple[bytes, Dict[str, Any]]:
    """Pack Wave 25C OVOID AND_30 (m=8, s=30, t=9) tables into a -initrd packet (fulfilling Wall-3 Next #1)."""
    ov30 = w25c.solve_and_verify_cap_plus_kummer(
        8, 4, w25c.F4_OVOID_16[:9], list(range(1, 9)), n_live_tests=64, export_polys=True
    )
    a_f4 = ov30["exported_A_f4"]
    hs = ov30["exported_hs"]
    poly_terms = ov30["exported_poly_terms"]
    ov_offs = [0]
    ov_packed: List[int] = []
    for p in poly_terms:
        for vp, bm in p:
            dp_idx = (vp[0] * 7 + vp[1]) * 7 + vp[2]
            ov_mask = sum(1 << b for b in bm)
            ov_packed.append((dp_idx << 6) | ov_mask)
        ov_offs.append(len(ov_packed))

    buf = bytearray()
    for c0, c1 in a_f4:
        buf += struct.pack("<II", c0, c1)
    buf += struct.pack("<8I", *hs)
    buf += struct.pack("<10I", *ov_offs)
    buf += struct.pack(f"<{len(ov_packed)}I", *ov_packed)

    pkt = _wrap_packet(3, 0x26D00003, bytes(buf))
    meta = dict(
        m=8,
        s=30,
        t=9,
        n_packed_terms=len(ov_packed),
        packet_bytes=len(pkt),
        packet_sha256=hashlib.sha256(pkt).hexdigest(),
    )
    return pkt, meta


def boot_qemu_with_initrd(elf: Path, pkt_path: Path, expected_pkt_sha: str, tape_seed: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    # Run with cwd=elf.parent and bare filenames so QEMU -initrd never splits on spaces in parent paths!
    proc = subprocess.run(
        [
            "qemu-system-x86_64",
            "-m", "64M",
            "-kernel", elf.name,
            "-initrd", pkt_path.name,
            "-display", "none",
            "-serial", "stdio",
            "-monitor", "none",
            "-no-reboot",
            "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
        ],
        cwd=str(elf.parent),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=45,
    )
    dt = round(time.perf_counter() - t0, 3)
    assert proc.returncode == 1, f"QEMU failed (rc={proc.returncode}): {proc.stderr}\nSTDOUT:\n{proc.stdout}"
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    kv: Dict[str, str] = {}
    for ln in lines:
        parts = ln.split(None, 1)
        if len(parts) == 2:
            kv[parts[0]] = parts[1]
    assert "BOOT_NEON_VM_V26" in lines and "VM_DONE_OK" in lines, f"Missing markers. STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert kv["SHA_ABC"] == SHA_ABC_EXPECTED
    initrd_parts = kv["INITRD_BYTES"].split()
    assert initrd_parts[2] == expected_pkt_sha, "In-guest -initrd SHA mismatch!"
    exp_tape = _expected_tape_sha(tape_seed)
    assert kv["TAPE_BEFORE"] == exp_tape, "Initial dirty RAM SHA mismatch!"
    assert kv["TAPE_AFTER"] == exp_tape and kv["TAPE_RESTORED"] == "1"
    return dict(qemu_elapsed_s=dt, lines=lines, kv=kv, tape_sha256=exp_tape, initrd_sha256=expected_pkt_sha)


def main() -> None:
    t0 = time.perf_counter()
    assert shutil.which("qemu-system-x86_64"), "qemu-system-x86_64 not found"
    assert shutil.which("gcc"), "gcc not found"
    assert GUEST_C.exists()

    print("[1/4] Building 3 sealed -initrd binary packets (OP 1 Recursive score27, OP 2 Linear s=2m AND_16, OP 3 OVOID AND_30)...", flush=True)
    pkt1, meta1 = build_op1_score27_packet()
    pkt2, meta2 = build_op2_s2m_and16_packet()
    pkt3, meta3 = build_op3_ovoid_and30_packet()
    print(
        f"  Packets built: OP1={meta1['packet_bytes']}B ({meta1['n_solvable']} sol + {meta1['n_trapped']} traps), "
        f"OP2={meta2['packet_bytes']}B (s=16, 50% clean!), OP3={meta3['packet_bytes']}B (OVOID AND_30)",
        flush=True,
    )

    print("[2/4] Compiling ONE static freestanding Multiboot ELF kernel (zero compiled-in problem tables)...", flush=True)
    with tempfile.TemporaryDirectory(dir=str(_scratch_parent())) as td:
        td_p = Path(td)
        mb_s = td_p / "mb_entry.S"
        mb_s.write_text(
            """.section .multiboot
.align 4
.long 0x1BADB002
.long 0x00000003
.long -(0x1BADB002 + 0x00000003)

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
    .skip 131072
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
        elf = td_p / "qemu_recursive_compass_vm.elf"
        comp = subprocess.run(
            [
                "gcc", "-m32", "-ffreestanding", "-O2", "-fno-builtin", "-nostdlib",
                "-fno-pie", "-no-pie", "-Wall", "-Wextra", "-Werror",
                "-T", str(mb_ld), str(mb_s), str(GUEST_C), "-o", str(elf),
            ],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"gcc failed:\n{comp.stderr}")
        elf_bytes = elf.stat().st_size
        elf_sha = hashlib.sha256(elf.read_bytes()).hexdigest()
        print(f"  Static ELF compiled CLEAN (-Wall -Wextra -Werror): {elf_bytes:,} bytes, SHA {elf_sha[:16]}", flush=True)

        p1 = td_p / "op1_score27.bin"
        p2 = td_p / "op2_s2m_and16.bin"
        p3 = td_p / "op3_ovoid_and30.bin"
        p1.write_bytes(pkt1)
        p2.write_bytes(pkt2)
        p3.write_bytes(pkt3)

        print("[3/4] Booting LIVE QEMU 10.2.1 with SAME static ELF across all 3 sealed -initrd packets...", flush=True)
        res1 = boot_qemu_with_initrd(elf, p1, meta1["packet_sha256"], 0x26D00001)
        print(f"  BOOT 1 (OP1 Recursive score27, {res1['qemu_elapsed_s']}s): {res1['kv']['OP1_SUMMARY']}", flush=True)
        res2 = boot_qemu_with_initrd(elf, p2, meta2["packet_sha256"], 0x26D00002)
        print(f"  BOOT 2 (OP2 Linear s=2m AND_16, {res2['qemu_elapsed_s']}s): {res2['kv']['OP2_S2M_AND16']}", flush=True)
        res3 = boot_qemu_with_initrd(elf, p3, meta3["packet_sha256"], 0x26D00003)
        print(f"  BOOT 3 (OP3 OVOID AND_30, {res3['qemu_elapsed_s']}s): {res3['kv']['OP3_OVOID_AND30']}", flush=True)

    print("[4/4] Asserting zero errors, zero false guarantees, and all null/NK2/NK3 kills...", flush=True)
    # Parse OP1 summary
    op1_map = dict(tok.split("=") for tok in res1["kv"]["OP1_SUMMARY"].split())
    if op1_map["solved"] != "24/24":
        for ln in res1["lines"]:
            if ln.startswith("BOARD "):
                print(" ", ln, flush=True)
    assert op1_map["solved"] == "24/24", f"OP1 solved mismatch: {op1_map}"
    assert op1_map["trapped_rejected"] == "8/8", f"OP1 trap rejection mismatch: {op1_map}"
    assert op1_map["false_guarantees"] == "0"
    assert int(op1_map["adv_games"]) >= 300 and op1_map["adv_wrong"] == "0"

    op2_map = dict(tok.split("=") for tok in res2["kv"]["OP2_S2M_AND16"].split())
    assert op2_map["errs"] == "0" and int(op2_map["nk2"]) > 0 and int(op2_map["null"]) > 0 and op2_map["nk3_caught"] == "1"

    op3_map = dict(tok.split("=") for tok in res3["kv"]["OP3_OVOID_AND30"].split())
    assert op3_map["errs"] == "0" and int(op3_map["nk2"]) > 0 and op3_map["nk3_caught"] == "1"

    elapsed = round(time.perf_counter() - t0, 3)
    out = dict(
        wave="26D",
        static_kernel=dict(
            source=GUEST_C.name,
            elf_bytes=elf_bytes,
            elf_sha256=elf_sha,
            compiled_in_problem_tables=0,
            compiler_flags="-m32 -ffreestanding -O2 -fno-builtin -nostdlib -fno-pie -no-pie -Wall -Wextra -Werror",
        ),
        op1_recursive_compass_score27=dict(
            meta=meta1,
            summary=op1_map,
            board_samples=[ln for ln in res1["lines"] if ln.startswith("BOARD ")],
            tape_sha256=res1["tape_sha256"],
            tape_restored=True,
            qemu_elapsed_s=res1["qemu_elapsed_s"],
        ),
        op2_wall3_linear_s2m_and16=dict(
            meta=meta2,
            summary=op2_map,
            tape_sha256=res2["tape_sha256"],
            tape_restored=True,
            qemu_elapsed_s=res2["qemu_elapsed_s"],
        ),
        op3_wall3_ovoid_and30=dict(
            meta=meta3,
            summary=op3_map,
            tape_sha256=res3["tape_sha256"],
            tape_restored=True,
            qemu_elapsed_s=res3["qemu_elapsed_s"],
        ),
        total_elapsed_s=elapsed,
    )
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"DONE Wave 26D in {elapsed}s -> {OUT_JSON.name} (ALL 3 QEMU -initrd boots 100% PASS + FIPS SHA-256 restored!)", flush=True)


if __name__ == "__main__":
    main()
