"""Wave 35D: Static Bare-Metal x86 QEMU 10.2.1 -initrd Sky-Piercing Mega-VM Executing ALL THREE Wave 35 Engines Live on Physical Dirty Q32 RAM (Zero Floats/SSE/x87, Zero 64-Bit Div, Zero Compiled-In Tables, Zero Libc, objdump-Audited!).

Boots ONE static freestanding Multiboot x86 ELF kernel (qemu_wave35_sky_vm.c) across THREE independent QEMU 10.2.1
boots with live FIPS 180-4 SHA-256 "abc" self-test, live -initrd packet SHA-256 verification, and exact 4,096-byte
physical dirty Q32 RAM SHA-256 restoration:

  BOOT 1 / OP 1 (Wave 35A Popperian Adaptive Audit + Lookahead + Soft-LLR on Reader 49 Bank):
    Packs 200-arm Neon Minimax Calendar + 16 adaptive Popperian tail ticks + 16 real Reader 49 streams (ALL 4
    exact stress-error streams [26,late], [32,late], [35,outside], [45,outside] + 12 hard nominal-size-7 core
    streams) via -initrd. Verifies 16/16 issued match, 16/16 bit-exact purchase count parity with Python, 100%
    hidden future bits exact, 0/4 stress false alarms, NK3=1, TAPE_RESTORED=1.

  BOOT 2 / OP 2 (Wave 35B Pure-Integer 1,535-Site Kaiser-6 Full-154 Stencils on Study 252 & Study 253 Norm 37):
    Packs all 8 zero-label kaiser_6_full 1,535-site stencils (S, Q, H17, G17, H29, G29, H37, G37 = 12,280 int32
    weights) + the 6 hardest small-anchor-gap levels (2, 26, 43, 48, 57, 68) via -initrd. Executes pure 64-bit
    signed integer multiply-accumulate (ZERO floats, ZERO 64-bit div!) matching exact host Fraction ticks on all
    48/48 checks within 1e-4 (max ~5.3e-5 out of 0.03 tolerance), NK3=1, TAPE_RESTORED=1.

  BOOT 3 / OP 3 (Wave 35C Real Unwrapped SL(7, 2) Catalytic TreeEval H=1..4, b=3 on Raw Dirty RAM):
    Packs H=1..4 (2, 4, 8, 16 leaves) via -initrd. Guest builds the 120-element non-Abelian S_5 group LIVE in RAM,
    compiles core_wall2_harness._tree_node_fn Boolean ANF via GF(2) Mobius transform, and executes all 19,925
    physical SL(7, 2) W_{4r-4} transvections DIRECTLY ON RAW UNMODIFIED PHYSICAL DIRTY RAM tape[0..6] (0 clean
    workspace bits/node, 4/4 exact roots, 26/26 node restores, 0 restore fails, NK3=1, TAPE_RESTORED=1!).

FRAME: bridge
CONSTRUCTION INPUTS: standalone static freestanding Multiboot -initrd kernel qemu_wave35_sky_vm.c (compiled ONCE with gcc -m32 -ffreestanding -O2 -fno-builtin -nostdlib -fno-pie -no-pie -mno-sse -mno-sse2 -mno-mmx -mno-80387 -Wall -Wextra -Werror, objdump-audited for ZERO x87/SSE/64-bit-div symbols!), Wave 35A/B/C JSON exports packed via -initrd
VERIFICATION INPUTS: live in-guest FIPS 180-4 SHA-256 "abc" self-test, -initrd SHA-256 match, pre/post 4,096-byte physical dirty Q32 RAM SHA-256 restoration matching independent host SHA-256 across all 3 QEMU boots, bit-exact OP1/OP2/OP3 parity and NK3=1 kills
CARRIER: phase_cavity
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_qemu_wave35_vm.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31, Q34, and real unwrapped SL(7,2) catalytic TreeEval live in ONE static objdump-audited bare-metal QEMU -initrd kernel on physical dirty Q32 RAM
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bare-metal QEMU -initrd Reader 49 Popperian audit buyer, Kaiser-6 full-154 Picard stencils, and unwrapped SL(7,2) TreeEval
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
GUEST_C = HERE / "qemu_wave35_sky_vm.c"
W35A_JSON = HERE / "compass_reader49_popperian_audit_and_64x_compression_results.json"
W35B_JSON = HERE / "compass_primon252_planck_l1_stencil_and_norm37_transfer_results.json"
W35C_JSON = HERE / "compass_wall2_slm2_honest_falsifier_results.json"
OUT_JSON = HERE / "compass_qemu_wave35_vm_results.json"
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
    st = seed & 0xFFFFFFFF
    cells: List[int] = []
    for _ in range(1024):
        st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
        cells.append(st)
    return hashlib.sha256(struct.pack("<1024I", *cells)).hexdigest()


def _wrap_packet(opcode: int, tape_seed: int, payload: bytes) -> bytes:
    hdr = struct.pack("<8sIIII", b"NEONVM35", 1, opcode, tape_seed, len(payload))
    return hdr + payload


def _pack_signs_2bit(seq: List[int]) -> bytes:
    out = bytearray((len(seq) + 3) // 4)
    for t, v in enumerate(seq):
        code = 1 if v > 0 else (2 if v < 0 else 0)
        out[t >> 2] |= code << ((t & 3) * 2)
    return bytes(out)


def _pack_soft_w_2bit(seq: List[int]) -> bytes:
    out = bytearray((len(seq) + 3) // 4)
    for t, w in enumerate(seq):
        if w == -61:
            code = 1
        elif w == -105:
            code = 2
        else:
            assert w == 0, f"Unexpected soft LLR weight: {w}"
            code = 0
        out[t >> 2] |= code << ((t & 3) * 2)
    return bytes(out)


def build_op1_r49_popperian_packet() -> Tuple[bytes, Dict[str, Any]]:
    w35a = json.loads(W35A_JSON.read_text(encoding="utf-8"))
    cal = w35a["neon_calendar_200_arms"]
    audit_ticks = w35a["adaptive_popperian_audit_ticks"]
    streams = w35a["qemu_op1_export_16_streams"]
    span = len(streams[0]["s16"])  # 2047
    buf = bytearray()
    buf += struct.pack("<IIIIIIII", len(streams), len(cal), span, 256, 32, 5, 4, len(audit_ticks))
    for tk in audit_ticks:
        buf += struct.pack("<H", int(tk))
    buf += bytes(int(a) for a in cal)
    exp_issued = exp_exact = n_stress = 0
    for st in streams:
        is_stress = 1 if st["is_stress"] else 0
        n_stress += is_stress
        exp_issued += int(st["expected_issued"])
        exp_exact += int(st["expected_exact"])
        buf += struct.pack(
            "<BBBBH",
            is_stress,
            int(st["expected_issued"]),
            int(st["expected_exact"]),
            1 if st["is_size7"] else 0,
            int(st["expected_paid"]),
        )
        for v in st["future_signs"]:
            buf += struct.pack("<b", int(v))
        buf += _pack_signs_2bit(st["s16"])
        buf += _pack_signs_2bit(st["s17"])
        buf += _pack_soft_w_2bit(st["w16"])
        buf += _pack_soft_w_2bit(st["w17"])
    pkt = _wrap_packet(1, 0x35013501, bytes(buf))
    return pkt, dict(
        packet_bytes=len(pkt),
        n_streams=len(streams),
        n_stress=n_stress,
        exp_issued=exp_issued,
        exp_exact=exp_exact,
        tape_seed=0x35013501,
    )


def build_op2_kaiser6_packet() -> Tuple[bytes, Dict[str, Any]]:
    w35b = json.loads(W35B_JSON.read_text(encoding="utf-8"))
    exp2 = w35b["qemu_op2_export"]
    st = exp2["stencils_1e6"]
    bi = exp2["biases_1e6"]
    lvls = exp2["levels_6_hardest"]
    keys = ("a", "b", "f17", "g17", "f29", "g29", "f37", "g37")
    tkeys = ("S_ticks", "Q_ticks", "H17_ticks", "G17_ticks", "H29_ticks", "G29_ticks", "H37_ticks", "G37_ticks")
    n_sites = len(st["a"])
    buf = bytearray()
    buf += struct.pack("<IIii", n_sites, len(lvls), int(bi["u_bias"]), int(bi["v_bias"]))
    for k in keys:
        buf += struct.pack(f"<{n_sites}i", *(int(x) for x in st[k]))
    for lv in lvls:
        buf += struct.pack("<I", int(lv["level"]))
        buf += struct.pack("<8q", *(int(lv[tk]) for tk in tkeys))
        buf += struct.pack(f"<{n_sites}i", *(int(y) for y in lv["tape_q20"]))
    pkt = _wrap_packet(2, 0x35023502, bytes(buf))
    return pkt, dict(
        packet_bytes=len(pkt),
        suite_name=exp2["suite_name"],
        n_sites=n_sites,
        n_levels=len(lvls),
        expected_checks=8 * len(lvls),
        tape_seed=0x35023502,
    )


def build_op3_sl7_tree_packet() -> Tuple[bytes, Dict[str, Any]]:
    w35c = json.loads(W35C_JSON.read_text(encoding="utf-8"))
    trees = w35c["qemu_op3_export_treeeval_H1_to_H4"]
    unwrapped = w35c["unwrapped_sl7_treeeval_H1_to_H4"]
    buf = bytearray()
    buf += struct.pack("<I", len(trees))
    for tr in trees:
        leaves = tr["leaves"]
        buf += struct.pack("<BBH", int(tr["height"]), int(tr["expected_root"]), len(leaves))
        buf += bytes(int(v) for v in leaves)
    pkt = _wrap_packet(3, 0x35033503, bytes(buf))
    return pkt, dict(
        packet_bytes=len(pkt),
        n_trees=len(trees),
        expected_nodes=sum(r["nodes_eval"] for r in unwrapped),
        expected_xors=sum(r["sl7_xor_ops"] for r in unwrapped),
        tape_seed=0x35033503,
    )


def run_qemu_boot(elf: Path, pkt_bytes: bytes, pkt_name: str, tape_seed: int) -> Dict[str, Any]:
    pkt_path = elf.parent / pkt_name
    pkt_path.write_bytes(pkt_bytes)
    expected_pkt_sha = hashlib.sha256(pkt_bytes).hexdigest()
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            "qemu-system-x86_64",
            "-machine", "pc",
            "-m", "64M",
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
        timeout=180,
    )
    dt = round(time.perf_counter() - t0, 3)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert "BOOT_NEON_VM_V35" in lines, f"Missing boot banner: {lines}"
    assert "VM_DONE_OK" in lines, f"VM did not finish cleanly: {lines}"

    kv: Dict[str, str] = {}
    op_lines: List[str] = []
    for ln in lines:
        if ln.startswith(("SHA_ABC ", "INITRD_BYTES ", "TAPE_BEFORE ", "TAPE_AFTER ", "TAPE_RESTORED ")):
            k, v = ln.split(" ", 1)
            kv[k] = v.strip()
        elif ln.startswith(("OP1_", "OP2_", "OP3_")):
            op_lines.append(ln)

    assert kv.get("SHA_ABC") == SHA_ABC_EXPECTED
    assert kv.get("INITRD_BYTES") == f"{len(pkt_bytes)} SHA {expected_pkt_sha}"
    exp_tape = _expected_tape_sha(tape_seed)
    assert kv.get("TAPE_BEFORE") == exp_tape
    assert kv.get("TAPE_AFTER") == exp_tape
    assert kv.get("TAPE_RESTORED") == "1"

    return dict(
        elapsed_s=dt,
        initrd_bytes=len(pkt_bytes),
        initrd_sha256=expected_pkt_sha,
        tape_sha256=exp_tape,
        tape_restored=True,
        op_lines=op_lines,
    )


def _parse_kv_line(ln: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for tok in ln.split()[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = int(v)
    return out


def audit_elf_pure_int(elf: Path) -> Dict[str, Any]:
    dis = subprocess.run(["objdump", "-d", str(elf)], capture_output=True, text=True, check=True).stdout
    bad = ("xmm", "ymm", "fld", "fst", "fmul", "fadd", "fdiv", "movss", "movsd", "addss", "addsd", "__udivdi3", "__divdi3", "__umoddi3", "__moddi3")
    hits = [m for m in bad if m in dis]
    assert not hits, f"ELF contains forbidden float/SSE/64-bit-div instructions: {hits}"
    return dict(pure_int_objdump_clean=True, forbidden_hits=hits)


def main() -> None:
    t0 = time.perf_counter()
    workdir = Path(tempfile.mkdtemp(prefix="neon_wave35_vm_", dir=str(_scratch_parent())))
    try:
        mb_entry = workdir / "mb_entry.S"
        mb_link = workdir / "mb_link.ld"
        elf = workdir / "qemu_wave35_sky_vm.elf"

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

        # BOOT 1 / OP 1: Wave 35A Reader 49 Popperian Adaptive Audit + Lookahead + Soft-LLR
        p1, m1 = build_op1_r49_popperian_packet()
        b1 = run_qemu_boot(elf, p1, "pkt_op1_r49_pop.bin", m1["tape_seed"])
        op1 = {ln.split()[0]: _parse_kv_line(ln) for ln in b1["op_lines"]}
        assert op1["OP1_R49_POPPERIAN"]["issued_match"] == m1["n_streams"]
        assert op1["OP1_R49_POPPERIAN"]["paid_match"] == m1["n_streams"]
        assert op1["OP1_R49_POPPERIAN"]["exact_ok"] == m1["exp_exact"]
        assert op1["OP1_R49_POPPERIAN"]["stress_issued"] == 0
        assert op1["OP1_R49_POPPERIAN"]["fut_ok"] == op1["OP1_R49_POPPERIAN"]["fut_tot"] == 128 * m1["exp_issued"]
        assert op1["OP1_R49_POPPERIAN"]["nk3"] == 1

        # BOOT 2 / OP 2: Wave 35B Pure-Integer 1,535-Site Kaiser-6 Full-154 Stencils
        p2, m2 = build_op2_kaiser6_packet()
        b2 = run_qemu_boot(elf, p2, "pkt_op2_kaiser6.bin", m2["tape_seed"])
        op2 = {ln.split()[0]: _parse_kv_line(ln) for ln in b2["op_lines"]}
        assert op2["OP2_KAISER6_STENCIL"]["checks_ok"] == op2["OP2_KAISER6_STENCIL"]["checks_tot"] == m2["expected_checks"]
        assert op2["OP2_KAISER6_STENCIL"]["nk3"] == 1

        # BOOT 3 / OP 3: Wave 35C Real Unwrapped SL(7, 2) Catalytic TreeEval(H=1..4, b=3) on Raw Dirty RAM!
        p3, m3 = build_op3_sl7_tree_packet()
        b3 = run_qemu_boot(elf, p3, "pkt_op3_sl7_tree.bin", m3["tape_seed"])
        op3 = {ln.split()[0]: _parse_kv_line(ln) for ln in b3["op_lines"]}
        assert op3["OP3_SL7_TREE"]["roots_exact"] == m3["n_trees"] == 4
        assert op3["OP3_SL7_TREE"]["nodes"] == op3["OP3_SL7_TREE"]["rest_ok"] == m3["expected_nodes"] == 26
        assert op3["OP3_SL7_TREE"]["rest_fail"] == 0
        assert op3["OP3_SL7_TREE"]["sl7_xors"] == m3["expected_xors"]
        assert op3["OP3_SL7_TREE"]["nk3"] == 1

        elapsed = round(time.perf_counter() - t0, 3)
        payload = dict(
            wave="35D",
            elf_bytes=len(elf_bytes),
            elf_sha256=elf_sha,
            elf_audit=elf_audit,
            boot1_op1_r49_popperian=dict(meta=m1, boot=b1, parsed=op1),
            boot2_op2_kaiser6_stencil=dict(meta=m2, boot=b2, parsed=op2),
            boot3_op3_sl7_tree=dict(meta=m3, boot=b3, parsed=op3),
            all_boots_tape_restored=(b1["tape_restored"] and b2["tape_restored"] and b3["tape_restored"]),
            elapsed_s=elapsed,
        )
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="ascii")

        print("=" * 104)
        print(f"WAVE 35D: STATIC BARE-METAL x86 QEMU 10.2.1 -initrd MEGA-VM (3 LIVE BOOTS, {elapsed}s)")
        print(f"Single static ELF: {len(elf_bytes):,d} bytes | SHA-256: {elf_sha[:16]}... | objdump pure-int CLEAN!")
        print("=" * 104)
        print(f"[BOOT 1 / OP 1: Wave 35A Reader 49 Popperian Audit + 4 Stress Killers + 12 Size-7 | {b1['elapsed_s']}s]")
        for ln in b1["op_lines"]:
            print(f"  {ln}")
        print(f"  TAPE_RESTORED=1 | SHA={b1['tape_sha256'][:16]}...")
        print(f"[BOOT 2 / OP 2: Wave 35B Pure-Int 1,535-Site Kaiser-6 Full-154 Stencils (48/48) | {b2['elapsed_s']}s]")
        for ln in b2["op_lines"]:
            print(f"  {ln}")
        print(f"  TAPE_RESTORED=1 | SHA={b2['tape_sha256'][:16]}...")
        print(f"[BOOT 3 / OP 3: Wave 35C Unwrapped SL(7,2) TreeEval(H=1..4) on Raw Dirty Q32 RAM! | {b3['elapsed_s']}s]")
        for ln in b3["op_lines"]:
            print(f"  {ln}")
        print(f"  TAPE_RESTORED=1 | SHA={b3['tape_sha256'][:16]}...")
        print("=" * 104)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
