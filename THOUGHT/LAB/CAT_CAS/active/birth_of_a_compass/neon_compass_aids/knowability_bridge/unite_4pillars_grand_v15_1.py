#!/usr/bin/env python3
"""V15.1 modular kernel, revision 2. Native build and deterministic lab controls.

FRAME: readout (OFF-FRAME, regression measurements)
MOONSHOT_BRANCH: V15.1 hardening
CORE_TARGET: verifiable guest execution and restoration
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4096 dirty words with a separate eight-word bus
TAPE-NATIVE LOOP: borrow, disturb, recover, undo and verify
REPRO: python -B -W error unite_4pillars_grand_v15_1.py with managed TMPDIR
HARDWARE DEPENDENCY: none beyond QEMU/KVM
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import time
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import z3

BRIDGE = Path(__file__).resolve().parent
CAT_CAS = BRIDGE.parents[3]
LAB = CAT_CAS.parent
REPO = CAT_CAS.parents[2]
V11_DIR = BRIDGE / "v11_modular_core"
# The historical JSON is a reference, never a default output destination.
SCRATCH: Path | None = None
OUT_JSON: Path | None = None
V10_C_SRC = BRIDGE / "holo_qemu_unified_4pillar_vm_v10.c"
V10_EXPECTED_SHA = "b6717206614077cb"

for _p in (
    BRIDGE, V11_DIR, CAT_CAS, LAB,
    CAT_CAS / "active/c_wall_4_weak_eth",
    CAT_CAS / "active/c_wall_1_stconn/moonshot_core",
    BRIDGE.parent / "blind_bridge_suite_v5",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _lib import holo_schema  # type: ignore  # noqa: E402
import unite_compass_eigen_holo_qemu as u1  # type: ignore  # noqa: E402
import unite_4pillars_grand_v3 as u3  # type: ignore  # noqa: E402
import unite_4pillars_grand_v11 as u11  # type: ignore  # noqa: E402
import unite_4pillars_grand_v12 as u12  # type: ignore  # noqa: E402

CFLAGS_V151 = [
    "-m32", "-ffreestanding", "-O2", "-fno-builtin", "-nostdlib",
    "-fno-pie", "-no-pie", "-fno-stack-protector",
    "-mno-sse", "-mno-sse2", "-mno-mmx", "-mno-80387",
    "-Wall", "-Wextra", "-Werror",
]


def prepare_run() -> Path:
    global SCRATCH, OUT_JSON
    if not __debug__ or not sys.dont_write_bytecode:
        raise RuntimeError("Use python -B without -O")
    scratch = Path(os.environ["TMPDIR"]).resolve(strict=True)
    fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", scratch], text=True).strip()
    if scratch.name != "payload" or "Scratch" not in scratch.parts or fs in ("tmpfs", "ramfs", ""):
        raise RuntimeError("Set TMPDIR to a managed disk-backed Scratch payload")
    SCRATCH = Path(tempfile.mkdtemp(prefix="v151_", dir=scratch))
    OUT_JSON = SCRATCH / "results.json"
    os.nice(15)
    subprocess.run(["ionice", "-c", "3", "-p", str(os.getpid())], check=True)
    return SCRATCH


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


def run_kvm_raw_pkt(
    elf: Path, pkt: bytes, tag: str, core_id: int = 0, expect_exit_ok: bool = True, timeout_s: int = 90
) -> Dict[str, Any]:
    if not __debug__:
        raise RuntimeError("Receipt verification requires Python without -O")
    if SCRATCH is None:
        prepare_run()
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", tag):
        raise ValueError("Invalid run tag")
    work = SCRATCH / "boots"
    work.mkdir(parents=True, exist_ok=True)
    initrd = work / f"{tag}.holo.bin"
    serial = work / f"{tag}.serial.txt"
    if serial.exists():
        raise FileExistsError(serial)
    with initrd.open("xb") as packet:
        packet.write(pkt)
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
    dt = round(time.perf_counter() - t0, 3)
    raw = serial.read_text(encoding="ascii", errors="replace") if serial.exists() else ""
    if expect_exit_ok:
        assert proc.returncode == 1, f"{tag} rc={proc.returncode}: {raw[:300]} {proc.stderr[:200]}"
    assert "QEMU_JSON_BEGIN" in raw and "QEMU_JSON_END" in raw, f"{tag} missing JSON (rc={proc.returncode}): {raw[:300]}"
    # Extract STAGE_JSON blocks (inside OP 18 / OP 44) and outer QEMU_JSON blocks
    stages = [json.loads(b.split("STAGE_JSON_END", 1)[0].strip()) for b in raw.split("STAGE_JSON_BEGIN")[1:] if "STAGE_JSON_END" in b]
    blocks = raw.split("QEMU_JSON_BEGIN")[1:]
    parsed = [json.loads(b.split("QEMU_JSON_END", 1)[0].strip()) for b in blocks if "QEMU_JSON_END" in b]
    if len(parsed) != 1 or raw.count("QEMU_JSON_BEGIN") != raw.count("QEMU_JSON_END") or (
        len(stages) != raw.count("STAGE_JSON_BEGIN") or len(stages) != raw.count("STAGE_JSON_END")
    ):
        raise ValueError(f"Unexpected receipt framing for {tag}")
    return {"tag": tag, "core": core_id % 12, "rc": proc.returncode, "vm_s": dt, "data": parsed[-1], "stages": stages, "all_json": parsed}


def verify_cnf(payload, result):
    """Validate certificates against the input clauses, independently of elimination."""
    n = struct.unpack_from("<I", payload, 8)[0]
    clauses = list(struct.iter_unpack("4B", payload[20:]))
    if result["verdict"] == "SAT":
        words = result["witness_words"]
        assert len(words) == (n+31)//32 and not result["parity_unsat"]
        assert all(type(w) is int and 0 <= w <= 0xffffffff for w in words)
        assert words[0] == result["sol_w0"] and result["full_cnf_unsat"] == 0
        x = sum(w << (32*i) for i, w in enumerate(words))
        assert x < 1 << n
        assert all(any(((x >> v) ^ (m >> j)) & 1 for j, v in enumerate((a, b, c)))
                   for a, b, c, m in clauses)
    elif result["verdict"] == "UNSAT":
        assert result["parity_unsat"] and result["full_cnf_unsat"] is None
        by_triple = {}
        for a, b, c, m in clauses:
            order = sorted((v, (m >> j) & 1) for j, v in enumerate((a, b, c)))
            key = tuple(v for v, _ in order)
            by_triple.setdefault(key, set()).add(sum(bit << j for j, (_, bit) in enumerate(order)))
        folded = 0
        for a, b, c, rhs in result["contradiction_rows"]:
            assert a < b < c < n and rhs in (0, 1)
            assert {v for v in range(8) if v.bit_count() % 2 != rhs} <= by_triple[a, b, c]
            folded ^= (1 << a) ^ (1 << b) ^ (1 << c) ^ (rhs << n)
        assert folded == 1 << n
    else:
        assert result["verdict"] == "UNKNOWN" and not result["parity_unsat"]


def verify_factors(payload, msg):
    """Recreate every rounded coefficient and all four trajectories from packet bytes."""
    def matrix(off, rows, cols):
        return np.frombuffer(payload, "<i2", rows*cols, offset=off).astype(np.int64).reshape(rows, cols)

    w = matrix(16, 32, 32)
    a, b, x = matrix(4112, 6, 32), matrix(4496, 32, 6), matrix(4880, 4, 32)
    err = ((b @ a + 2048) >> 12) - w
    check = msg["factor_check"]
    assert check["rounded_weight_sse_q24"] == int((err**2).sum())
    assert check["weight_energy_q24"] == int((w**2).sum())
    assert check["rounded_weights_exact"] == (not err.any())
    assert check["max_weight_error_q12"] == int(abs(err).max())
    projected = (((x @ a.T + 2048) >> 12) @ b.T + 2048) >> 12
    dense = (x @ w.T + 2048) >> 12
    fallback = sum(int((row != ref).any()) << i for i, (row, ref) in
                   enumerate(zip(projected, dense, strict=True)))
    assert msg["factored_causal"]["independent_inputs"] is True
    assert msg["factored_causal"]["max_dense_err_q12"] == int(abs(projected-dense).max())
    assert check["probe_outputs_exact"] == (fallback == 0)
    assert check["dense_fallback_mask"] == fallback
    assert check["unguarded_sha256"] == hashlib.sha256(projected.astype("<i4").tobytes()).hexdigest()
    assert check["selected_sha256"] == hashlib.sha256(dense.astype("<i4").tobytes()).hexdigest()
    assert msg["dpr_kernel_recomputed"]["diagnostic_only"] is True
    for mode in ("independent", "feedback"):
        trace = msg["first_step_flip"][mode]
        digests, failed = [], False
        for arm in range(2):
            digests.append([])
            for step in range(4):
                src = y if mode == "feedback" and step else x[step]
                factor = a.copy()
                if arm and not step:
                    factor[0, 0] ^= 64
                z = (factor @ src + 2048) >> 12
                y = (b @ z + 2048) >> 12
                if (y < -(1 << 31)).any() or (y >= 1 << 31).any():
                    failed = True
                    break
                digests[arm].append(hashlib.sha256(y.astype("<i4").tobytes()).hexdigest())
        if failed:
            assert trace == {"valid": False, "reason": "feedback_range"}
        else:
            mask = sum((a1 != a2) << i for i, (a1, a2) in enumerate(zip(*digests, strict=True)))
            assert trace == dict(valid=True, changed_mask=mask, step_sha256=digests)
    # Independently advance only the dense reference. An exact guard must
    # supply that same row to *both* paths at every subsequent step.
    src = x[0]
    proposals, references = [], []
    guarded_mask = 0
    for step in range(4):
        proposal = (b @ ((a @ src + 2048) >> 12) + 2048) >> 12
        reference = (w @ src + 2048) >> 12
        for vector in (proposal, reference):
            if (vector < -(1 << 31)).any() or (vector >= 1 << 31).any():
                raise ValueError("OP57 guarded feedback overflow")
        guarded_mask |= int((proposal != reference).any()) << step
        proposals.append(proposal.astype("<i4").tobytes())
        references.append(reference.astype("<i4").tobytes())
        src = reference
    guard = dict(dense_steps=4, factored_steps=4, dense_fallback_mask=guarded_mask,
                 factored_step_sha256=[hashlib.sha256(row).hexdigest() for row in proposals],
                 selected_step_sha256=[hashlib.sha256(row).hexdigest() for row in references],
                 selected_sha256=hashlib.sha256(b"".join(references)).hexdigest())
    if msg.get("guarded_feedback") != guard:
        raise ValueError("OP57 guarded feedback mismatch")
    draft = struct.unpack_from("<4I", payload, len(payload)-224)
    target_ids = struct.unpack_from("<4I", payload, len(payload)-208)
    prefix = next((j for j in range(4) if draft[j] != target_ids[j]), 4)
    assert msg["mtp_partial_rollback"] == dict(accepted_prefix=prefix, prefix_sha_exact=True)
    r = msg["primon_receiver_solve"]
    values = r["solution"]
    assert len(values) == 8 and all(0 <= x < 65521 for x in values)
    assert r["solved"] and r["final_verified_rows"] == 8 and r["p0"] == values[0]
    system = struct.unpack_from("<64H", payload, len(payload)-192)
    target = struct.unpack_from("<8H", payload, len(payload)-64)
    fault, = struct.unpack_from("<I", payload, 12)
    failures = sum(system[8*i+fault] % 65521 != 0 for i in range(8)) if fault < 8 else 0
    assert r["fallback_applied"] == bool(failures) and r["fallback_rows"] == failures
    assert r["verified_rows"] == 8-failures
    if failures:
        assert values == [v % 65521 for v in struct.unpack_from("<8H", payload, len(payload)-48)]
    for i in range(8):
        assert sum(system[8*i+j]*values[j] for j in range(8)) % 65521 == target[i] % 65521


def verify_votes(payload, msg):
    """Independently check the four public T582 consistency results."""
    magic, *fields = struct.unpack_from("<6I", payload)
    roster, epoch = set(fields[:3]), fields[4]
    assert magic == 0x32383554 and len(roster) == 3 and 0 not in roster and fields[3] and epoch
    assert len(payload) == 1060 and msg["vote_format"] == "T582"
    rounds = []
    for r in range(4):
        votes = [payload[28+r*180+i*60:28+r*180+(i+1)*60] for i in range(3)]
        members = set()
        valid = True
        for vote in votes:
            node, stamp, invariant = struct.unpack_from("<IIi", vote)
            members.add(node)
            valid &= stamp == epoch and invariant > 0 and vote[12:28] == votes[0][12:28]
            pre = payload[:28] + struct.pack("<I", r) + vote[:28]
            valid &= hashlib.sha256(pre).digest() == vote[28:]
        rounds.append(int(valid and members == roster))
    assert msg["identity_authenticated"] is False and msg["consensus_rounds"] == rounds


def verify_receipt(res, pkt, opcode, seed, holo_sha, logical_ids=None):
    """Check packet binding and completion separately from restoration."""
    def require(condition, reason):
        if not condition:
            raise ValueError(f"{res['tag']}: {reason}")

    def accepted(msg):
        return not ("error" in msg or msg.get("rejected") or msg.get("tamper_rejected") or
                    msg.get("ok") is False or msg.get("accepted") is False or
                    msg.get("parent_seal_verified") is False)

    if not __debug__:
        raise RuntimeError("Receipt verification requires Python without -O")
    logical_ids = logical_ids or {}
    d = res["data"]
    initrd = hashlib.sha256(pkt).hexdigest()
    full = expected_tape_sha(seed)
    require(res["rc"] == 1 and d.get("mb_magic_ok") is True and accepted(d), "guest refusal")
    require(d.get("opcode") == opcode and d.get("initrd_sha256") == initrd and
            d.get("holo_json_sha256") == holo_sha, "packet mismatch")
    require(d.get("sha_tape_before") == d.get("sha_tape_after") == full and
            d.get("tape_restored_exact") is True, "outer tape mismatch")
    if opcode == 56:
        verify_cnf(pkt[64:], d["hybrid_gf2_probsat"])
    if opcode == 57:
        verify_factors(pkt[64:], d)
    if opcode == 58:
        verify_votes(pkt[64:], d)
    if opcode not in (18, 44):
        require(not res["stages"], "unexpected nested output")
        return
    require(d.get("preflight_ok") is True and d.get("completed") is True and
            d.get("leaf_refused") is False and d.get("bus_mask_violation") is False,
            "incomplete program")
    body = pkt[64:]
    if opcode == 18:
        count, = struct.unpack_from("<I", body)
        require(count == d["stages_ok"] == d["stages_restored"] == d["n_stages"] and
                not d["stopped_on_dirty_stage"], "stage count")
        ops, pos, leaf_data = [], 4, []
        for _ in range(count):
            op, size = struct.unpack_from("<2I", body, pos)
            ops.append(op)
            leaf_data.append(body[pos+8:pos+8+size])
            pos += 8 + ((size + 3) & ~3)
        require(pos == len(body) and ops == d["stage_opcodes"], "stage order")
    else:
        _, _, n, limit, cur, _ = struct.unpack_from("<II4H", body)
        count = d["nodes_executed"]
        require(0 < count <= limit and count == d["nodes_restored"] and
                not d["step_cap_hit"] and not d["stopped_on_dirty_node"], "route incomplete")
        require(all(len(d[k]) == count for k in ("executed_nodes", "executed_opcodes",
                    "branch_decisions", "step_bus_snapshots")), "incomplete trace")
        ops, leaf_data = [], []
        for i in range(count):
            require(cur < n and cur == d["executed_nodes"][i], "wrong successor")
            op, off, size, mask, val, kind, slot, shift, yes, no = struct.unpack_from(
                "<5I5B", body, 16 + 32*cur)
            v = (d["step_bus_snapshots"][i][slot] >> shift) & mask
            taken = (True, v == val, v >= val, v < val, bool(v & val), v != val)[kind]
            require(d["branch_decisions"][i] == int(taken), "wrong branch")
            cur = yes if taken else no
            ops.append(op)
            start = 16 + 32*n + off
            leaf_data.append(body[start:start+size])
        require(cur == 255 and ops == d["executed_opcodes"], "missing halt")
    snapshots = d["stage_bus_snapshots" if opcode == 18 else "step_bus_snapshots"]
    require(len(snapshots) == count and snapshots[-1] == d["final_bus"], "missing bus snapshot")
    expected = [(i, op, data) for i, (op, data) in enumerate(zip(ops, leaf_data, strict=True))
                if op != 0xfffffffe]
    require(len(expected) == len(res["stages"]), "missing leaf receipt")
    work = expected_tape_sha(seed, 4000)
    # Rebuild the guest chain from the verified packet and the complete
    # committed trace, including IR branch-only nodes with no leaf record.
    chain = bytes.fromhex(full)
    for i, (op, bus) in enumerate(zip(ops, snapshots, strict=True)):
        require(len(bus) == 8 and all(type(v) is int and 0 <= v <= 0xffffffff for v in bus),
                "malformed bus snapshot")
        if opcode == 18:
            head, tail = struct.pack("<II", i, op), b""
        else:
            node = d["executed_nodes"][i]
            head = struct.pack("<4BI", i, node, d["branch_decisions"][i], 1, op)
            tail = body[16+32*node+23:16+32*node+25] + bytes(2)
            if op == 0xfffffffe:
                require(bus == (snapshots[i-1] if i else [0]*8), "branch changed bus")
        chain = hashlib.sha256(chain + head + bytes.fromhex(work) + struct.pack("<8I", *bus) + tail).digest()
    field = "in_guest_chain_sha256" if opcode == 18 else "in_guest_ir_trace_sha256"
    require(d.get(field) == chain.hex(), "trace hash mismatch")
    recovery = None
    for (i, op, data), child in zip(expected, res["stages"], strict=True):
        require(accepted(child) and child.get("opcode") == logical_ids.get(op, op) and
                child.get("initrd_sha256") == initrd, "leaf refused or misrouted")
        require(child.get("tape_restored_exact") is True and
                child.get("sha_tape_before") == child.get("sha_tape_after"), "leaf restoration")
        if op in logical_ids:
            # Bound leaves hash the entire tape, including the last committed bus.
            bus = snapshots[i-1] if i else [0]*8
            state, words = seed, []
            for j in range(4096):
                state = (state * 1664525 + 1013904223) & 0xffffffff
                words.append(state ^ (bus[j-4000] if 4000 <= j < 4008 else 0))
            before = hashlib.sha256(struct.pack("<4096I", *words)).hexdigest()
            rows = child["rows"]
            require(snapshots[i] == bus and child["accepted"] is True and
                    child["sha_tape_before"] == before and len(rows) == struct.unpack_from("<I", data, 8)[0]
                    and all(row["index"] == k and row["closed"] == before for k, row in enumerate(rows)),
                    "bound leaf hash, row count or bus mismatch")
        else:
            require(child.get("sha_tape_before") == work, "leaf hash extent")
            if op == 55:
                mode, = struct.unpack_from("<I", data, 4)
                if mode == 0:
                    trigger = child["cybernetic_flinch"]
                    require(trigger["rollback_sha_exact"], "failed prefix rollback")
                    recovery = None
                    if trigger["triggered"]:
                        n = trigger["flinch_tick"]
                        require(0 <= n < 16 and snapshots[i][6:8] == [0xF11C0001, n], "alert mismatch")
                        recovery = data[544:544+4*n]
                elif mode == 2:
                    require(recovery is not None and child["prefix_length"]*4 == len(recovery) and
                            child["prefix"] == [v for v, in struct.iter_unpack("<I", recovery)] and
                            child["prefix_sha256"] == hashlib.sha256(recovery).hexdigest(),
                            "prefix does not match interrupted input")
                    recovery = None
                else:
                    recovery = None
            if op == 56:
                verify_cnf(data, child["hybrid_gf2_probsat"])
            if op == 58:
                verify_votes(data, child)
            if op == 57:
                verify_factors(data, child)


def run_kvm_checked(elf: Path, opcode: int, payload: bytes, seed: int, tag: str, core_id: int = 0) -> Dict[str, Any]:
    pkt, _, holo_sha = pack_holo_pkt(opcode, payload, seed, tag)
    res = run_kvm_raw_pkt(elf, pkt, tag, core_id=core_id)
    verify_receipt(res, pkt, opcode, seed, holo_sha)
    return res


def run_attested_vote(elf, payload, seed, tag, *, keys, signatures, challenge, epoch, round_index):
    """Require all three enrolled signers on a single round before publishing it.

    keys is the caller's independent roster of node ID to raw Ed25519 public
    key. The caller supplies a fresh challenge per decision. No key, trust
    list or freshness assertion is imported from the guest packet.
    """
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    payload = bytes(payload)
    challenge = bytes(challenge)
    if len(payload) != 1060 or len(challenge) != 32 or round_index not in range(4):
        raise ValueError("Invalid vote envelope")
    magic, a, b, c, _, stamp = struct.unpack_from("<6I", payload)
    if (magic != 0x32383554 or not epoch or stamp != epoch or 0 in keys or len(keys) != 3 or
            set(keys) != {a, b, c} or set(signatures) != set(keys) or len(set(keys.values())) != 3):
        raise ValueError("Unexpected enrollment or epoch")
    for node, key in keys.items():
        signed = b"T582/attest/v1" + challenge + struct.pack("<II", round_index, node) + payload
        Ed25519PublicKey.from_public_bytes(key).verify(signatures[node], signed)
    result = run_kvm_checked(elf, 58, payload, seed, tag)
    if not result["data"]["consensus_rounds"][round_index]:
        raise ValueError("Attested round failed guest consistency")
    # This separate result covers only the selected round. The guest is unmodified.
    return dict(verified_signers=sorted(keys), epoch=epoch, round_index=round_index,
                packet=result["data"]["initrd_sha256"],
                claim=payload[40+180*round_index:56+180*round_index].hex())


def audit_instructions(elf):
    dis = subprocess.check_output(["objdump", "-d", str(elf)], text=True)
    banned = [
        r"\bfld\w*\b", r"\bfst\w*\b", r"\bfadd\w*\b", r"\bfmul\w*\b", r"\bfdiv\w*\b",
        r"\bxmm\d+\b", r"\bymm\d+\b", r"\bmovss\b", r"\bmovsd\b", r"\baddsd\b", r"\bmulsd\b",
        r"\b__udivdi3\b", r"\b__divdi3\b", r"\b__umoddi3\b", r"\b__moddi3\b", r"\b__stack_chk_fail\b",
    ]
    hits = [p for p in banned if re.search(p, dis)]
    assert not hits, f"Banned instructions found: {hits}"
    return hits


def compile_vm_v151(scratch: Path) -> Dict[str, Any]:
    scratch.mkdir(parents=True, exist_ok=True)
    v10_sha = hashlib.sha256(V10_C_SRC.read_bytes()).hexdigest()[:16]
    assert v10_sha == V10_EXPECTED_SHA, f"V10 modified: {v10_sha}"

    mb_s = scratch / "multiboot_v151.S"
    mb_ld = scratch / "link_v151.ld"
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
    mb_o = scratch / "multiboot_v151.o"
    subprocess.run(["gcc", "-m32", "-c", str(mb_s), "-o", str(mb_o)], check=True)

    c_files = [
        "v11_core_registry.c", "v11_legacy_ops.c", "plugin_wall1_turbo_512x.c",
        "plugin_hdc_tape_memory.c", "plugin_catalytic_ir_router.c",
        "plugin_kuramoto_substrate_lab.c", "plugin_ai_steer_bridge.c",
        "plugin_wall1_4reg_expander.c", "plugin_wall4_p140_strike.c",
        "plugin_resonator_cleanup.c", "plugin_torus_fft_cavity_sieve.c",
        "plugin_hdc_16k_sequence.c", "plugin_codebook_head2head.c",
        "plugin_music_superres.c", "plugin_topo_goe_sensors.c",
        "plugin_flinch_boundary_guard.c", "plugin_wall4_gf2_probsat.c",
        "plugin_factored_neural_patch.c", "plugin_taskholo_commonsense.c",
        "plugin_frontier_unify.c",
    ]
    t0 = time.perf_counter()
    objs: Dict[str, Path] = {}
    src_shas: Dict[str, str] = {}
    for cf in c_files:
        src = V11_DIR / cf
        src_shas[cf] = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        obj = scratch / cf.replace(".c", ".o")
        subprocess.run(["gcc", *CFLAGS_V151, f"-I{V11_DIR}", "-c", str(src), "-o", str(obj)], check=True)
        objs[cf] = obj
    src_shas["holo_v11_abi.h"] = hashlib.sha256((V11_DIR / "holo_v11_abi.h").read_bytes()).hexdigest()[:16]

    # 4-TU V11 / NEO3000 backward-compatible link verification
    v11_4tu = scratch / "v11_4tu_backcompat.elf"
    subprocess.run([
        "gcc", *CFLAGS_V151, "-T", str(mb_ld), str(mb_o),
        str(objs["v11_core_registry.c"]), str(objs["v11_legacy_ops.c"]),
        str(objs["plugin_wall1_turbo_512x.c"]), "-o", str(v11_4tu),
    ], check=True)

    elf = scratch / "holo_vm_v15_1_modular.elf"
    subprocess.run(["gcc", *CFLAGS_V151, "-T", str(mb_ld), str(mb_o), *(str(objs[cf]) for cf in c_files), "-o", str(elf)], check=True)
    full_s = round(time.perf_counter() - t0, 3)

    ti0 = time.perf_counter()
    subprocess.run(["gcc", *CFLAGS_V151, f"-I{V11_DIR}", "-c", str(V11_DIR / "plugin_frontier_unify.c"), "-o", str(objs["plugin_frontier_unify.c"])], check=True)
    subprocess.run(["gcc", *CFLAGS_V151, "-T", str(mb_ld), str(mb_o), *(str(objs[cf]) for cf in c_files), "-o", str(elf)], check=True)
    inc_s = round(time.perf_counter() - ti0, 3)

    hits = audit_instructions(elf)
    eb = elf.read_bytes()
    return {
        "elf_path": elf, "elf_bytes": len(eb), "elf_sha256": hashlib.sha256(eb).hexdigest(),
        "v11_4tu_backcompat_linked": True, "banned_instructions": hits,
        "full_build_s": full_s, "incremental_plugin_rebuild_s": inc_s,
        "untouched_v10_c_sha256": v10_sha, "source_sha256": src_shas,
    }


# ==================== PILLAR 1: 12-CORE CHAOS & FUZZ TORTURE (72 HOSTILE PACKETS) ====================
def generate_72_hostile_packets() -> List[Tuple[str, bytes, str]]:
    """Attack Plane (strictly separate from Blind 12-Core Certifier per Primon Study 264/265!).
    Produces 72 adversarial packets spanning 8 distinct attack families."""
    rng = random.Random(202612151)
    cases: List[Tuple[str, bytes, str]] = []

    def add_raw(name: str, pkt: bytes, fam: str) -> None:
        cases.append((name, pkt, fam))

    def wrap(op: int, pay: bytes, seed: int) -> bytes:
        p, _, _ = pack_holo_pkt(op, pay, seed, name_hint := f"att_{len(cases)}")
        _ = name_hint
        return p

    # Family 1 (12 pkts): HOLO140 header attacks (short, bad magic, bad version, payload_bytes wraparound, trailing)
    add_raw("hdr_short_32B", b"HOLO140\x00" + b"\x00" * 24, "hdr_framing")
    add_raw("hdr_bad_magic", b"HOLO999\x00" + struct.pack("<IIII32sII", 1, 42, 1, 0, b"\x00" * 32, 1, 0), "hdr_framing")
    add_raw("hdr_bad_ver", b"HOLO140\x00" + struct.pack("<IIII32sII", 2, 42, 1, 0, b"\x00" * 32, 1, 0), "hdr_framing")
    add_raw("hdr_wrap_u32_max", b"HOLO140\x00" + struct.pack("<IIII32sII", 1, 42, 1, 0xFFFFFFFF, b"\x00" * 32, 1, 0), "hdr_framing")
    add_raw("hdr_wrap_ffff_ffc0", b"HOLO140\x00" + struct.pack("<IIII32sII", 1, 42, 1, 0xFFFFFFC0, b"\x00" * 32, 1, 0), "hdr_framing")
    add_raw("hdr_trailing_4B", b"HOLO140\x00" + struct.pack("<IIII32sII", 1, 42, 1, 0, b"\x00" * 32, 1, 0) + b"DEAD", "hdr_framing")
    add_raw("hdr_unknown_op99", wrap(99, b"", 0x101), "hdr_framing")
    add_raw("hdr_reserved_neo", wrap(0x4E454F0B, b"", 0x102), "hdr_framing")
    for k in range(4):
        b = bytearray(wrap(42, b"", 0x110 + k))
        b[k] ^= (1 << (k % 8))  # 1-bit flip in magic
        add_raw(f"hdr_bitflip_{k}", bytes(b), "hdr_framing")

    # Family 2 (12 pkts): OP 18 Pipeline uint32 wraparound, bad padding, trailing bytes, tampered capsule
    add_raw("p18_wrap_fffffffd", wrap(18, struct.pack("<III", 1, 42, 0xFFFFFFFD), 0x201), "op18_wrap")
    add_raw("p18_wrap_ffffffff", wrap(18, struct.pack("<III", 1, 42, 0xFFFFFFFF), 0x202), "op18_wrap")
    add_raw("p18_wrap_fffffffc", wrap(18, struct.pack("<III", 1, 42, 0xFFFFFFFC), 0x203), "op18_wrap")
    add_raw("p18_zero_stages", wrap(18, struct.pack("<I", 0), 0x204), "op18_wrap")
    add_raw("p18_too_many_stages", wrap(18, struct.pack("<I", 17), 0x205), "op18_wrap")
    add_raw("p18_short_hdr", wrap(18, b"\x01\x00", 0x206), "op18_wrap")
    add_raw("p18_unreg_op", wrap(18, struct.pack("<III", 1, 777, 0), 0x207), "op18_wrap")
    add_raw("p18_recursive_18", wrap(18, struct.pack("<III", 1, 18, 0), 0x208), "op18_wrap")
    add_raw("p18_recursive_44", wrap(18, struct.pack("<III", 1, 44, 0), 0x209), "op18_wrap")
    add_raw("p18_nonzero_pad", wrap(18, struct.pack("<III", 1, 42, 1) + b"\x00\xFF\x00\x00", 0x20A), "op18_wrap")
    add_raw("p18_trailing_junk", wrap(18, struct.pack("<III", 1, 42, 0) + b"\xAA\xBB\xCC\xDD", 0x20B), "op18_wrap")
    # Tampered HoloCapV11 on OP 39 inside OP 18 (forged unsealed genesis body -- exploits V10's gen==0 bypass!)
    fake_cap = bytearray(240)
    fake_cap[16:24] = b"HOLOCP10"
    fake_cap[16 + 80] = 0x7F  # forged non-zero EIGEN_BUDDY weight inside gen=0 unsealed capsule!
    add_raw("p18_tampered_cap39", wrap(18, struct.pack("<III", 1, 39, len(fake_cap)) + bytes(fake_cap), 0x20C), "op18_wrap")

    # Family 3 (12 pkts): OP 44 Dynamic IR Router attacks (bad magic, OOB jumps, forbidden untaken opcode, wrap)
    def mk_ir(magic: int, ver: int, nn: int, ms: int, ent: int, nodes_b: bytes, body: bytes = b"") -> bytes:
        return struct.pack("<IIHHHH", magic, ver, nn, ms, ent, 0) + nodes_b + body

    def mk_node(op: int, poff: int, plen: int, pk: int = 0, ps: int = 0, nt: int = 0xFF, nf: int = 0xFF) -> bytes:
        return struct.pack("<IIIII5B7s", op, poff, plen, 0xFFFFFFFF, 0, pk, ps, 0, nt, nf, b"\x00" * 7)

    add_raw("p44_short", wrap(44, b"44IR", 0x301), "op44_ir")
    add_raw("p44_bad_magic", wrap(44, mk_ir(0xDEADBEEF, 1, 1, 4, 0, mk_node(42, 0, 0)), 0x302), "op44_ir")
    add_raw("p44_bad_ver", wrap(44, mk_ir(0x52493434, 9, 1, 4, 0, mk_node(42, 0, 0)), 0x303), "op44_ir")
    add_raw("p44_zero_nodes", wrap(44, mk_ir(0x52493434, 1, 0, 4, 0, b""), 0x304), "op44_ir")
    add_raw("p44_17_nodes", wrap(44, mk_ir(0x52493434, 1, 17, 4, 0, b""), 0x305), "op44_ir")
    add_raw("p44_bad_entry", wrap(44, mk_ir(0x52493434, 1, 1, 4, 1, mk_node(42, 0, 0)), 0x306), "op44_ir")
    add_raw("p44_oob_next_true", wrap(44, mk_ir(0x52493434, 1, 1, 4, 0, mk_node(42, 0, 0, nt=5)), 0x307), "op44_ir")
    add_raw("p44_oob_next_false", wrap(44, mk_ir(0x52493434, 1, 1, 4, 0, mk_node(42, 0, 0, nf=3)), 0x308), "op44_ir")
    add_raw("p44_untaken_neo_op", wrap(44, mk_ir(0x52493434, 1, 2, 4, 0, mk_node(42, 0, 0, nt=0xFF, nf=1) + mk_node(0x4E454F0B, 0, 0)), 0x309), "op44_ir")
    add_raw("p44_oob_pay_wrap", wrap(44, mk_ir(0x52493434, 1, 1, 4, 0, mk_node(42, 0xFFFFFFF0, 32)), 0x30A), "op44_ir")
    add_raw("p44_bad_pred_slot", wrap(44, mk_ir(0x52493434, 1, 1, 4, 0, mk_node(42, 0, 0, ps=9)), 0x30B), "op44_ir")
    add_raw("p44_tampered_untaken_cap", wrap(44, mk_ir(0x52493434, 1, 2, 4, 0, mk_node(42, 0, 0, nt=0xFF, nf=1) + mk_node(39, 0, 240), bytes(fake_cap)), 0x30C), "op44_ir")

    # Family 4..8 (36 pkts): Leaf Plugin Fail-Closed Torture across OP 52, 53, 54, 55, 56, 57, 58, 59!
    for op in (52, 53, 54, 55, 56, 57, 58, 59):
        add_raw(f"op{op}_empty", wrap(op, b"", 0x400 + op), f"op{op}_fuzz")
        add_raw(f"op{op}_bad_magic", wrap(op, struct.pack("<IIII", 0xBAD00000 + op, 1, 2, 3), 0x420 + op), f"op{op}_fuzz")
        add_raw(f"op{op}_trunc_rand", wrap(op, bytes(rng.getrandbits(8) for _ in range(37)), 0x440 + op), f"op{op}_fuzz")

    # Targeted deep semantic-validation attacks (12 pkts -> total 72!)
    add_raw("op53_zero_cases", wrap(53, struct.pack("<II", 0x3133354D, 0), 0x501), "semantic_attack")
    add_raw("op53_25_cases_oob", wrap(53, struct.pack("<II", 0x3133354D, 25), 0x502), "semantic_attack")
    add_raw("op54_bad_rmt_zero", wrap(54, struct.pack("<7I", 0x31343554, 1, 0, 0, 0, 0, 0), 0x503), "semantic_attack")
    add_raw("op54_wloop_len2", wrap(54, struct.pack("<8I", 0x31343554, 1, 1, 0, 0, 0, 1, 2) + b"\x00" * 72, 0x504), "semantic_attack")
    # OP 55 non-mod-5 phasor attack (608B valid length, but phasor (4001, 0) violates mod-5 & norm!)
    p55_bad = bytearray(608)
    struct.pack_into("<8I", p55_bad, 0, 0x31353546, 0, 1, 0, 64, 4000, 3276, 128)
    struct.pack_into("<hh", p55_bad, 288, 4001, 0)
    add_raw("op55_non_mod5_phasor", wrap(55, bytes(p55_bad), 0x505), "semantic_attack")
    add_raw("op55_bad_mode9", wrap(55, struct.pack("<4I", 0x31353546, 9, 1, 0), 0x506), "semantic_attack")
    # OP 56 out-of-range variable index (var=250 when n_vars=16!)
    add_raw("op56_var_oob", wrap(56, struct.pack("<5I", 0x31363557, 1, 16, 1, 10) + struct.pack("<4B", 0, 1, 250, 0), 0x507), "semantic_attack")
    add_raw("op56_bad_negmask", wrap(56, struct.pack("<5I", 0x31363557, 1, 16, 1, 10) + struct.pack("<4B", 0, 1, 2, 0x80), 0x508), "semantic_attack")
    # OP 57 tampered W_low SHA-256 commitment (valid 5984B length, wrong commit digest!)
    p57_bad = bytearray(5984)
    struct.pack_into("<4I", p57_bad, 0, 0x3137354E, 1, 800, 255)
    p57_bad[-1] ^= 0xFF
    add_raw("op57_tampered_wlow_sha", wrap(57, bytes(p57_bad), 0x509), "semantic_attack")
    # OP 58 out-of-Q12-range triangulation overflow attack (cx = 20000 > 4096!)
    p58_bad = bytearray(1060)
    struct.pack_into("<6IHH", p58_bad, 0, 0x32383554, 1, 2, 3, 99, 1, 64, 7)
    struct.pack_into("<h", p58_bad, 28 + 720 + 16, 20000)
    add_raw("op58_triang_overflow", wrap(58, bytes(p58_bad), 0x50A), "semantic_attack")
    add_raw("op59_unknown_submode", wrap(59, struct.pack("<II", 0x31393546, 99), 0x50B), "semantic_attack")
    add_raw("op59_w411_short", wrap(59, struct.pack("<II", 0x31393546, 2) + b"\x00" * 100, 0x50C), "semantic_attack")

    assert len(cases) == 72, f"Expected 72 hostile packets, got {len(cases)}"
    return cases


def run_12core_chaos_certifier(elf: Path, hostile_packets: List[Tuple[str, bytes, str]]) -> Dict[str, Any]:
    """Blind 12-Core Parallel KVM Certifier (obeys Primon Study 264/265: fresh KVM VM per packet,
    pinned across all 12 Ryzen cores 0..11; receives ONLY raw packet bytes!)."""
    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []

    def run_one(idx: int, name: str, pkt: bytes, fam: str) -> Dict[str, Any]:
        r = run_kvm_raw_pkt(elf, pkt, f"chaos_{idx:02d}_{name}", core_id=idx % 12, expect_exit_ok=False, timeout_s=30)
        d = r["data"]
        rejected = (
            ("error" in d)
            or (d.get("preflight_ok") is False)
            or (d.get("rejected") is True)
        )
        # Only an explicit pre-init rejection can omit the tape hashes.
        before_init = d.get("tape_initialized") is False and fam == "hdr_framing"
        if before_init:
            tape_ok = None
            assert r["rc"] == 3 and "sha_tape_before" not in d and "sha_tape_after" not in d
        else:
            exp = expected_tape_sha(struct.unpack_from("<I", pkt, 56)[0])
            tape_ok = (r["rc"] == 1 and d.get("tape_restored_exact") is True and
                       d.get("sha_tape_before") == d.get("sha_tape_after") == exp and
                       d.get("initrd_sha256") == hashlib.sha256(pkt).hexdigest())
        return {
            "idx": idx, "name": name, "family": fam, "core": idx % 12, "vm_s": r["vm_s"],
            "rejected": rejected, "tape_ok": tape_ok,
            "reason": d.get("error") or d.get("preflight_reason") or d.get("reject_reason") or "ACCEPTED_BUG",
        }

    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(run_one, i, n, p, f) for i, (n, p, f) in enumerate(hostile_packets)]
        for fut in as_completed(futs):
            results.append(fut.result())
    wall_s = round(time.perf_counter() - t0, 3)
    results.sort(key=lambda x: x["idx"])
    n_rej = sum(1 for r in results if r["rejected"])
    n_tape = sum(1 for r in results if r["tape_ok"])
    sum_vm = round(sum(r["vm_s"] for r in results), 3)
    assert n_rej == len(hostile_packets), f"CHAOS FAIL-OPEN: {[r for r in results if not r['rejected']]}"
    preinit = sum(r["tape_ok"] is None for r in results)
    assert n_tape + preinit == len(hostile_packets), f"CHAOS DIRTY RAM: {[r for r in results if not r['tape_ok']]}"
    return {
        "n_hostile_packets": len(hostile_packets),
        "n_rejected_fail_closed": n_rej,
        "false_accepts": len(hostile_packets) - n_rej,
        "verified_restorations": n_tape, "rejected_before_init": preinit,
        "unverified": len(hostile_packets) - preinit - n_tape,
        "cores_used": list(range(12)),
        "wall_s": wall_s, "sum_vm_s": sum_vm,
        "concurrent_overlap_x": round(sum_vm / wall_s, 2) if wall_s > 0 else 1.0,
        "families": sorted({r["family"] for r in results}),
        "rejections": results,
    }


# ==================== PILLAR 2: BLIND ZERO-HINT 255-VAR WALL-4 + Z3 SHOWDOWN ====================
def build_blind_expander_tseitin_3cnf(
    n_verts: int, seed: int, unsat: bool, n_mask_clauses: int
) -> Tuple[bytes, List[Tuple[int, int, int, int]], Dict[str, Any]]:
    """Build a blind, randomly permuted, sign-flipped 3-regular expander Tseitin + random 3-SAT
    raw 3-CNF instance (n_vars = 3 * n_verts // 2). ZERO XOR hints in packet!"""
    rng = random.Random(seed)
    assert n_verts % 2 == 0
    # Generate a random connected 3-regular expander via random pairing / 3 matchings
    edges: List[Tuple[int, int]] = []
    deg = [0] * n_verts
    # Cycle + random chord matching guarantees connected 3-regular graph!
    for v in range(n_verts):
        edges.append((v, (v + 1) % n_verts))
        deg[v] += 1; deg[(v + 1) % n_verts] += 1
    rem = list(range(n_verts))
    rng.shuffle(rem)
    # Pair non-adjacent vertices for the 3rd edge of every vertex (simple greedy swap)
    adj_set = {(min(u, v), max(u, v)) for u, v in edges}
    for attempt in range(50):
        rng.shuffle(rem)
        ok = True
        chords = []
        for i in range(0, n_verts, 2):
            a, b = min(rem[i], rem[i + 1]), max(rem[i], rem[i + 1])
            if (a, b) in adj_set:
                ok = False; break
            chords.append((a, b))
        if ok:
            edges.extend(chords)
            break
    n_vars = len(edges)  # 170 verts -> 255 vars!
    inc: List[List[int]] = [[] for _ in range(n_verts)]
    for ei, (u, v) in enumerate(edges):
        inc[u].append(ei); inc[v].append(ei)
    assert all(len(inc[v]) == 3 for v in range(n_verts))

    secret = [rng.randint(0, 1) for _ in range(n_vars)]
    rhs = [secret[inc[v][0]] ^ secret[inc[v][1]] ^ secret[inc[v][2]] for v in range(n_verts)]
    if unsat:
        rhs[0] ^= 1  # Odd total parity -> exact Tseitin contradiction (UNSAT)!

    # Apply random variable permutation + random literal sign flips!
    perm = list(range(n_vars))
    rng.shuffle(perm)
    flips = [rng.randint(0, 1) for _ in range(n_vars)]
    perm_secret = [0] * n_vars
    for orig_v in range(n_vars):
        perm_secret[perm[orig_v]] = secret[orig_v] ^ flips[orig_v]

    clauses: List[Tuple[int, int, int, int]] = []
    for v in range(n_verts):
        e0, e1, e2 = inc[v]
        pv = [perm[e0], perm[e1], perm[e2]]
        fv = [flips[e0], flips[e1], flips[e2]]
        # In original vars: x_e0 ^ x_e1 ^ x_e2 == rhs[v]
        # In permuted vars y_i = x_ei ^ fv[i]: y0 ^ y1 ^ y2 == rhs[v] ^ fv[0] ^ fv[1] ^ fv[2]
        eff_rhs = rhs[v] ^ fv[0] ^ fv[1] ^ fv[2]
        for b0 in (0, 1):
            for b1 in (0, 1):
                for b2 in (0, 1):
                    if (b0 ^ b1 ^ b2) != eff_rhs:
                        # Shuffle literal order inside clause too!
                        lits = [(pv[0], b0), (pv[1], b1), (pv[2], b2)]
                        rng.shuffle(lits)
                        nm = (lits[0][1] << 0) | (lits[1][1] << 1) | (lits[2][1] << 2)
                        clauses.append((lits[0][0], lits[1][0], lits[2][0], nm))

    # Add masking random 3-SAT clauses (satisfied by perm_secret so SAT control stays SAT!)
    for _ in range(n_mask_clauses):
        vs = rng.sample(range(n_vars), 3)
        while True:
            negs = [rng.randint(0, 1) for _ in range(3)]
            if any((perm_secret[vs[k]] ^ negs[k]) == 1 for k in range(3)):
                break
        nm = (negs[0] << 0) | (negs[1] << 1) | (negs[2] << 2)
        clauses.append((vs[0], vs[1], vs[2], nm))

    rng.shuffle(clauses)
    max_flips = 2500
    buf = bytearray(struct.pack("<5I", 0x31363557, seed & 0xFFFFFFFF, n_vars, len(clauses), max_flips))
    for v0, v1, v2, nm in clauses:
        buf.extend(struct.pack("<4B", v0, v1, v2, nm))
    return bytes(buf), clauses, {"n_vars": n_vars, "n_verts_xor": n_verts, "n_clauses": len(clauses), "unsat": unsat}


def build_blind_highrank_sat_3cnf(
    n_vars: int, n_xor: int, n_mask_clauses: int, seed: int
) -> Tuple[bytes, List[Tuple[int, int, int, int]], Dict[str, Any]]:
    """Build a blind, randomly permuted, sign-flipped high-rank coupled 3-XOR + 3-SAT raw 3-CNF
    (e.g., n=200, 188 interlocking 3-XOR rows -> rank=188, 12 free vars, + 256 3-SAT clauses =
    1,008 raw shuffled clauses, ZERO XOR hints!)."""
    rng = random.Random(seed)
    secret = [rng.randint(0, 1) for _ in range(n_vars)]
    perm = list(range(n_vars))
    rng.shuffle(perm)
    flips = [rng.randint(0, 1) for _ in range(n_vars)]
    perm_secret = [0] * n_vars
    for orig_v in range(n_vars):
        perm_secret[perm[orig_v]] = secret[orig_v] ^ flips[orig_v]

    clauses: List[Tuple[int, int, int, int]] = []
    # Build n_xor interlocking 3-XOR rows: row j ties var j with two distinct later/cyclic vars
    # (triangular-plus-coupled backbone guarantees full rank == n_xor while coupling every var in cycles!)
    used_triples = set()
    for j in range(n_xor):
        v0 = j
        # Pick two coupled partners in [j+1 .. n_vars-1] (always distinct, full rank guaranteed!)
        for _ in range(64):
            v1 = rng.randint(j + 1, n_vars - 1)
            v2 = rng.randint(j + 1, n_vars - 1)
            if v1 != v2:
                trip = tuple(sorted((v0, v1, v2)))
                if trip not in used_triples:
                    used_triples.add(trip)
                    break
        rhs = secret[v0] ^ secret[v1] ^ secret[v2]
        pv = [perm[v0], perm[v1], perm[v2]]
        fv = [flips[v0], flips[v1], flips[v2]]
        eff_rhs = rhs ^ fv[0] ^ fv[1] ^ fv[2]
        for b0 in (0, 1):
            for b1 in (0, 1):
                for b2 in (0, 1):
                    if (b0 ^ b1 ^ b2) != eff_rhs:
                        lits = [(pv[0], b0), (pv[1], b1), (pv[2], b2)]
                        rng.shuffle(lits)
                        nm = (lits[0][1] << 0) | (lits[1][1] << 1) | (lits[2][1] << 2)
                        clauses.append((lits[0][0], lits[1][0], lits[2][0], nm))

    for _ in range(n_mask_clauses):
        vs = rng.sample(range(n_vars), 3)
        while True:
            negs = [rng.randint(0, 1) for _ in range(3)]
            if any((perm_secret[vs[k]] ^ negs[k]) == 1 for k in range(3)):
                break
        nm = (negs[0] << 0) | (negs[1] << 1) | (negs[2] << 2)
        clauses.append((vs[0], vs[1], vs[2], nm))

    rng.shuffle(clauses)
    buf = bytearray(struct.pack("<5I", 0x31363557, seed & 0xFFFFFFFF, n_vars, len(clauses), 2000))
    for v0, v1, v2, nm in clauses:
        buf.extend(struct.pack("<4B", v0, v1, v2, nm))
    return bytes(buf), clauses, {"n_vars": n_vars, "n_xor": n_xor, "n_clauses": len(clauses), "unsat": False}


def benchmark_z3_cdcl(n_vars: int, clauses: List[Tuple[int, int, int, int]], timeout_ms: int = 5000) -> Dict[str, Any]:
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    bvars = [z3.Bool(f"x{i}") for i in range(n_vars)]
    for v0, v1, v2, nm in clauses:
        lits = [z3.Not(bvars[v]) if ((nm >> k) & 1) else bvars[v] for k, v in enumerate((v0, v1, v2))]
        s.add(z3.Or(*lits))
    t0 = time.perf_counter()
    st = str(s.check())
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {"z3_status": st, "z3_ms": dt_ms, "timeout_ms": timeout_ms}


# ==================== PILLAR 3: SELF-HEALING OP 44 + OP 55 + COMPASS 2-CYCLE ESCAPE ====================
def build_op55_blind_mode0_payload(seed: int = 0x55151551, trigger_tick: int = 11) -> Tuple[bytes, Dict[str, Any]]:
    """100% blind host-supplied boundary signal, smooth ctrl, mod-5 phasors, and 16 Jordan 2x2 matrices."""
    rng = random.Random(seed)
    th_sig: List[int] = []
    th_ctrl: List[int] = []
    ca, cb = rng.randint(50, 500), rng.randint(50, 500)
    b1, b2 = 17, 45  # host-chosen blind boundaries (NOT V15's 20/42!)
    for i in range(64):
        sa = 60 if i < b1 else (290 if i < b2 else -210)
        ca = (ca + sa) & 4095
        th_sig.append(ca)
        cb = (cb + 137) & 4095
        th_ctrl.append(cb)
    # 32 exact-norm R=3000 phasors (all multiples of 5, clustered around (3000,0) -> r > 0.85!)
    rad_R = 3000
    phasors = [(3000, 0) if (j % 4 != 3) else (2400, 1800) for j in range(32)]
    # 16 blind 2x2 matrices approaching exact Jordan EP at host-chosen trigger_tick!
    mats = []
    deltas = []
    for t in range(16):
        eps = max(0, (trigger_tick - t) * 90)
        mats.append((2048 + eps, 4096, eps >> 1, 2048 - eps))
        deltas.append(rng.getrandbits(32))
    buf = bytearray(struct.pack("<8I", 0x31353546, 0, seed, 0, 70, rad_R, 3276, 128))
    buf.extend(struct.pack("<64h", *th_sig))
    buf.extend(struct.pack("<64h", *th_ctrl))
    for x, y in phasors:
        buf.extend(struct.pack("<hh", x, y))
    for a, b, c, d in mats:
        buf.extend(struct.pack("<4h", a, b, c, d))
    buf.extend(struct.pack("<16I", *deltas))
    assert len(buf) == 608
    return bytes(buf), {"true_boundaries": [b1, b2], "true_trigger_tick": trigger_tick}


def build_compass_2cycle_panel(n_games: int, seed: int, phase_swapped: bool) -> bytes:
    """Build blind symmetric-score Compass Descent.lean 2-cycle trap graphs!
    Every game has a symmetric local-basin 2-cycle trap (anchor A <-> B) PLUS a hidden uphill bridge
    leading to the true global target (score 0). Phase-swapped panel permutes anchor coordinates mod 4
    (obeying COMPASS-20261215121334: ordinary and swapped panels kept strictly separate!)."""
    rng = random.Random(seed)
    buf = bytearray(struct.pack("<8I", 0x31353546, 1, seed, 1, n_games, 48, 8, 0))
    for g in range(n_games):
        nn = 12
        # Construct graph with: node 0 = start, (1, 2) = symmetric 2-cycle trap (score 40, 42),
        # node 3 = slightly worse uphill bridge (score 58) -> 4 (35) -> 5 (18) -> target 6 (0),
        # plus decoy 3-cycle (7, 8, 9) with scores (48, 50, 52) that traps naive ban-return on hard games!
        perm = list(range(nn))
        if phase_swapped:
            # Permute mod-4 phase slots to simulate Compass exchange67 coordinate shift!
            shift = rng.randint(1, 3)
            perm = [(i & ~3) | ((i + shift) & 3) for i in range(nn)]
        scores = [0] * 16
        base_sc = [55, 40, 42, 62, 32, 16, 0, 46, 48, 50, 75, 80]
        # Random jitter preserving trap geometry
        for i in range(nn):
            scores[perm[i]] = base_sc[i] + (0 if i == 6 else rng.randint(0, 2))
        nbr_base = {
            0: [1, 2, 7, 10],
            1: [2, 0, 7, 3],   # Greedy from 1 ALWAYS picks 2 (score 42 < 46/55/62)!
            2: [1, 7, 8, 11],  # Greedy from 2 ALWAYS bounces back to 1 (score 40!) -> Descent.lean 2-cycle!
            7: [8, 1, 2, 9],   # Ban-return from 2->7 sees 8 (48), then 8->9->7 loops if unlucky, while uphill 3->4->5->6 wins!
            8: [9, 7, 2, 10],
            9: [7, 8, 1, 11],
            3: [4, 1, 10, 11], # Uphill bridge (score 62) -> straight descent to target 6!
            4: [5, 3, 10, 11],
            5: [6, 4, 10, 11],
            6: [5, 4, 3, 6],
            10: [3, 0, 8, 11],
            11: [3, 2, 9, 10],
        }
        nbr = [[0, 0, 0, 0] for _ in range(16)]
        for i in range(nn):
            nbr[perm[i]] = [perm[u] for u in nbr_base[i]]
        buf.extend(struct.pack("<4B", perm[0], perm[6], nn, 0))
        buf.extend(struct.pack("<16h", *scores))
        for i in range(16):
            buf.extend(struct.pack("<4B", *nbr[i]))
    return bytes(buf)


def build_self_healing_op44_ir(p55_pay: bytes, p42_pay: bytes = b"") -> bytes:
    """An alert selects replay of the safe prefix. A clean run queries OP42."""
    off0 = 0
    off1 = len(p55_pay)
    recovery = struct.pack("<4I", 0x31353546, 2, 0, 0) + p55_pay[544:608]
    body = p55_pay + p42_pay + recovery
    hdr = struct.pack("<IIHHHH", 0x52493434, 1, 3, 8, 0, 0)
    # P44IrNode: opcode, pay_off, pay_len, pred_mask, pred_val, pred_kind(1=EQ), pred_slot(6), pred_shift(0), nt(2), nf(1)
    n0 = struct.pack("<IIIII5B7s", 55, off0, len(p55_pay), 0xFFFFFFFF, 0xF11C0001, 1, 6, 0, 2, 1, b"\x00" * 7)
    n1 = struct.pack("<IIIII5B7s", 42, off1, len(p42_pay), 0xFFFFFFFF, 0, 0, 0, 0, 0xFF, 0xFF, b"\x00" * 7)
    n2 = struct.pack("<IIIII5B7s", 55, off1 + len(p42_pay), len(recovery), 0xFFFFFFFF, 0, 0, 0, 0, 0xFF, 0xFF, b"\x00" * 7)
    return hdr + n0 + n1 + n2 + body


# ==================== PILLAR 4: BLIND OP 52 (NEO), OP 57 (NEO+PRIMON), OP 58, OP 59 (WAVE 36) ====================
def build_op52_blind_payload(eb_weights: List[int]) -> Tuple[bytes, Dict[str, Any]]:
    """ZERO ground-truth signs/labels in packet! Host keeps truth sealed for post-boot grading."""
    rng = np.random.default_rng(202612151)
    w_arr = np.array(eb_weights, dtype=np.float64) / 4096.0
    reps = int(math.ceil((16 * 64) / len(w_arr)))
    w_mat = np.tile(w_arr, reps)[: 16 * 64].reshape(16, 64)
    _, _, vh = np.linalg.svd(w_mat, full_matrices=False)
    arm0 = vh[:16, :].copy()
    arm0 /= np.linalg.norm(arm0, axis=1, keepdims=True) + 1e-9
    q_orth, _ = np.linalg.qr(arm0.T)
    arm1 = q_orth.T[:16, :].copy()
    arm2 = rng.choice([-1.0, 1.0], size=(16, 64)) / math.sqrt(64.0)
    arm3 = rng.choice([-1.0, 1.0], size=(16, 64)) / math.sqrt(64.0)  # unrelated query codebook

    def q12(a: np.ndarray) -> np.ndarray:
        return np.clip(np.round(a * 4096.0), -30000, 30000).astype(np.int16)

    cbs = [q12(arm0), q12(arm1), q12(arm2), q12(arm3)]
    # Secret ground truth signs (SEALED on host! NEVER placed in packet!)
    secret_signs = 0xD3A7
    bun0_list, bun25_list = [], []
    for a in range(4):
        src_cb = cbs[2] if a == 3 else cbs[a]
        bun = np.zeros(64, dtype=np.int32)
        for m in range(16):
            s = 1 if ((secret_signs >> m) & 1) else -1
            bun += s * src_cb[m].astype(np.int32)
        bun0_list.append(np.clip(bun, -30000, 30000).astype(np.int16))
        bun25 = bun.copy()
        drop = rng.random(64) < 0.25
        bun25[drop] = 0
        bun25_list.append(np.clip(bun25, -30000, 30000).astype(np.int16))

    # Blind 32-item J-space projection vs frozen linear baseline (NEO-20261215114947 / 123039!)
    true_w = rng.normal(0.0, 1.0, size=32); true_w /= np.linalg.norm(true_w)
    j_truth = 0
    jx = np.zeros((32, 32), dtype=np.float64)
    for b in range(32):
        lbl = 1 if rng.random() > 0.5 else -1
        if lbl > 0:
            j_truth |= (1 << b)
        jx[b] = lbl * 0.55 * true_w + rng.normal(0.0, 0.35, size=32)
    # Both readers fit the same independent training draws. Neither receives
    # the latent generator, test labels or differential coefficient noise.
    labels = rng.choice([-1, 1], size=256)
    train = labels[:, None] * 0.55 * true_w + rng.normal(0, 0.35, (256, 32))
    jproj = np.zeros((32, 32), dtype=np.float64)
    jlin = np.zeros_like(jproj)
    jproj[0] = np.linalg.solve(train.T @ train + np.eye(32), train.T @ labels)
    jlin[0] = (train.T @ labels) / len(labels)
    for weights in (jproj, jlin):
        weights[0] /= np.linalg.norm(weights[0])

    buf = bytearray(struct.pack("<II", 0x4E353231, 0x52151521))
    for cb in cbs:
        buf.extend(cb.tobytes())
    for b0 in bun0_list:
        buf.extend(b0.tobytes())
    for b25 in bun25_list:
        buf.extend(b25.tobytes())
    buf.extend(q12(jproj).tobytes())
    buf.extend(q12(jlin).tobytes())
    buf.extend(q12(jx).tobytes())
    assert len(buf) == 15368
    return bytes(buf), {"sealed_sign_mask": secret_signs, "sealed_j_truth_mask": j_truth}


def build_op57_blind_payload(eb_weights: List[int], poison_primon_row: int = 255) -> Tuple[bytes, Dict[str, Any]]:
    """Synthetic OP 57 payload with W_low, W_full, 4 independent inputs, rank-4 Hayden-Preskill,
    blind PLV/MTP, AND Primon GF(65521) equation-index linear system!"""
    rng = np.random.default_rng(202612157)
    w_arr = np.array(eb_weights, dtype=np.float64) / 4096.0
    reps = int(math.ceil((32 * 32) / len(w_arr)))
    w_raw = np.tile(w_arr, reps)[: 32 * 32].reshape(32, 32)
    U_f, S_f, Vh_f = np.linalg.svd(w_raw, full_matrices=False)
    scale_s = 1.1 / max(1e-6, float(S_f[0]))
    # Strongly decaying real low-rank layer (D_pr ~ 2.4 <= 6.0)
    s6 = np.array([1.0, 0.50, 0.25, 0.12, 0.06, 0.03], dtype=np.float64) * 1.1
    U6 = U_f[:, :6].copy()
    SVh6 = s6[:, None] * Vh_f[:6]
    W_low = U6 @ SVh6
    # True full-rank incompressible random orthogonal layer (D_pr ~ 26..31 > 6.0!)
    q_full, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(32, 32)))
    W_full = 0.75 * q_full

    def q12(a: np.ndarray) -> np.ndarray:
        return np.clip(np.round(a * 4096.0), -30000, 30000).astype(np.int16)

    W_low_q = q12(W_low)
    W_full_q = q12(W_full)
    SVh_q = q12(SVh6)
    U_q = q12(U6)
    xs = rng.normal(0.0, 0.35, size=(4, 32))
    # Guarantee x[s][0] != 0 so single-limb corruption on SVh[0][0] hits ALL 4 independent inputs!
    for s in range(4):
        if abs(xs[s, 0]) < 0.25:
            xs[s, 0] = 0.45 * (1.0 if s % 2 == 0 else -1.0)
    xs_q = q12(xs)

    # Multi-rank (k=4) Hayden-Preskill residual on step 0
    y0_true = (W_low_q.astype(np.float64) @ xs_q[0].astype(np.float64)) / (4096.0 * 4096.0)
    pvs, pus, pss = [], [], []
    y_teach = y0_true.copy()
    for k in range(4):
        v = rng.normal(0.0, 1.0, size=32); v /= np.linalg.norm(v)
        u = rng.normal(0.0, 1.0, size=32); u /= np.linalg.norm(u)
        sc = 1.4 - 0.25 * k
        pvs.append(v); pus.append(u); pss.append(sc)
        y_teach += sc * float(np.dot(xs_q[0].astype(np.float64) / 4096.0, v)) * u

    plv_clean = [610, 622, 605, 631, 618, 627, 612, 620]
    plv_corrupt = [120, 740, 1390, 1980, 2610, 3100, 3650, 4010]
    mtp_draft = [0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00]
    mtp_verif = [0x11223344, 0x55667788, 0x55555555, 0x66666666]  # accepts prefix 2, rejects 2..3!

    # Primon GF(65521) fixture. The guest verifies invertibility and all eight residuals.
    P = 65521
    pr_p_true = [rng.integers(100, 50000) for _ in range(8)]
    pr_A = np.zeros((8, 8), dtype=np.uint16)
    for r in range(8):
        for c in range(8):
            pr_A[r, c] = int(rng.integers(1, 500))
        pr_A[r, r] = int(rng.integers(5000, 9000))
    pr_b = [int(sum(int(pr_A[r, c]) * int(pr_p_true[c]) for c in range(8)) % P) for r in range(8)]
    pr_fb = [int(v) for v in pr_p_true]

    wlow_bytes = W_low_q.tobytes()
    wlow_sha = hashlib.sha256(wlow_bytes).digest()

    buf = bytearray(struct.pack("<4I", 0x3137354E, 4, 800, poison_primon_row))
    buf.extend(wlow_bytes)
    buf.extend(W_full_q.tobytes())
    buf.extend(SVh_q.tobytes())
    buf.extend(U_q.tobytes())
    buf.extend(xs_q.tobytes())
    buf.extend(q12(y_teach).tobytes())
    for k in range(4):
        buf.extend(q12(pvs[k]).tobytes())
    for k in range(4):
        buf.extend(q12(pus[k]).tobytes())
    buf.extend(struct.pack("<4i", *(int(round(s * 4096.0)) for s in pss)))
    buf.extend(struct.pack("<8H", *plv_clean))
    buf.extend(struct.pack("<8H", *plv_corrupt))
    buf.extend(struct.pack("<4I", *mtp_draft))
    buf.extend(struct.pack("<4I", *mtp_verif))
    buf.extend(pr_A.tobytes())
    buf.extend(struct.pack("<8H", *pr_b))
    buf.extend(struct.pack("<8H", *pr_fb))
    buf.extend(wlow_sha)
    assert len(buf) == 5984
    return bytes(buf), {"true_p0": int(pr_p_true[0]), "poison_row": poison_primon_row}


def build_op58_blind_payload() -> Tuple[bytes, Dict[str, Any]]:
    """T582 public consistency fixture. The digests do not authenticate senders."""
    rng = random.Random(202612158)
    enrolled = [101, 202, 303]
    header = struct.pack("<6IHH", 0x32383554, *enrolled, 0xC0FFEE15, 7, 64, 11)

    def vote(r, node, invariant=1, damage=False):
        record = struct.pack("<IIi", node, 7, invariant) + b"VALID_CLAIM_151!"
        digest = bytearray(hashlib.sha256(header + struct.pack("<I", r) + record).digest())
        if damage:
            digest[0] ^= 0xff
        return record + digest

    r0 = b"".join(vote(0, n) for n in enrolled)
    r1 = b"".join(vote(1, n, invariant=int(n != 101)) for n in enrolled)
    r2 = b"".join(vote(2, n) for n in [101, 101, 303])
    r3 = b"".join(vote(3, n, damage=n == 303) for n in enrolled)

    # Analogy quads (valid delta ~ +640, invalid delta scrambled)
    ana = struct.pack("<8h", 310, 955, 1800, 2450, 310, 955, 1800, 3700)
    # 3 Triangulation sets (relevant, echo-chamber at 90 deg, 120-deg noise) + query (4096, 0)
    tri = struct.pack(
        "<20h",
        4085, 4070, 4092, 160, -190, 90,
        15, -15, 0, 4094, 4095, 4096,
        4096, -2048, -2048, 0, 3547, -3547,
        4096, 0,
    )
    # Independent blind Four-Snapshot vectors q[64] and d[64] (NOT kw=sign(sig)!)
    qv = [rng.randint(-12, 12) for _ in range(64)]
    dv = [rng.randint(-15, 15) for _ in range(64)]
    exp_t2 = sum(q * d for q, d in zip(qv, dv))

    buf = bytearray(header)
    buf.extend(r0 + r1 + r2 + r3 + ana + tri)
    buf.extend(struct.pack("<64h", *qv))
    buf.extend(struct.pack("<64h", *dv))
    assert len(buf) == 1060
    return bytes(buf), {"expected_t2_dot": exp_t2, "expected_rounds": [1, 0, 0, 0]}


def build_op59_payloads() -> Tuple[bytes, bytes, bytes]:
    """Build 3 live frontier packets for OP 59:
       Submode 0: 16 blind B_16 (2.74e18 worlds!) 1-fault Compass worlds (including 6 anchor k=0 glitches!)
       Submode 1: Primon Study 266 92-site zero-mass Chebyshev + exact Jung covering radius (35808667 vs 62022429)
       Submode 2: NEON Wave 36C1 exact W_{4,11} witness (32,768/32,768 live on dirty RAM!)"""
    rng = random.Random(202612159)
    # Submode 0: 16 blind B_16 worlds
    b0 = bytearray(struct.pack("<3I", 0x31393546, 0, 16))
    for ci in range(16):
        perm = list(range(16)); rng.shuffle(perm)
        signs = [rng.randint(0, 1) for _ in range(16)]
        h = 1 if (ci % 2 == 0) else 255
        if ci < 6:
            f_idx, f_add = 0, (ci % 3) + 1   # anchor k=0 glitch!
        elif ci < 12:
            f_idx, f_add = rng.randint(1, 25), rng.randint(1, 3)  # non-anchor glitch!
        else:
            f_idx, f_add = -1, 0             # clean control
        b0.extend(bytes(perm) + bytes(signs) + struct.pack("<BbBB", h, f_idx, f_add, 0))

    # Submode 1: Primon Study 266 92-site zero-mass weights + opposing waves + Jung (D=62022429, R=35808667)
    n_sites, n_rows = 92, 4
    b1 = bytearray(struct.pack("<6I", 0x31393546, 1, n_sites, n_rows, 62022429, 35808667))
    for _ in range(n_rows):
        ws = [rng.randint(-50000, 50000) for _ in range(n_sites - 1)]
        ws.append(-sum(ws))  # exact sum(w) == 0 zero-mass!
        b1.extend(struct.pack(f"<{n_sites}q", *ws))
    y_base = [rng.randint(-100000, 100000) for _ in range(n_sites)]
    const_shift = 777777
    y_shift = [v + const_shift for v in y_base]
    eps_v = [rng.randint(-5000, 5000) for _ in range(n_sites)]
    y_plus = [v + e for v, e in zip(y_base, eps_v)]
    y_minus = [v - e for v, e in zip(y_base, eps_v)]
    for vec in (y_base, y_shift, y_plus, y_minus):
        b1.extend(struct.pack(f"<{n_sites}q", *vec))

    # Submode 2: Load NEON Wave 36C1 exact verified W_{4,11} witness JSON (read-only peer import!)
    w36c1 = json.loads((BRIDGE / "compass_wave36c1_cwall3_nonlinear_t4_strike_results.json").read_text(encoding="ascii"))
    qv = w36c1["qemu_vectors"]
    b2 = bytearray(struct.pack("<2I", 0x31393546, 2))
    for row in qv["matrices"]:
        b2.extend(struct.pack("<4H", *(int(c) for c in row)))
    for tbl in qv["packed_tables_5x256_bytes"]:
        b2.extend(bytes(int(x) for x in tbl))
    assert len(b2) == 1320
    return bytes(b0), bytes(b1), bytes(b2)


# ==================== PILLAR 5: BLIND PHYSICS (OP 53 48-TRIAL MUSIC & OP 54 CHERN/HN/RMT) ====================
def build_op53_blind_48trials() -> Tuple[bytes, bytes, List[List[float]]]:
    """48 completely blind trials with model_p = 0 (AUTO-ORDER! Guest is NOT told how many tones!):
       Boot A (24 signal trials): 12 Rayleigh-limit close pairs (delta=0.58..0.78 bins) +
                                  12 weak second-tone pairs (-7..-9 dB, delta=1.8..3.2 bins)
       Boot B (24 white-noise null trials): pure complex white noise -> must declare 0/24 peaks!"""
    rng = np.random.default_rng(202612153)
    N = 64
    n = np.arange(N, dtype=np.float64)

    def mk_blk(freqs: List[float], amps: List[float], nstd: float) -> bytes:
        sig = np.zeros(N, dtype=np.complex128)
        for fb, amp in zip(freqs, amps):
            ph0 = rng.uniform(0.0, 2.0 * math.pi)
            sig += amp * np.exp(1j * (2.0 * math.pi * fb * n / N + ph0))
        if nstd > 0.0:
            sig += rng.normal(0.0, nstd, N) + 1j * rng.normal(0.0, nstd, N)
        xr = np.clip(np.round(sig.real), -3000, 3000).astype(np.int16)
        xi = np.clip(np.round(sig.imag), -3000, 3000).astype(np.int16)
        # model_p = 0 -> BLIND AUTO-ORDER!
        return struct.pack("<I", 0) + xr.tobytes() + xi.tobytes()

    truth_sig: List[List[float]] = []
    ba = bytearray(struct.pack("<II", 0x3133354D, 24))
    for t in range(12):
        f1 = float(rng.uniform(5.0, 55.0))
        df = float(rng.uniform(0.58, 0.78))
        truth_sig.append(sorted([f1, f1 + df]))
        ba.extend(mk_blk([f1, f1 + df], [1000.0, 1000.0], 14.0))
    for t in range(12):
        f1 = float(rng.uniform(5.0, 52.0))
        df = float(rng.uniform(1.8, 3.2))
        truth_sig.append(sorted([f1, f1 + df]))
        ba.extend(mk_blk([f1, f1 + df], [1100.0, 420.0], 12.0))

    bb = bytearray(struct.pack("<II", 0x3133354D, 24))
    for t in range(24):
        bb.extend(mk_blk([], [], 900.0))
    return bytes(ba), bytes(bb), truth_sig


def build_op54_blind_physics_payload() -> Tuple[bytes, Dict[str, Any]]:
    """100% blind host-supplied polygons (rotated + near-zero fail-closed), SO(3)-rotated S^2 loops,
    2D QWZ Chern masses [-1.0, +1.0, +3.0, -3.0], Hatano-Nelson (t_R, t_L, E), and blind IPR vectors!"""
    rng = random.Random(202612154)
    # 5 complex polygons: W=+1 rotated, W=-1 reversed, W=+2, W=0 offset, and near-zero vertex (must fail closed!)
    phi0 = rng.uniform(0.3, 2.7)
    def mk_poly(wind: int, ox: float = 0.0, oy: float = 0.0, rad: float = 2800.0) -> Tuple[List[int], List[int]]:
        zr, zi = [], []
        for k in range(16):
            th = phi0 + 2.0 * math.pi * wind * k / 16.0
            zr.append(int(round(ox + rad * math.cos(th))))
            zi.append(int(round(oy + rad * math.sin(th))))
        return zr, zi

    p_p1 = mk_poly(+1)
    p_m1 = mk_poly(-1)
    p_p2 = mk_poly(+2)
    p_0  = mk_poly(+1, ox=3400.0, oy=500.0, rad=900.0)
    p_bad_zr, p_bad_zi = mk_poly(+1)
    p_bad_zr[5] = 0; p_bad_zi[5] = 0  # near-zero vertex -> must return ok=false!
    wloops = [p_p1, p_m1, p_p2, p_0, (p_bad_zr, p_bad_zi)]

    # 3 SO(3)-rotated S^2 octant loops (+90 deg, -90 deg, 0 deg backtrack)
    u_vec = np.array([1.0, 2.0, -1.0]); u_vec /= np.linalg.norm(u_vec)
    # Random orthogonal rotation matrix R in SO(3)
    qr_q, _ = np.linalg.qr(np.random.default_rng(54).normal(size=(3, 3)))
    if np.linalg.det(qr_q) < 0:
        qr_q[:, 0] *= -1.0
    oct_base = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64) @ qr_q.T
    oct_fwd = [tuple(int(round(c * 4096.0)) for c in row) for row in oct_base]
    oct_rev = [oct_fwd[0], oct_fwd[2], oct_fwd[1]]
    oct_bt  = [oct_fwd[0], oct_fwd[1], oct_fwd[0]]
    sloops = [oct_fwd, oct_rev, oct_bt]

    # 2D QWZ Chern Insulator masses (Q12): -1.0 (C=-1), +1.0 (C=+1), +3.0 (C=0), -3.0 (C=0)
    qwz_masses = [-4096, 4096, 12288, -12288]
    # Hatano-Nelson probes (t_R, t_L, E_re, E_im) in Q12:
    #   (1) t_R=2400, t_L=800, E=(400, 100) inside -> W = +1
    #   (2) t_R=800, t_L=2400, E=(400, 100) inside -> W = -1
    #   (3) t_R=2400, t_L=800, E=(5000, 0) outside -> W = 0
    hn_probes = [(2400, 800, 400, 100), (800, 2400, 400, 100), (2400, 800, 5000, 0)]
    ipr_loc = [4096] + [0] * 15
    ipr_uni = [1024] * 16

    buf = bytearray(struct.pack("<7I", 0x31343554, 0x54151541, len(wloops), len(sloops), len(qwz_masses), len(hn_probes), 24))
    for zr, zi in wloops:
        buf.extend(struct.pack("<I", len(zr)))
        buf.extend(struct.pack(f"<{len(zr)}h", *zr))
        buf.extend(struct.pack(f"<{len(zi)}h", *zi))
    for sl in sloops:
        buf.extend(struct.pack("<I", len(sl)))
        for pt in sl:
            buf.extend(struct.pack("<3h", *pt))
    buf.extend(struct.pack(f"<{len(qwz_masses)}i", *qwz_masses))
    for tr, tl, er, ei in hn_probes:
        buf.extend(struct.pack("<4i", tr, tl, er, ei))
    buf.extend(struct.pack("<16h", *ipr_loc))
    buf.extend(struct.pack("<16h", *ipr_uni))
    return bytes(buf), {"expected_qwz_chern": [1, -1, 0, 0], "expected_hn_w": [1, -1, 0]}


def main(build=None) -> int:
    if SCRATCH is None or OUT_JSON is None:
        prepare_run()
    if not __debug__:
        raise RuntimeError("Checks require Python assertions")
    t_all0 = time.perf_counter()
    print("=" * 92)
    print("GRAND UNIFICATION V15.1: MODULAR CORE REVISION 2 (59 OPCODES, 21-TU KVM KERNEL)")
    print("=" * 92)

    # 0. Compile & Objdump Audit
    if build is None:
        build = compile_vm_v151(SCRATCH)
    elf = build["elf_path"]
    print(
        f"[BUILD] 21-TU ELF={build['elf_bytes']:,}B sha={build['elf_sha256'][:16]} "
        f"full={build['full_build_s']}s inc={build['incremental_plugin_rebuild_s']}s "
        f"4TU_backcompat={build['v11_4tu_backcompat_linked']} V10={build['untouched_v10_c_sha256']} banned=0"
    )

    # 1. OP 42 Registry Introspect
    b_reg = run_kvm_checked(elf, 42, b"", 0x15100042, "v151_op42_registry", core_id=0)
    n_mods = b_reg["data"]["n_registered_modules"]
    assert b_reg["data"]["stage_commit_version"] == 1
    assert n_mods == 57 and b_reg["data"]["hardening_version"] == 151, f"Unexpected registry: {b_reg['data']}"
    print(f"[REG  ] OP 42: {n_mods} leaf modules + OP 18 + OP 44 = {n_mods + 2} opcodes (hardening_v=151, RAM=EXACT)")

    # 2. Pillar 1: 12-Core Parallel KVM Adversarial Chaos Torture (72 hostile packets!)
    hostile = generate_72_hostile_packets()
    chaos = run_12core_chaos_certifier(elf, hostile)
    print(
        f"[CHAOS] 12-Core KVM Torture: {chaos['n_rejected_fail_closed']}/{chaos['n_hostile_packets']} "
        f"rejected ({chaos['verified_restorations']} tape hashes verified, {chaos['rejected_before_init']} pre-init) in {chaos['wall_s']}s "
        f"({chaos['concurrent_overlap_x']}x measured overlap across 12 cores)"
    )

    # 3. Pillar 2: SAT and UNSAT controls with Z3 timings
    p56_unsat_pay, cnf_unsat, meta_u = build_blind_expander_tseitin_3cnf(170, seed=20261215, unsat=True, n_mask_clauses=510)
    p56_sat_pay, cnf_sat, meta_s = build_blind_highrank_sat_3cnf(200, n_xor=188, n_mask_clauses=256, seed=20261216)
    z3_unsat = benchmark_z3_cdcl(meta_u["n_vars"], cnf_unsat, timeout_ms=5000)
    z3_sat = benchmark_z3_cdcl(meta_s["n_vars"], cnf_sat, timeout_ms=5000)
    b56_u_a = run_kvm_checked(elf, 56, p56_unsat_pay, 0x56A10001, "v151_op56_unsat_A", core_id=1)
    b56_u_b = run_kvm_checked(elf, 56, p56_unsat_pay, 0x56B20002, "v151_op56_unsat_B", core_id=2)
    b56_s   = run_kvm_checked(elf, 56, p56_sat_pay,   0x56C30003, "v151_op56_sat",     core_id=3)
    d56_u, d56_s = b56_u_a["data"], b56_s["data"]
    assert d56_u["semantic_sha256"] == b56_u_b["data"]["semantic_sha256"], "OP 56 seed invariance broken!"
    assert d56_u["xor_auto_extracted"] == 170 and d56_u["hybrid_gf2_probsat"]["parity_unsat"] is True
    assert d56_s["xor_auto_extracted"] == 188 and d56_s["hybrid_gf2_probsat"]["full_cnf_unsat"] == 0
    assert d56_s["pure_probsat"]["best_unsat"] > 0
    print(
        f"[OP 56] Checked parity certificate and SAT witness:\n"
        f"        UNSAT n=255 (1,190 raw clauses): Z3 CDCL={z3_unsat['z3_status']} ({z3_unsat['z3_ms']}ms), "
        f"Pure ProbSAT={d56_u['pure_probsat']['best_unsat']} unsatisfied clauses vs OP 56 KVM={b56_u_a['vm_s']}s "
        f"(auto-extracted 170/170 XOR -> PARITY_UNSAT row {d56_u['hybrid_gf2_probsat']['contra_row']}!)\n"
        f"        SAT   n=200 (1,008 raw clauses): Z3 CDCL={z3_sat['z3_status']} ({z3_sat['z3_ms']}ms), "
        f"Pure ProbSAT={d56_s['pure_probsat']['best_unsat']} unsatisfied clauses vs OP 56 KVM={b56_s['vm_s']}s "
        f"(auto-extracted 188/188 XOR, 0 UNSAT across ALL 1,008 clauses!)"
    )

    # 4. Pillar 3: Self-Healing OP 44 + OP 55 Blind Flinch + Compass Descent.lean 2-Cycle Escape
    p55_m0, m55 = build_op55_blind_mode0_payload(trigger_tick=11)
    p44_heal = build_self_healing_op44_ir(p55_m0)
    b44_heal = run_kvm_checked(elf, 44, p44_heal, 0x44550001, "v151_op44_self_heal", core_id=4)
    d44 = b44_heal["data"]
    d55_inner = b44_heal["stages"][0]
    assert d55_inner["boundary_detector"]["indices"] == m55["true_boundaries"]
    assert d55_inner["boundary_detector"]["smooth_ctrl_fp"] == 0
    assert d55_inner["anti_crystallization"]["max_norm_drift"] == 0
    assert d55_inner["cybernetic_flinch"]["flinch_tick"] == 11 and d55_inner["cybernetic_flinch"]["bus_alert_emitted"] is True
    assert d44["executed_nodes"] == [0, 2] and d44["branch_decisions"] == [1, 1] and d44["final_bus"][6] == 0xF11C0001
    assert d44["bus_mask_violation"] is False and d44["executed_opcodes"] == [55, 55]
    recovered = b44_heal["stages"][1]
    assert recovered["prefix_length"] == 11 and recovered["mode"] == "recover_prefix"
    assert recovered["prefix"] == list(struct.unpack_from("<11I", p55_m0, 544))
    assert recovered["prefix_sha256"] == hashlib.sha256(p55_m0[544:588]).hexdigest()

    p55_ord = build_compass_2cycle_panel(24, seed=20261215, phase_swapped=False)
    p55_swp = build_compass_2cycle_panel(24, seed=20261299, phase_swapped=True)
    b55_ord = run_kvm_checked(elf, 55, p55_ord, 0x55C10001, "v151_op55_compass_ord", core_id=5)
    b55_swp = run_kvm_checked(elf, 55, p55_swp, 0x55C20002, "v151_op55_compass_swp", core_id=6)
    co, cs = b55_ord["data"]["compass_escape"], b55_swp["data"]["compass_escape"]
    assert co["greedy_2cycles"] == 24 and co["greedy_solved"] == 0
    assert co["accept_worse_incumbent_solved"] == 24 and cs["accept_worse_incumbent_solved"] == 24
    print(
        f"[OP 44+55] Prefix recovery IR: nodes={d44['executed_nodes']} (recovered 11 deltas, "
        f"bus[6]=0x{d44['final_bus'][6]:08X}, bnd={d55_inner['boundary_detector']['indices']}, 0 drift, RAM=EXACT)\n"
        f"           Compass 2-Cycle Escape (24 Ordinary / 24 Swapped):\n"
        f"             Greedy={co['greedy_solved']}/24 ({co['greedy_2cycles']} 2-cycles) | "
        f"Ban-Return={co['ban_return_solved']}/24 ({cs['ban_return_solved']}/24 swp) | "
        f"Accept-Worse+Incumbent={co['accept_worse_incumbent_solved']}/24 ({cs['accept_worse_incumbent_solved']}/24 swp)!"
    )

    # 5. Synthetic neural projections, GF(65521), vote consistency and geometry.
    eb_w, _ = u3.train_eigen_buddy_log1p()
    p52_pay, m52 = build_op52_blind_payload(eb_w)
    b52 = run_kvm_checked(elf, 52, p52_pay, 0x52150001, "v151_op52_blind", core_id=7)
    d52 = b52["data"]
    def pop16(x: int) -> int: return bin(x & 0xFFFF).count("1")
    def pop32(x: int) -> int: return bin(x & 0xFFFFFFFF).count("1")
    s_mask = m52["sealed_sign_mask"]
    arm_accs = {
        a["name"]: {
            "acc_0pct": 16 - pop16(a["pred_mask_0pct"] ^ s_mask),
            "acc_25pct": 16 - pop16(a["pred_mask_25pct"] ^ s_mask),
            "gram_max_q12": a["gram_max_q12"],
        }
        for a in d52["arms"]
    }
    j_truth = m52["sealed_j_truth_mask"]
    jproj_acc = 32 - pop32(d52["jspace_blind"]["jproj_pred_mask"] ^ j_truth)
    jlin_acc  = 32 - pop32(d52["jspace_blind"]["jlin_pred_mask"] ^ j_truth)
    assert arm_accs["qr_orthonormal_svh"]["acc_0pct"] == 16
    # Test the integer operation without requiring either estimator to win.
    coeffs = np.frombuffer(p52_pay[-6144:], "<i2").astype(np.int64).reshape(3, 32, 32)
    for i, name in enumerate(("jproj_pred_mask", "jlin_pred_mask")):
        mask = sum(int(v >= -2048) << j for j, v in enumerate(coeffs[2] @ coeffs[i, 0]))
        assert mask == d52["jspace_blind"][name]
    print(
        f"[OP 52] Codebook and matched readers: QR={arm_accs['qr_orthonormal_svh']['acc_0pct']}/16 "
        f"(25%={arm_accs['qr_orthonormal_svh']['acc_25pct']}/16), Kanerva={arm_accs['kanerva_random_bipolar']['acc_0pct']}/16, "
        f"Unrel={arm_accs['unrelated_negative_ctrl']['acc_0pct']}/16 | "
        f"Synthetic held-out ridge={jproj_acc}/32 vs centroid={jlin_acc}/32"
    )

    p57_clean, m57c = build_op57_blind_payload(eb_w, poison_primon_row=255)
    p57_pois, m57p  = build_op57_blind_payload(eb_w, poison_primon_row=3)
    b57_c = run_kvm_checked(elf, 57, p57_clean, 0x57C10001, "v151_op57_clean", core_id=8)
    b57_p = run_kvm_checked(elf, 57, p57_pois,  0x57C20002, "v151_op57_poison", core_id=9)
    d57c, d57p = b57_c["data"], b57_p["data"]
    assert d57c["factored_causal"]["max_dense_err_q12"] <= 4
    assert d57c["factored_causal"]["single_limb_kill_steps_changed"] == 4
    assert d57c["hayden_preskill_patch"]["l1_after"] < d57c["hayden_preskill_patch"]["l1_before"] // 20
    assert d57c["hayden_preskill_patch"]["base_weights_unchanged"] is True
    assert d57c["dpr_kernel_recomputed"]["low_at_or_below_cutoff"] is True and d57c["dpr_kernel_recomputed"]["full_above_cutoff"] is True
    assert d57c["plv_sentinel"]["clean_kept_compressed"] is True and d57c["plv_sentinel"]["corrupt_triggered_fallback"] is True
    assert d57c["mtp_partial_rollback"]["accepted_prefix"] == 2 and d57c["mtp_partial_rollback"]["prefix_sha_exact"] is True
    assert d57c["primon_receiver_solve"]["verified_rows"] == 8 and d57c["primon_receiver_solve"]["fallback_rows"] == 0
    assert d57c["primon_receiver_solve"]["p0"] == m57c["true_p0"]
    assert d57c["dpr_kernel_recomputed"]["diagnostic_only"] is True
    assert d57c["first_step_flip"]["independent"]["changed_mask"] == 1
    assert d57c["first_step_flip"]["feedback"]["valid"]
    assert d57c["first_step_flip"]["feedback"]["changed_mask"] & 0b1110
    for d, payload in [(d57c, p57_clean), (d57p, p57_pois)]:
        solution = d["primon_receiver_solve"]
        assert solution["solution"] == list(struct.unpack_from("<8H", payload, len(payload)-48))
        assert solution["p0"] == m57c["true_p0"] and solution["final_verified_rows"] == 8
    assert d57p["primon_receiver_solve"]["fallback_applied"] is True
    assert d57p["primon_receiver_solve"]["fallback_rows"] >= 1 and d57p["primon_receiver_solve"]["verified_rows"] < 8
    print(
        f"[OP 57] Synthetic spectrum and GF(65521) solve: 4-step max_err={d57c['factored_causal']['max_dense_err_q12']} Q12, "
        f"independent probe changes={d57c['factored_causal']['single_limb_kill_steps_changed']}/4, "
        f"dense fallback mask={d57c['factor_check']['dense_fallback_mask']:#06b}, "
        f"Rank-4 Patch L1 {d57c['hayden_preskill_patch']['l1_before']}->{d57c['hayden_preskill_patch']['l1_after']}, "
        f"Kernel D_pr={d57c['dpr_kernel_recomputed']['low_rank_dpr_q8']/256:.2f} vs {d57c['dpr_kernel_recomputed']['full_rank_dpr_q8']/256:.2f}, "
        f"Primon clean={d57c['primon_receiver_solve']['verified_rows']}/8 vs poison_fb={d57p['primon_receiver_solve']['fallback_rows']}/8"
    )

    p58_pay, m58 = build_op58_blind_payload()
    b58 = run_kvm_checked(elf, 58, p58_pay, 0x58150001, "v151_op58_blind", core_id=10)
    d58 = b58["data"]
    assert d58["identity_authenticated"] is False and d58["vote_format"] == "T582"
    assert d58["consensus_rounds"] == m58["expected_rounds"]
    assert d58["four_snapshot"]["t2_clean_score"] == m58["expected_t2_dot"]
    assert d58["four_snapshot"]["t2_skip_sub_corrupted"] is True
    assert d58["triangulation"][0]["score"] > 3800 and d58["triangulation"][1]["score"] <= 20 and d58["triangulation"][2]["score"] <= 20
    assert d58["dihedral_fold"]["cos_diff"] <= 2 and d58["dihedral_fold"]["quad_sin_diff"] > 2000
    print(
        f"[OP 58] Public vote consistency={d58['consensus_rounds']}, "
        f"Triang=[{d58['triangulation'][0]['score']},{d58['triangulation'][1]['score']},{d58['triangulation'][2]['score']}], "
        f"4-Snap T2={d58['four_snapshot']['t2_clean_score']} (exact!), Dihedral cos={d58['dihedral_fold']['cos_diff']} vs sin={d58['dihedral_fold']['quad_sin_diff']}"
    )

    p59_0, p59_1, p59_2 = build_op59_payloads()
    b59_0 = run_kvm_checked(elf, 59, p59_0, 0x59000001, "v151_op59_b16",     core_id=11)
    b59_1 = run_kvm_checked(elf, 59, p59_1, 0x59010002, "v151_op59_primon92", core_id=0)
    b59_2 = run_kvm_checked(elf, 59, p59_2, 0x59020003, "v151_op59_w411",    core_id=1)
    d59_0, d59_1, d59_2 = b59_0["data"], b59_1["data"], b59_2["data"]
    assert d59_0["sign_graphs_exact"] == 16 and d59_0["anchor_k0_healed"] == 6
    assert d59_1["zero_mass_ok"] == 4 and d59_1["trans_inv_ok"] == 4 and d59_1["cheb_mid_ok"] == 4 and d59_1["jung_radius_tight_certified"] is True
    assert d59_2["states_exact"] == 32768 and d59_2["states_restored"] == 32768 and d59_2["nk1_omit_f0_errs"] == 15104
    print(
        f"[OP 59] Generated geometry controls:\n"
        f"        Wave 36A1 B_16 1-Fault Compass: {d59_0['sign_graphs_exact']}/16 sign graphs, {d59_0['anchor_k0_healed']}/6 anchor k=0 healed!\n"
        f"        Synthetic 92-site Chebyshev + Jung: 4/4 zero-mass, 4/4 gain-inv, 4/4 midpoint, Jung 3*R^2>D^2=CERTIFIED!\n"
        f"        Wave 36C1 W_{{4,11}} Bijective AND_4: {d59_2['states_exact']}/32768 exact, {d59_2['states_restored']}/32768 restored, NK1={d59_2['nk1_omit_f0_errs']} errs!"
    )

    # Pillar 5 measures generated MUSIC, QWZ and random-matrix fixtures.
    p53_sig, p53_noise, truth_53 = build_op53_blind_48trials()
    b53_s = run_kvm_checked(elf, 53, p53_sig,   0x53010001, "v151_op53_24sig",   core_id=2)
    b53_n = run_kvm_checked(elf, 53, p53_noise, 0x53020002, "v151_op53_24noise", core_id=3)
    d53s, d53n = b53_s["data"], b53_n["data"]
    assert d53s["all_jacobi_certified"] is True and d53n["all_jacobi_certified"] is True
    sig_2peak_ok = 0
    errs_bins: List[float] = []
    peak_errors: List[float] = []
    dft_blurred_rayleigh = 0
    for idx, c in enumerate(d53s["cases"]):
        if idx < 12 and c["dft_peaks"] == 1:
            dft_blurred_rayleigh += 1
        if c["n_peaks"] == 2:
            pks = sorted(p / 16.0 for p in c["peaks_q4"])
            tr = truth_53[idx]
            e_max = max(abs(pks[0] - tr[0]), abs(pks[1] - tr[1]))
            errs_bins.append(e_max)
            peak_errors.extend(pks[i] - tr[i] for i in range(2))
            if e_max <= 0.25:
                sig_2peak_ok += 1
    noise_fp = sum(1 for c in d53n["cases"] if c["n_peaks"] > 0)
    assert noise_fp == 0, f"OP 53 white noise FP: {noise_fp}/24"
    assert sig_2peak_ok >= 22, f"OP 53 blind auto-order resolved only {sig_2peak_ok}/24"
    peak_rmse = round(math.sqrt(sum(e*e for e in peak_errors) / len(peak_errors)), 4)
    rmse_bins = round(math.sqrt(sum(e * e for e in errs_bins) / max(1, len(errs_bins))), 4)
    print(
        f"[OP 53] Blind Auto-Order MUSIC (48 Trials, model_p=0, 0.0625-bin parabolic): "
        f"{sig_2peak_ok}/24 two-tone resolved (DFT blurred {dft_blurred_rayleigh}/12 Rayleigh pairs into 1 peak!), "
        f"per-peak RMSE={peak_rmse} bins, RMS worst={rmse_bins}, white-noise FP={noise_fp}/24"
    )

    p54_pay, m54 = build_op54_blind_physics_payload()
    b54 = run_kvm_checked(elf, 54, p54_pay, 0x54010001, "v151_op54_physics", core_id=4)
    d54 = b54["data"]
    got_w = [(x["W"], x["ok"]) for x in d54["winding"]]
    got_qwz = [x["C"] for x in d54["qwz_chern"]]
    got_hn  = [x["W"] for x in d54["hatano_nelson"]]
    rmt = d54["rmt"]
    assert (rmt["goe_n"], rmt["gue_n"], rmt["poisson_n"]) == (24, 16, 24)
    assert all(x["valid"] for x in d54["qwz_chern"])
    r_poi = round(rmt["poisson_r_q12"] / 4096.0, 3)
    r_goe = round(rmt["goe_r_q12"] / 4096.0, 3)
    r_gue = round(rmt["gue_r_q12"] / 4096.0, 3)
    assert got_w == [(1, True), (-1, True), (2, True), (0, True), (0, False)]
    assert abs(d54["holonomy_ddeg"][0] - 900) <= 25 and abs(d54["holonomy_ddeg"][1] + 900) <= 25 and abs(d54["holonomy_ddeg"][2]) <= 10
    assert got_qwz == m54["expected_qwz_chern"]
    assert got_hn  == m54["expected_hn_w"]
    assert r_poi < r_goe < r_gue
    print(
        f"[OP 54] Blind 2D Physics + RMT: Winding={got_w} (near-zero rejected!), "
        f"SO(3) Holonomy={[round(x/10.0,1) for x in d54['holonomy_ddeg']]} deg, "
        f"2D QWZ Chern={got_qwz}, Hatano-Nelson={got_hn}, "
        f"<r> Poisson(24)={r_poi} < GOE(24)={r_goe} < GUE(16)={r_gue}"
    )

    total_s = round(time.perf_counter() - t_all0, 2)
    doc = {
        "schema_version": "1.4.0",
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "title": "V15.1 modular kernel revision 2 (59 opcodes, 20 C units and Multiboot)",
        "branch_status": "OPEN",
        "total_wall_s": total_s,
        "build": {k: (str(v) if isinstance(v, Path) else v) for k, v in build.items()},
        "registry_op42": b_reg["data"],
        "pillar1_12core_chaos_torture": chaos,
        "pillar2_blind_wall4_n255": {
            "z3_unsat": z3_unsat, "z3_sat": z3_sat,
            "kvm_unsat": d56_u, "kvm_unsat_s": b56_u_a["vm_s"],
            "kvm_sat": d56_s, "kvm_sat_s": b56_s["vm_s"],
        },
        "pillar3_self_healing_compass": {
            "op44_self_heal_flinch": d44,
            "op55_inner_flinch": d55_inner, "recovery": recovered,
            "compass_ordinary_24": co,
            "compass_swapped_24": cs,
        },
        "pillar4_neo_primon_wave36": {
            "op52_blind_arms": arm_accs,
            "op52_blind_jspace_acc": jproj_acc,
            "op52_fixed_linear_acc": jlin_acc,
            "op52_matched_readers": {"synthetic": True, "train": 256, "test": 32,
                                     "ridge_correct": jproj_acc, "centroid_correct": jlin_acc},
            "op57_clean": d57c, "op57_poison": d57p,
            "op58_blind": d58,
            "op59_wave36_b16": d59_0,
            "op59_primon266_92site": d59_1,
            "op59_wave36_w411": d59_2,
        },
        "pillar5_blind_physics": {
            "op53_auto_order_24sig_ok": sig_2peak_ok,
            "op53_dft_blurred_rayleigh": dft_blurred_rayleigh,
            "op53_rms_worst_peak_bins": rmse_bins,
            "op53_rmse_bins": peak_rmse, "op53_matched_peaks": len(peak_errors),
            "op53_white_noise_fp": noise_fp,
            "op54_winding": got_w,
            "op54_holonomy_ddeg": d54["holonomy_ddeg"],
            "op54_qwz_chern": got_qwz,
            "op54_hatano_nelson": got_hn,
            "op54_dimensions": {"poisson": 24, "goe": 24, "gue": 16},
            "op54_rmt_r": {"poisson": r_poi, "goe": r_goe, "gue": r_gue},
        },
    }
    with OUT_JSON.open("x", encoding="ascii") as output:
        json.dump(doc, output, indent=2, sort_keys=True)
        output.write("\n")
    print("=" * 92)
    print(f"V15.1 native tests passed under QEMU/KVM in {total_s}s. Saved {OUT_JSON}")
    print("=" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
