#!/usr/bin/env python3
"""
v13_12core_kvm_orchestrator.py - True 12-Core Parallel Bare-Metal QEMU KVM Swarm Orchestrator.

Launches up to 12 simultaneous live bare-metal QEMU (-enable-kvm -cpu host -m 128M) virtual
machines pinned strictly to the 12 physical cores (0..11) of AMD Ryzen 9 5900X via taskset,
with complete per-worker artifact isolation (unique initrd, unique serial, unique deterministic
restart seed) and independent per-VM FIPS 180-4 SHA-256 dirty-RAM restoration verification!
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class KvmJobSpec:
    worker_id: int
    core_id: int
    tag: str
    opcode: int
    payload: bytes
    tape_seed: int
    mem_mb: int = 128
    timeout_s: int = 180


def _compute_expected_tape_sha(seed: int, cells: int = 4096) -> str:
    s = seed & 0xFFFFFFFF
    vals: List[int] = []
    for _ in range(cells):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        vals.append(s)
    return hashlib.sha256(struct.pack(f"<{cells}I", *vals)).hexdigest()


def _run_one_pinned_kvm(elf: Path, repo_root: Path, work_dir: Path, job: KvmJobSpec) -> Dict[str, Any]:
    holo_obj = {
        "schema_version": "1.4.0",
        "worker_id": job.worker_id,
        "core_id": job.core_id,
        "tag": job.tag,
        "opcode": job.opcode,
        "payload_bytes": len(job.payload),
    }
    holo_sha = hashlib.sha256(json.dumps(holo_obj, sort_keys=True).encode("ascii")).hexdigest()
    hdr = struct.pack(
        "<8sIIII32sII",
        b"HOLO140\x00", 1, job.opcode, 1, len(job.payload),
        bytes.fromhex(holo_sha), job.tape_seed & 0xFFFFFFFF, 0,
    )
    pkt = hdr + job.payload
    pkt_sha = hashlib.sha256(pkt).hexdigest()
    exp_tape_sha = _compute_expected_tape_sha(job.tape_seed)

    initrd = work_dir / f"w{job.worker_id:02d}_{job.tag}.holo.bin"
    serial = work_dir / f"w{job.worker_id:02d}_{job.tag}.serial.txt"
    initrd.write_bytes(pkt)
    if serial.exists():
        serial.unlink()

    rel_elf = os.path.relpath(elf, repo_root)
    rel_initrd = os.path.relpath(initrd, repo_root)
    rel_serial = os.path.relpath(serial, repo_root)

    cmd = [
        "taskset", "-c", str(job.core_id),
        "qemu-system-x86_64", "-m", f"{job.mem_mb}M",
        "-enable-kvm", "-cpu", "host",
        "-kernel", rel_elf,
        "-initrd", rel_initrd,
        "-display", "none",
        "-serial", f"file:{rel_serial}",
        "-monitor", "none",
        "-no-reboot",
        "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=job.timeout_s,
    )
    dt_s = round(time.perf_counter() - t0, 3)
    raw = serial.read_text(encoding="ascii", errors="replace") if serial.exists() else ""
    assert proc.returncode == 1, f"Worker {job.worker_id} (core {job.core_id}) rc={proc.returncode}: {raw[:300]} {proc.stderr[:300]}"
    assert "QEMU_JSON_BEGIN" in raw and "QEMU_JSON_END" in raw, f"Worker {job.worker_id} missing JSON"
    data = json.loads(raw.split("QEMU_JSON_BEGIN", 1)[1].split("QEMU_JSON_END", 1)[0].strip())
    assert data.get("mb_magic_ok") is True
    assert data["initrd_sha256"] == pkt_sha
    assert data["holo_json_sha256"] == holo_sha
    assert data["sha_tape_before"] == exp_tape_sha
    assert data["sha_tape_after"] == exp_tape_sha
    assert data["tape_restored_exact"] is True
    return {
        "worker_id": job.worker_id,
        "core_id": job.core_id,
        "tag": job.tag,
        "opcode": job.opcode,
        "vm_s": dt_s,
        "tape_restored_exact": True,
        "initrd_sha256": pkt_sha,
        "data": data,
    }


def run_parallel_kvm_batch(
    elf: Path,
    repo_root: Path,
    work_dir: Path,
    jobs: List[KvmJobSpec],
    max_workers: int = 12,
) -> Dict[str, Any]:
    """Execute N isolated bare-metal QEMU KVM guests simultaneously across physical cores 0..11."""
    work_dir.mkdir(parents=True, exist_ok=True)
    # Enforce unique worker IDs and unique tags to prevent file races
    assert len({j.worker_id for j in jobs}) == len(jobs), "Duplicate worker_id in parallel KVM batch!"
    assert len({j.tag for j in jobs}) == len(jobs), "Duplicate tag in parallel KVM batch!"

    t_wall0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(max_workers, len(jobs))) as pool:
        futs = [pool.submit(_run_one_pinned_kvm, elf, repo_root, work_dir, j) for j in jobs]
        for fut in as_completed(futs):
            results.append(fut.result())
    wall_s = round(time.perf_counter() - t_wall0, 3)
    results.sort(key=lambda r: r["worker_id"])

    sum_vm_s = round(sum(r["vm_s"] for r in results), 3)
    speedup_x = round(sum_vm_s / wall_s, 2) if wall_s > 0 else 1.0
    n_restored = sum(1 for r in results if r["tape_restored_exact"])
    assert n_restored == len(jobs)

    return {
        "n_vms": len(jobs),
        "cores_used": [j.core_id for j in jobs],
        "wall_s": wall_s,
        "sum_vm_s": sum_vm_s,
        "parallel_speedup_x": speedup_x,
        "efficiency_pct": round(100.0 * speedup_x / len(jobs), 1),
        "all_tapes_restored_exact": n_restored == len(jobs),
        "workers": results,
    }
