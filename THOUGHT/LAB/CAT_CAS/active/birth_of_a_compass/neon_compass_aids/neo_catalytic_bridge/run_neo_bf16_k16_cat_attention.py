#!/usr/bin/env python3
"""Wave 51B: Disk-Backed MAP_SHARED BF16 K=16 Catalytic Product & Crash-Recovery Bridge Runner.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_neo_bf16_k16_cat_attention.py

Compiles `neo_bf16_k16_cat_attention.c` with `-march=x86-64 -mno-avx -mno-avx2 -mno-bmi -mno-bmi2`,
verifies disk-backed filesystem mount (process-crash consistency, not power-loss durability),
runs prefix-aware `objdump -d` (0 AVX/AVX2/BMI1/BMI2) and checked `nm -u`/`gcc -E` (0 project/linked
SHM APIs), verifies 4,096 normal + 12 IEEE-754 edge-case BF16 4-nibble H_3 products + 3-window
nonzero-edge PUSH_FWD SIGKILL healing (`mciv_max_reads == 4`), cleans up temporary scratch files,
and freezes deterministic results on `--freeze`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[6]
SCRATCH_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "wave51b"
FROZEN_JSON = SCRIPT_DIR / "neo_bf16_k16_cat_attention_results.json"

INSN_PREFIXES = frozenset({
    "lock", "rep", "repz", "repe", "repnz", "repne",
    "data16", "addr16", "bnd", "notrack", "cs", "ds", "es", "fs", "gs", "ss",
})
BANNED_MNEM_RX = re.compile(
    r"^(?:v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|tzcnt|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx)$"
)
SHM_API_RX = re.compile(r"\b(?:shm_open|shmget|shmat|shmdt|shmctl|memfd_create|sem_open|mq_open)\b")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def detect_fstype(path: Path) -> str:
    proc = subprocess.run(["df", "-T", str(path)], capture_output=True, text=True, check=False, timeout=15)
    if proc.returncode != 0:
        return "unknown"
    lines = proc.stdout.strip().splitlines()
    if len(lines) >= 2:
        cols = lines[1].split()
        if len(cols) >= 2:
            return cols[1]
    return "unknown"


def audit_binary(exe: Path, src_c: Path) -> Dict[str, Any]:
    env = dict(os.environ, LC_ALL="C")
    dis = subprocess.run(["objdump", "-d", str(exe)], capture_output=True, text=True, check=False, timeout=30, env=env)
    if dis.returncode != 0:
        raise RuntimeError(f"objdump failed: {dis.stderr}")
    banned = total = 0
    saw_main = False
    for line in dis.stdout.splitlines():
        if "<main>:" in line:
            saw_main = True
        parts = line.split("\t")
        if len(parts) >= 3:
            toks = parts[2].strip().split()
            if not toks:
                continue
            total += 1
            idx = 0
            while idx < len(toks) and toks[idx] in INSN_PREFIXES:
                idx += 1
            mnem = toks[idx] if idx < len(toks) else toks[0]
            if BANNED_MNEM_RX.fullmatch(mnem):
                banned += 1
    nm = subprocess.run(["nm", "-u", str(exe)], capture_output=True, text=True, check=False, timeout=30, env=env)
    if nm.returncode != 0:
        raise RuntimeError(f"nm -u failed: {nm.stderr}")
    nm_hits = [ln.strip() for ln in nm.stdout.splitlines() if SHM_API_RX.search(ln)]
    pp = subprocess.run(
        ["gcc", "-E", "-std=c11", "-I", str(SCRIPT_DIR), str(src_c)],
        capture_output=True, text=True, check=False, timeout=30, env=env,
    )
    if pp.returncode != 0:
        raise RuntimeError(f"gcc -E failed: {pp.stderr}")
    in_sys = False
    pp_hits: List[str] = []
    for ln in pp.stdout.splitlines():
        if ln.startswith("# "):
            in_sys = ('"/usr/' in ln) or ('"<built-in>"' in ln)
            continue
        if not in_sys:
            pp_hits.extend(SHM_API_RX.findall(ln))
    return {
        "total_insns_decoded_gt_200": total > 200,
        "saw_main_symbol": saw_main,
        "banned_avx_avx2_bmi1_bmi2_insns": banned,
        "nm_undefined_shm_symbols": nm_hits,
        "preprocessed_project_shm_tokens": pp_hits,
        "zero_direct_and_linked_shm": (len(nm_hits) == 0 and len(pp_hits) == 0),
    }


def run_bridge(freeze: bool) -> Dict[str, Any]:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    src_c = SCRIPT_DIR / "neo_bf16_k16_cat_attention.c"
    hdr_h = SCRIPT_DIR / "libcatmem_crashsafe_v2.h"
    fstype = detect_fstype(SCRATCH_DIR)
    is_disk_backed = fstype not in ("tmpfs", "ramfs", "unknown")

    exe = SCRATCH_DIR / f"neo_bf16_k16_cat_attention_{os.getpid()}"
    slab = SCRATCH_DIR / f"bf16_k16_slab_{os.getpid()}.bin"
    try:
        comp = subprocess.run(
            [
                "gcc", "-O3", "-std=c11", "-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
                "-Wall", "-Wextra", "-Werror", "-I", str(SCRIPT_DIR), str(src_c), "-o", str(exe),
            ],
            capture_output=True, text=True, check=False, timeout=60,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"Compile failed:\n{comp.stderr}")

        bin_audit = audit_binary(exe, src_c)
        run = subprocess.run([str(exe), str(slab)], capture_output=True, text=True, check=False, timeout=60)
        if run.returncode != 0:
            raise RuntimeError(f"Bridge run failed (rc={run.returncode}):\n{run.stdout}\n{run.stderr}")
        obs = json.loads(run.stdout.strip())
    finally:
        exe.unlink(missing_ok=True)
        slab.unlink(missing_ok=True)

    all_ok = bool(
        is_disk_backed
        and obs["sha256_kat_abc_ok"] is True
        and obs["k_banks"] == 16
        and obs["payload_bytes"] == 4194304
        and obs["bf16_h3_normal_exact"] == 4096
        and obs["bf16_ieee754_edge_exact"] == 12
        and obs["t0_concurrent_exact"] is True
        and obs["t2_s5_concurrent_exact"] is True
        and obs["sigkill_windows_tested"] == 3
        and obs["pre_kill_mutation_verified"] == 3
        and obs["live_pid_refused"] == 3
        and obs["sigkill_healed_sha256"] == 3
        and obs["post_recover_headers_clean"] == 3
        and obs["mciv_sampled_words_checked"] == 256
        and obs["mciv_drift_errors"] == 0
        and obs["mciv_sampled_nonfinite_errors"] == 0
        and obs["mciv_max_reads"] == 4
        and obs["full_payload_4mib_sha256_exact"] is True
        and bin_audit["saw_main_symbol"] is True
        and bin_audit["total_insns_decoded_gt_200"] is True
        and bin_audit["banned_avx_avx2_bmi1_bmi2_insns"] == 0
        and bin_audit["zero_direct_and_linked_shm"] is True
    )

    res: Dict[str, Any] = {
        "schema_version": "wave51b_neo_bf16_k16_cat_attention_v2",
        "research_gate": "diagnostic disk-backed bf16 k16 multi-bank catalytic product parity and 3-window nonzero-edge sigkill recovery",
        "source_sha256": {
            "c_src": sha256_file(src_c),
            "header_h": sha256_file(hdr_h),
            "runner_py": sha256_file(Path(__file__).resolve()),
        },
        "scratch_disk_backed_verified": is_disk_backed,
        "bridge_observations": obs,
        "binary_disassembly_and_shm_audit": bin_audit,
        "honest_scope": (
            "Verifies elementwise BF16 4-nibble H_3 product parity (4,096 normal + 12 IEEE-754 special cases), "
            "simultaneous T0/T2 preservation, and serialized 3-window process-crash SIGKILL healing with real "
            "deg_in=2 PUSH_FWD reconstruction (mciv_max_reads == 4) over disk-backed MAP_SHARED; not full "
            "Transformer softmax and not physical power-loss durability."
        ),
        "all_invariants_passed": all_ok,
    }

    payload = json.dumps(res, indent=2) + "\n"
    if freeze:
        if not all_ok:
            raise RuntimeError("Refusing --freeze while all_invariants_passed is False")
        tmp = FROZEN_JSON.with_suffix(".json.tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, FROZEN_JSON)
    else:
        (SCRATCH_DIR / FROZEN_JSON.name).write_text(payload, encoding="utf-8")
        if FROZEN_JSON.exists() and json.loads(FROZEN_JSON.read_text(encoding="utf-8")) != res:
            raise RuntimeError("Scratch replay diverged from FROZEN_JSON")
    return res


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description="Wave 51B BF16 K=16 Catalytic Product & Crash-Recovery Bridge")
    ap.add_argument("--freeze", action="store_true", help="Atomically write frozen JSON")
    args = ap.parse_args(argv)
    res = run_bridge(freeze=args.freeze)
    print(json.dumps(res, indent=2))
    return 0 if res["all_invariants_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
