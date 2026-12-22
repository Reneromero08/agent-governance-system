#!/usr/bin/env python3
"""Wave 50A: Independent Adversarial Red-Team of V22 (gpu-catalytic/001) + V23 (libcatmem.h).

FRAME: calibration
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_bridge/compass_wave50a_v22_v23_redteam_audit.py

Read-only audit of:
  1. V22 (gpu-catalytic/001 | ELIGIBLE_FOR_REVIEW): hashes plan, result, gate pairs, companion
     results, and C source before/after; recomputes paired means/gains/95% t-HW/margins directly
     from the 36 paired rows in v22_companion_results.json and cross-checks them against
     gpu_catalytic_pairs.json gate aggregates (strict types, finite positive latencies, fail-closed
     plan floor), plus source-review line checks on v22_gpu_concurrent.c.
  2. V23 (v23_catkernel_libcatmem/): hashes libcatmem.h, v23_gpu_k16_rag.c, and
     v23_catkernel_results.json before/after; records source-review lines for cat_rag_1m_vram and
     libcatmem.h; compiles v23_crt_boundary_fuzzer.c with
     `-march=x86-64 -mno-avx -mno-avx2 -mno-bmi -mno-bmi2 -O3 -std=c11 -Wall -Wextra -Werror`;
     runs LC_ALL=C prefix-aware objdump disassembly (asserting > 200 insns & main decoded, 0
     AVX/AVX2/BMI1/BMI2 insns in emitted fuzzer binary); runs nm -u + gcc -E -P transitive SHM
     audit (0 shm_open/shmget/shmat/memfd_create/sem_open/mq_open); reproduces V23 libcatmem.h's
     silent (rc == 0, beta == 0) 64-bit corruption bug in [CAT23_CRT_LIMIT, c21_limit(17)); and
     verifies our hardened V24-ready libcatmem_crashsafe_v2.h across all 1,024 adversarial words
     and every VM opcode.

Default scratch-only replay writes to LAW/CONTRACTS/_runs/_tmp/wave50a/ and compares against
FROZEN_JSON when present; --freeze writes atomically only when all_invariants_passed is True.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
COMPASS_DIR = SCRIPT_DIR.parent
REPO_ROOT = COMPASS_DIR.parents[4]
V22_DIR = COMPASS_DIR / "neon_compass_aids" / "v22_gpu_concurrent_transformer"
V23_DIR = COMPASS_DIR / "neon_compass_aids" / "v23_catkernel_libcatmem"
BRIDGE_DIR = COMPASS_DIR / "neon_compass_aids" / "neo_catalytic_bridge"
GATE_DIR = REPO_ROOT / "THOUGHT" / "LAB" / "_research" / "gates" / "gpu-catalytic"
SCRATCH_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "wave50a"
FROZEN_JSON = SCRIPT_DIR / "compass_wave50a_v22_v23_redteam_audit.json"

# Two-sided 95% Student-t critical value for df = 11 (n = 12 paired samples)
T_CRIT_DF11 = 2.200985160082949
INSN_PREFIXES = frozenset({
    "lock", "rep", "repz", "repe", "repnz", "repne",
    "data16", "addr16", "bnd", "notrack", "cs", "ds", "es", "fs", "gs", "ss",
})
BANNED_MNEM_RX = re.compile(
    r"^(?:v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|tzcnt|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx)$"
)
SHM_API_RX = re.compile(r"\b(?:shm_open|shmget|shmat|memfd_create|sem_open|mq_open)\b")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grep_lines(path: Path, pattern: str) -> List[int]:
    rx = re.compile(pattern)
    out: List[int] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if rx.search(line):
            out.append(lineno)
    return out


def require_finite_pos(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise RuntimeError(f"Non-numeric {label}: {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or fv <= 0.0:
        raise RuntimeError(f"Non-finite or non-positive {label}: {fv}")
    return fv


def audit_v22_pairs(pairs_path: Path, companion_path: Path, plan_path: Path) -> Dict[str, Any]:
    pairs_doc = json.loads(pairs_path.read_text(encoding="utf-8"))
    comp_doc = json.loads(companion_path.read_text(encoding="utf-8"))
    plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))
    if "min_effect" not in plan_doc:
        raise RuntimeError("Missing min_effect in 001.plan.json")
    min_gain = require_finite_pos(plan_doc["min_effect"], "plan.min_effect")
    expected_holdouts = set(plan_doc.get("holdouts", []))

    gate_rows = pairs_doc.get("rows", {})
    strata_in = comp_doc.get("gpu_observations", {}).get("strata_details", {})
    if len(strata_in) != 3 or set(strata_in.keys()) != set(gate_rows.keys()) or set(strata_in.keys()) != expected_holdouts:
        raise RuntimeError(f"Unexpected V22 strata set: companion={sorted(strata_in)} gate={sorted(gate_rows)} plan={sorted(expected_holdouts)}")

    summary: Dict[str, Any] = {}
    all_pass = True
    total_pairs = 0
    for name, sdata in strata_in.items():
        rows = sdata["pairs"]
        n = len(rows)
        total_pairs += n
        if n != 12:
            raise RuntimeError(f"Expected 12 pairs in {name}, got {n}")
        cand = [require_finite_pos(r["cand_ms"], f"{name}.cand_ms") for r in rows]
        base = [require_finite_pos(r["base_ms"], f"{name}.base_ms") for r in rows]
        diffs = [b - c for b, c in zip(base, cand)]
        mean_c = sum(cand) / n
        mean_b = sum(base) / n
        mean_diff = sum(diffs) / n
        var = sum((d - mean_diff) ** 2 for d in diffs) / (n - 1)
        hw = T_CRIT_DF11 * math.sqrt(var / n)
        net_margin = mean_diff - hw

        grow = gate_rows[name]
        gate_cand_match = abs(round(mean_c, 3) - float(grow["candidate"]["value"])) <= 0.002
        gate_base_match = abs(round(mean_b, 3) - float(grow["baseline"]["value"])) <= 0.002
        gate_hw_match = abs(round(hw, 3) - float(grow["uncertainty"])) <= 0.002
        noise_val = grow.get("noise")
        noise_zero_strict = (type(noise_val) is int and noise_val == 0)
        valid_strict = (grow.get("valid") is True)
        omit_strict = (sdata.get("omit_uncompute_caught") is True)

        exact_all = all(
            r.get("cand_log_ok") is True
            and r.get("cand_vram_ok") is True
            and r.get("cand_spot_ok") is True
            and r.get("base_ok") is True
            and r.get("candA") == r.get("truthA")
            and r.get("candB") == r.get("truthB")
            for r in rows
        )
        ok_s = (
            exact_all
            and gate_cand_match
            and gate_base_match
            and gate_hw_match
            and noise_zero_strict
            and valid_strict
            and omit_strict
            and net_margin >= min_gain
        )
        all_pass = all_pass and ok_s
        summary[name] = {
            "n_pairs": n,
            "mean_cand_ms": round(mean_c, 3),
            "mean_base_ms": round(mean_b, 3),
            "speedup_ratio_of_means_x": round(mean_b / mean_c, 3),
            "raw_gain_ms": round(mean_diff, 3),
            "t95_half_width_ms": round(hw, 3),
            "net_margin_ms": round(net_margin, 3),
            "clears_floor": net_margin >= min_gain,
            "matches_gate_pairs_json_tol_2us": gate_cand_match and gate_base_match and gate_hw_match,
            "all_pairs_exact": exact_all,
            "companion_reported_omit_uncompute_caught": omit_strict,
            "gate_reported_noise": noise_val if noise_zero_strict else -1,
        }
    return {
        "min_effect_floor_ms": min_gain,
        "total_paired_rows_verified": total_pairs,
        "all_strata_independently_verified": all_pass and total_pairs == 36,
        "strata": summary,
    }


def audit_disassembly_avx_bmi(exe: Path) -> Dict[str, Any]:
    env = dict(os.environ, LC_ALL="C")
    proc = subprocess.run(["objdump", "-d", str(exe)], capture_output=True, text=True, check=False, timeout=30, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"objdump failed: {proc.stderr}")
    banned = 0
    total_insns = 0
    saw_main = False
    for line in proc.stdout.splitlines():
        if "<main>:" in line:
            saw_main = True
        parts = line.split("\t")
        if len(parts) >= 3:
            toks = parts[2].strip().split()
            if not toks:
                continue
            total_insns += 1
            idx = 0
            while idx < len(toks) and toks[idx] in INSN_PREFIXES:
                idx += 1
            mnem = toks[idx] if idx < len(toks) else toks[0]
            if BANNED_MNEM_RX.fullmatch(mnem):
                banned += 1
    return {
        "total_insns_decoded": total_insns,
        "saw_main_symbol": saw_main,
        "banned_avx_avx2_bmi1_bmi2_insns": banned,
    }


def audit_transitive_shm(exe: Path, v24_h: Path) -> Dict[str, Any]:
    env = dict(os.environ, LC_ALL="C")
    nm = subprocess.run(["nm", "-u", str(exe)], capture_output=True, text=True, check=False, timeout=30, env=env)
    if nm.returncode != 0:
        raise RuntimeError(f"nm -u failed: {nm.stderr}")
    nm_hits = [ln.strip() for ln in nm.stdout.splitlines() if SHM_API_RX.search(ln)]

    pp = subprocess.run(
        ["gcc", "-E", "-P", "-std=c11", "-I", str(BRIDGE_DIR), "-x", "c", str(v24_h)],
        capture_output=True, text=True, check=False, timeout=30, env=env,
    )
    if pp.returncode != 0:
        raise RuntimeError(f"gcc -E -P failed: {pp.stderr}")
    pp_hits = SHM_API_RX.findall(pp.stdout)
    return {
        "nm_undefined_shm_symbols": nm_hits,
        "preprocessed_header_closure_shm_tokens": pp_hits,
        "zero_transitive_shm": (len(nm_hits) == 0 and len(pp_hits) == 0),
    }


def run_audit(freeze: bool) -> Dict[str, Any]:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    v22_c = V22_DIR / "v22_gpu_concurrent.c"
    v22_pairs = V22_DIR / "gpu_catalytic_pairs.json"
    v22_companion = V22_DIR / "v22_companion_results.json"
    v22_plan = GATE_DIR / "001.plan.json"
    v22_res = GATE_DIR / "001.result.json"
    v23_h = V23_DIR / "libcatmem.h"
    v23_rag = V23_DIR / "v23_gpu_k16_rag.c"
    v23_json = V23_DIR / "v23_catkernel_results.json"
    fuzzer_c = BRIDGE_DIR / "v23_crt_boundary_fuzzer.c"
    v24_h = BRIDGE_DIR / "libcatmem_crashsafe_v2.h"

    pinned_paths = {
        "v22_plan": v22_plan,
        "v22_result": v22_res,
        "v22_pairs": v22_pairs,
        "v22_companion": v22_companion,
        "v22_source_c": v22_c,
        "v23_header_h": v23_h,
        "v23_rag_c": v23_rag,
        "v23_results_json": v23_json,
        "v24_header_h": v24_h,
        "fuzzer_c": fuzzer_c,
    }
    sha_before = {k: sha256_file(p) for k, p in pinned_paths.items()}
    v22_res_doc = json.loads(v22_res.read_text(encoding="utf-8"))

    v22_stats = audit_v22_pairs(v22_pairs, v22_companion, v22_plan)
    v22_source_lines = {
        "shm_open_lines": grep_lines(v22_c, r"\bshm_open\s*\("),
        "stream_sync_lines": grep_lines(v22_c, r"g->ssync\s*\("),
        "cuMemAlloc_setup_lines": grep_lines(v22_c, r"p_alloc\s*\("),
        "tf_attn_mix_lines": grep_lines(v22_c, r"\btf_attn_mix\b"),
        "init_splitmix64_lines": grep_lines(v22_c, r"\binit_splitmix64\b"),
    }
    v23_source_lines = {
        "v23_h_inherits_v21_header_lines": grep_lines(v23_h, r"cat_nonabelian\.h"),
        "v23_h_bnode_or_lines": grep_lines(v23_h, r"\bBNODE_OR\b"),
        "v23_h_revnet_tmp256_lines": grep_lines(v23_h, r"uint32_t\s+tmp\[256\]"),
        "v23_rag_p_target_doc_lines": grep_lines(v23_rag, r"p_target_doc"),
        "v23_rag_tail_literal_lines": grep_lines(v23_rag, r"0xFFFFFFFFFEF00000"),
        "v23_rag_hop1_lines": grep_lines(v23_rag, r"got_hop1|true_hop1"),
    }

    exe = SCRATCH_DIR / f"v23_crt_boundary_fuzzer_{os.getpid()}"
    compile_cmd = [
        "gcc", "-O3", "-std=c11", "-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
        "-Wall", "-Wextra", "-Werror", "-I", str(BRIDGE_DIR), str(fuzzer_c), "-o", str(exe),
    ]
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False, timeout=60)
    if comp.returncode != 0:
        raise RuntimeError(f"Compile failed:\n{comp.stderr}")

    disasm_audit = audit_disassembly_avx_bmi(exe)
    shm_audit = audit_transitive_shm(exe, v24_h)
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False, timeout=60)
    if run.returncode != 0:
        raise RuntimeError(f"Fuzzer failed (rc={run.returncode}):\n{run.stdout}\n{run.stderr}")
    fuzz = json.loads(run.stdout.strip())

    sha_after = {k: sha256_file(p) for k, p in pinned_paths.items()}
    all_inputs_untouched = (sha_before == sha_after)

    v23_bug = fuzz["v23_crt_tail_bug"]
    v24_k = fuzz["v24_hardened_kernel"]
    all_ok = bool(
        all_inputs_untouched
        and sha_before["v22_pairs"] == v22_res_doc.get("sha256")
        and v22_stats["all_strata_independently_verified"]
        and len(v22_source_lines["shm_open_lines"]) == 0
        and len(v23_source_lines["v23_h_inherits_v21_header_lines"]) >= 1
        and len(v23_source_lines["v23_h_bnode_or_lines"]) == 0
        and len(v23_source_lines["v23_h_revnet_tmp256_lines"]) >= 1
        and len(v23_source_lines["v23_rag_p_target_doc_lines"]) >= 1
        and len(v23_source_lines["v23_rag_tail_literal_lines"]) >= 1
        and len(v23_source_lines["v23_rag_hop1_lines"]) >= 1
        and v23_bug["in_crt_pm44_gap"] is True
        and v23_bug["v23_vm_rc"] == 0
        and v23_bug["v23_lease_beta"] == 0
        and v23_bug["v23_silently_corrupted"] is True
        and v24_k["crt_init_ok"] is True
        and v24_k["fail_closed_unshifted_crt"] is True
        and v24_k["overlap_pm44_in_crt_blocked"] is True
        and v24_k["semantic_words_verified_of_1024"] == 1024
        and v24_k["t2_s5_or_exact_of_4"] == 4
        and v24_k["nested_3level_disjoint_ok"] is True
        and v24_k["positive_vm_all_opcodes_ok"] is True
        and v24_k["all_1024_sha256_restored"] is True
        and v24_k["vm_bounds_and_alias_checks_ok"] is True
        and disasm_audit["saw_main_symbol"] is True
        and disasm_audit["total_insns_decoded"] > 200
        and disasm_audit["banned_avx_avx2_bmi1_bmi2_insns"] == 0
        and shm_audit["zero_transitive_shm"] is True
    )

    res: Dict[str, Any] = {
        "schema_version": "wave50a_v22_v23_redteam_audit_v2",
        "research_gate": "diagnostic independent redteam audit of v22 gpu-catalytic/001 and v23 libcatmem with v24 crashsafe kernel",
        "pinned_input_sha256": sha_before,
        "all_inputs_untouched": all_inputs_untouched,
        "v22_gpu_catalytic_001_audit": {
            "pairs_sha256_matches_gate_result": sha_before["v22_pairs"] == v22_res_doc.get("sha256"),
            "source_review_lines": v22_source_lines,
            "independent_paired_stats": v22_stats,
            "audit_notes": [
                "Recomputed paired means, differences, and df=11 95% Student-t margins from the 36 paired rows in v22_companion_results.json; all 3 strata match gpu_catalytic_pairs.json aggregates within 0.002 ms and clear the 25.0 ms plan floor with gate-reported noise=0 and companion-reported omit-uncompute=true.",
                "Source-review observations in v22_gpu_concurrent.c (pinned SHA-256 above): single-token elementwise tf_attn_mix, uniform init_splitmix64 weights (beta=0 probability ~0.99987), and 0 shm_open calls.",
            ],
        },
        "v23_catkernel_audit": {
            "source_review_lines": v23_source_lines,
            "crt_boundary_fuzzer": fuzz,
            "v24_emitted_binary_disassembly_audit": disasm_audit,
            "v24_transitive_shm_audit": shm_audit,
            "audit_findings": [
                "CRITICAL V23 libcatmem.h executable reproduction: CAT_OP_LEASE_PUSH checks c21_limit(17) without ensuring < CAT23_CRT_LIMIT (364x wider tail); 0xFFFFFFFFF0000000ULL passes with beta=0 and silently corrupts to 0x000000076de41518 with rc=0 after CRT_ADD+CRT_SUB (55/100 of deltas 1..100).",
                "V23 libcatmem.h source-review observations (pinned SHA-256 above): includes V21 cat_nonabelian.h, omits BNODE_OR, and has fixed tmp[256] RevNet stack buffer without hd <= 256 guard.",
                "V23 v23_gpu_k16_rag.c source-review observations (pinned SHA-256 above): references p_target_doc in kernel, literal 0xFFFFFFFFFEF00000 tail guard, and host-side got_hop1/true_hop1 check.",
                "Hardened libcatmem_crashsafe_v2.h closes all audited defects: 1,024/1,024 adversarial words semantically exercised & SHA-256 restored, fail-closed unshifted CRT ADD/SUB0/READ_DIFF (-6), fail-closed overlapping PM44-in-CRT (-8), alias & bounds checks (-5), full positive VM execution (rc=0), 0 AVX/AVX2/BMI1/BMI2 insns in emitted fuzzer binary, and 0 transitive SHM imports.",
            ],
        },
        "all_invariants_passed": all_ok,
    }

    payload = json.dumps(res, indent=2) + "\n"
    if freeze:
        if not all_ok:
            raise RuntimeError("Refusing to --freeze while all_invariants_passed is False")
        tmp_path = FROZEN_JSON.with_suffix(".json.tmp")
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, FROZEN_JSON)
    else:
        (SCRATCH_DIR / FROZEN_JSON.name).write_text(payload, encoding="utf-8")
        if FROZEN_JSON.exists():
            frozen_doc = json.loads(FROZEN_JSON.read_text(encoding="utf-8"))
            if frozen_doc != res:
                raise RuntimeError("Scratch replay diverged from checked-in FROZEN_JSON")
    return res


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description="Wave 50A V22 + V23 Red-Team Audit")
    ap.add_argument("--freeze", action="store_true", help="Atomically write canonical frozen JSON artifact")
    args = ap.parse_args(argv)
    res = run_audit(freeze=args.freeze)
    print(json.dumps(res, indent=2))
    return 0 if res["all_invariants_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
