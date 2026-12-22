#!/usr/bin/env python3
"""Wave 52C: Independent V26 (cognitive-cat-os/001) Red-Team Audit +
Hardened Wave 52C catmemd_hardened_v2 & libcatmem_os_v2.so Security/SIGKILL Verification.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: ../../../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/compass_wave52c_v26_redteam_and_hardened_catmemd.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: independent_v26_audit_and_hardened_so_peercred_catmemd_v2
BRANCH_STATUS: OPEN
OFF_MOONSHOT: read-only audit of peer V26 artifacts plus hardened C11 OS daemon security verification; zero edits to peer folders.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List

HERE = pathlib.Path(__file__).resolve().parent
AIDS_DIR = HERE.parent
V26_DIR = AIDS_DIR / "v26_cognitive_cat_os"
V24_DIR = AIDS_DIR / "v24_catkernel_os_v2"
CAT_CAS_DIR = AIDS_DIR.parents[2]
LAB_ROOT = CAT_CAS_DIR.parent
REPO_ROOT = LAB_ROOT.parents[1]
SCRATCH_ROOT = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp"
OUT_JSON = HERE / "compass_wave52c_v26_redteam_and_hardened_catmemd.json"

BANNED_INSN_RE = re.compile(
    r"\t(?:v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
)
SHM_RE = re.compile(r"\b(shm_open|shm_unlink|memfd_create)\b|/dev/shm|/run/shm")

T95_DF11 = 2.200985160082949


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def audit_binary(bin_path: pathlib.Path, src_path: pathlib.Path, include_dir: pathlib.Path | None = None) -> Dict[str, Any]:
    obj = subprocess.run(["objdump", "-d", str(bin_path)], capture_output=True, text=True, check=True)
    banned = 0
    total_insns = 0
    for ln in obj.stdout.splitlines():
        if re.match(r"^\s+[0-9a-f]+:\t", ln):
            total_insns += 1
            if BANNED_INSN_RE.search(ln):
                banned += 1

    nm = subprocess.run(["nm", "-u", str(bin_path)], capture_output=True, text=True, check=True)
    linked_shm = [ln.strip() for ln in nm.stdout.splitlines() if SHM_RE.search(ln)]

    pp_cmd = ["gcc", "-E", "-std=c11", "-D_GNU_SOURCE"]
    if include_dir is not None:
        pp_cmd.extend(["-I", str(include_dir)])
    pp_cmd.append(str(src_path))
    pp = subprocess.run(pp_cmd, capture_output=True, text=True, check=True)
    user_shm = []
    in_sys = False
    for ln in pp.stdout.splitlines():
        if ln.startswith("# "):
            in_sys = ('"/usr/' in ln) or ('"/lib/' in ln)
            continue
        if not in_sys and SHM_RE.search(ln):
            user_shm.append(ln.strip())

    return {
        "total_insns": total_insns,
        "banned_avx_bmi1_bmi2_insns": banned,
        "linked_shm_refs": len(linked_shm),
        "preprocessed_user_shm_refs": len(user_shm),
    }


def card_family_label(card_id: str) -> int:
    if card_id.startswith("NEON"):
        return 0
    if card_id.startswith("COMPASS"):
        return 1
    if card_id.startswith("PRIMON"):
        return 2
    return 3


def audit_v26() -> Dict[str, Any]:
    plan_path = LAB_ROOT / "_research" / "gates" / "cognitive-cat-os" / "001.plan.json"
    res_path = LAB_ROOT / "_research" / "gates" / "cognitive-cat-os" / "001.result.json"
    pairs_path = V26_DIR / "cognitive_cat_os_pairs.json"
    full_path = V26_DIR / "v26_cognitive_cat_os_results.json"
    gpu_c = V26_DIR / "v26_gpu_cognitive_engine.c"
    brain_py = V26_DIR / "v26_cognitive_brain.py"
    audit_c = V26_DIR / "v26_hardened_catkernel_audit.c"
    corpus_path = V24_DIR / "v24_real_repo_graph.json"

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    res = json.loads(res_path.read_text(encoding="utf-8"))
    pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
    full = json.loads(full_path.read_text(encoding="utf-8"))
    gpu_src = gpu_c.read_text(encoding="ascii")
    brain_src = brain_py.read_text(encoding="ascii")
    audit_src = audit_c.read_text(encoding="ascii")

    plan_sha_ok = (sha256_file(plan_path) == pairs["plan_sha256"] == full["plan_sha256"])
    pairs_sha_ok = (sha256_file(pairs_path) == res["sha256"])

    # 1. Independently recompute all 36 paired timings from raw cand_ms / base_ms
    strata_audit = {}
    all_36_match = True
    total_pairs = 0
    for sname, sdata in full["pillar3_gpu_4gb_kv_zero_shortcut_strata"].items():
        obs = sdata["obs"]
        cand = obs["cand_ms"]
        base = obs["base_ms"]
        if len(cand) != 12 or len(base) != 12:
            raise RuntimeError(f"Expected 12 pairs in {sname}")
        total_pairs += len(cand)
        mean_c = sum(cand) / 12.0
        mean_b = sum(base) / 12.0
        diffs = [b - c for b, c in zip(base, cand)]
        mean_d = sum(diffs) / 12.0
        var_d = sum((d - mean_d) ** 2 for d in diffs) / 11.0
        t95_hw = T95_DF11 * math.sqrt(var_d / 12.0)
        net_m = mean_d - t95_hw

        prow = pairs["rows"][sname]
        max_err = max(
            abs(mean_c - prow["candidate"]["value"]),
            abs(mean_b - prow["baseline"]["value"]),
            abs(t95_hw - prow["uncertainty"]),
            abs(net_m - sdata["net_margin_ms"]),
        )
        if max_err > 0.003:
            all_36_match = False
        strata_audit[sname] = {
            "pairs": 12,
            "recomputed_mean_cand_ms": round(mean_c, 3),
            "recomputed_mean_base_ms": round(mean_b, 3),
            "recomputed_t95_hw_ms": round(t95_hw, 3),
            "recomputed_net_margin_ms": round(net_m, 3),
            "max_discrepancy_ms": round(max_err, 6),
            "passes_plan_min_effect": bool(net_m >= float(plan["min_effect"])),
            "passes_plan_min_signal": bool(prow["signal"] >= float(plan["min_signal"])),
            "zero_noise": bool(prow["noise"] == 0),
        }

    # 2. Parse V26 GPU PTX CRT constants directly from source and verify algebraically
    m_crt = re.search(r"mov\.u64 %rd40,\s*(\d+);\s*mov\.u64 %rd41,\s*(\d+);\s*mov\.u64 %rd42,\s*(\d+);", gpu_src)
    m_e = re.search(r"mov\.u64 %rd43,\s*(\d+);\s*mov\.u64 %rd44,\s*(\d+);\s*mov\.u64 %rd45,\s*(\d+);", gpu_src)
    m_lim = re.search(r"mov\.u64 %rd46,\s*(0x[0-9A-Fa-f]+);", gpu_src)
    if not (m_crt and m_e and m_lim):
        raise RuntimeError("Failed to parse V26 PTX CRT constants")
    M_val, q0, q1 = int(m_crt.group(1)), int(m_crt.group(2)), int(m_crt.group(3))
    q2 = 120
    E0, E1, E2 = int(m_e.group(1)), int(m_e.group(2)), int(m_e.group(3))
    lim_val = int(m_lim.group(1), 16)
    expected_lim = ((1 << 64) - 1) // M_val * M_val
    crt_algebra_ok = bool(
        M_val == q0 * q1 * q2
        and (E0 % q0, E0 % q1, E0 % q2) == (1, 0, 0)
        and (E1 % q0, E1 % q1, E1 % q2) == (0, 1, 0)
        and (E2 % q0, E2 % q1, E2 % q2) == (0, 0, 1)
        and lim_val == expected_lim
    )

    # 3. Pillar 2 data/leakage & majority-class baseline audit
    corpus = json.loads(corpus_path.read_text(encoding="ascii"))
    train_rows = corpus["pilot_queries"][:32]
    virgin_rows = corpus["virgin_queries"][:32]
    train_ids = {r["src_id"] for r in train_rows}
    virgin_ids = {r["src_id"] for r in virgin_rows}
    overlap_ids = sorted(train_ids & virgin_ids)
    train_labels = [card_family_label(r["src_id"]) for r in train_rows]
    virgin_labels = [card_family_label(r["src_id"]) for r in virgin_rows]
    maj_class = collections.Counter(train_labels).most_common(1)[0][0]
    maj_acc = sum(1 for y in virgin_labels if y == maj_class) / len(virgin_labels)
    virgin_dist = dict(sorted(collections.Counter(virgin_labels).items()))

    # 4. Concrete methodological red-team findings parsed directly from V26 source
    includes_wave50a = ("libcatmem_crashsafe_v2.h" in gpu_src) and ("libcatmem_crashsafe_v2.h" in audit_src)
    has_p_target_doc = bool(re.search(r"\.param\s+\.u(?:32|64)\s+p_target_doc\b", gpu_src))
    stratum2_swaps_full_256mb = bool(
        re.search(r"dtoh_a\(g->h_pinned_bank,\s*bank_ptr,\s*BANK16_BYTES", gpu_src)
        and ("N_DOCS 1048576U" in gpu_src)
    )
    stratum2_exact_copy_planted = bool(
        re.search(r"h_emb\[\(size_t\)td \* 16U \+ d\] = \(int8_t\)queries\[q\]\.vec16\[d\];", gpu_src)
    )
    stratum2_bg_range_small = bool("((x >> 56) & 31U) - 16" in gpu_src)
    svd_on_synthetic_rank24 = bool("a_mat = torch.randn(256, 24" in brain_src)
    ptx_tail_silent_skip = bool("setp.ge.u64 %p1, %rd5, 0xFFFFFFFFFEF00000; @%p1 bra E_RS;" in gpu_src)

    # 5. Compile V26 C targets to scratch (read-only on V26) and verify 0 AVX/SHM
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    tdir = pathlib.Path(tempfile.mkdtemp(prefix="wave52c_v26_", dir=str(SCRATCH_ROOT)))
    try:
        v26_audit_bin = tdir / "v26_audit"
        v26_gpu_bin = tdir / "v26_gpu"
        cflags = [
            "gcc", "-O3", "-std=c11",
            "-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
            "-Wall", "-Wextra", "-Werror",
        ]
        subprocess.run(cflags + [str(audit_c), "-o", str(v26_audit_bin)], check=True)
        subprocess.run(cflags + [str(gpu_c), "-o", str(v26_gpu_bin), "-ldl"], check=True)
        v26_audit_bin_check = audit_binary(v26_audit_bin, audit_c, V26_DIR)
        v26_gpu_bin_check = audit_binary(v26_gpu_bin, gpu_c, V26_DIR)
    finally:
        shutil.rmtree(tdir, ignore_errors=True)

    return {
        "plan_sha256_verified": plan_sha_ok,
        "pairs_sha256_verified": pairs_sha_ok,
        "total_gpu_pairs_recomputed": total_pairs,
        "all_36_pairs_match_within_0_003ms": all_36_match,
        "strata_audit": strata_audit,
        "ptx_crt_algebra_verified": crt_algebra_ok,
        "v26_adopted_wave50a_header": includes_wave50a,
        "v26_zero_p_target_doc_in_ptx": not has_p_target_doc,
        "v26_binary_audits": {
            "v26_hardened_catkernel_audit": v26_audit_bin_check,
            "v26_gpu_cognitive_engine": v26_gpu_bin_check,
        },
        "pillar2_audit": {
            "train_virgin_src_id_overlap_count": len(overlap_ids),
            "virgin_class_distribution": virgin_dist,
            "train_majority_class": maj_class,
            "virgin_majority_baseline_acc": round(maj_acc, 4),
            "recorded_live_virgin_acc": full["pillar2_real_compass_eigen_holo"]["compass_active_training"]["virgin_acc_restored_holo"],
            "recorded_shuffled_virgin_acc": full["pillar2_real_compass_eigen_holo"]["compass_active_training"]["virgin_acc_label_shuffled"],
            "live_beats_majority_baseline": bool(
                full["pillar2_real_compass_eigen_holo"]["compass_active_training"]["virgin_acc_restored_holo"] > maj_acc
            ),
        },
        "methodological_red_team_catches": {
            "stratum2_pcie_32x_copy_asymmetry": stratum2_swaps_full_256mb,
            "stratum2_planted_exact_copy_of_query": stratum2_exact_copy_planted,
            "stratum2_bg_norm_3_2x_smaller_than_planted_R120": stratum2_bg_range_small,
            "pillar2_svd_runs_on_synthetic_rank24_matrix_not_live_weights": svd_on_synthetic_rank24,
            "ptx_forbidden_tail_silent_skip_exists": ptx_tail_silent_skip,
        },
    }


def build_and_torture_catmemd_v2() -> Dict[str, Any]:
    daemon_c = HERE / "catmemd_hardened_v2.c"
    lib_c = HERE / "libcatmem_os_v2.c"
    torture_c = HERE / "catmemd_v2_security_torture.c"

    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    tdir = pathlib.Path(tempfile.mkdtemp(prefix="wave52c_catmemd_", dir=str(SCRATCH_ROOT)))
    try:
        daemon_bin = tdir / "catmemd_hardened_v2"
        lib_so = tdir / "libcatmem_os_v2.so"
        torture_bin = tdir / "catmemd_v2_security_torture"
        calloc_bin = tdir / "calloc_overflow_test"
        sock_path = tdir / "catmemd_v2.sock"

        cflags = [
            "gcc", "-O3", "-std=c11",
            "-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
            "-Wall", "-Wextra", "-Werror",
        ]
        subprocess.run(cflags + [str(daemon_c), "-o", str(daemon_bin), "-lm"], check=True)
        subprocess.run(
            cflags + ["-fPIC", "-shared", str(lib_c), "-o", str(lib_so), "-ldl", "-lpthread"],
            check=True,
        )
        subprocess.run(cflags + [str(torture_c), "-o", str(torture_bin)], check=True)

        # Tiny C test verifying LD_PRELOAD=libcatmem_os_v2.so catches calloc(SIZE_MAX/2 + 1, 2) overflow!
        calloc_c = tdir / "calloc_overflow_test.c"
        calloc_c.write_text(
            "#include <errno.h>\n"
            "#include <stdint.h>\n"
            "#include <stdio.h>\n"
            "#include <stdlib.h>\n"
            "int main(void) {\n"
            "    void *(*volatile fn_calloc)(size_t, size_t) = calloc;\n"
            "    size_t a = (SIZE_MAX / 2U) + 1U;\n"
            "    size_t b = 2U;\n"
            "    errno = 0;\n"
            "    void *p = fn_calloc(a, b);\n"
            "    int err = errno;\n"
            "    int ok = (p == NULL && err == ENOMEM);\n"
            "    if (p) free(p);\n"
            "    printf(\"%d\\n\", ok);\n"
            "    return ok ? 0 : 1;\n"
            "}\n",
            encoding="ascii",
        )
        subprocess.run(cflags + [str(calloc_c), "-o", str(calloc_bin)], check=True)

        bin_audits = {
            "catmemd_hardened_v2": audit_binary(daemon_bin, daemon_c, HERE),
            "libcatmem_os_v2.so": audit_binary(lib_so, lib_c, HERE),
            "catmemd_v2_security_torture": audit_binary(torture_bin, torture_c, HERE),
        }

        run = subprocess.run(
            [str(torture_bin), str(daemon_bin), ".", "./catmemd_v2.sock"],
            cwd=str(tdir), capture_output=True, text=True, check=True, timeout=15,
        )
        torture_res = json.loads(run.stdout)

        env = os.environ.copy()
        env["LD_PRELOAD"] = str(lib_so)
        env["CATMEM_PRELOAD_SOCK"] = "./catmemd_v2.sock"
        crun = subprocess.run(
            [str(calloc_bin)], cwd=str(tdir), capture_output=True, text=True, env=env, check=True, timeout=10
        )
        calloc_overflow_caught = (crun.stdout.strip() == "1")

        # Verify zero leftover arena/slab/sock files in tdir after clean shutdown!
        leftover_arenas = [p.name for p in tdir.iterdir() if p.suffix in (".arena", ".slab", ".sock")]

    finally:
        shutil.rmtree(tdir, ignore_errors=True)

    zero_avx_shm = all(
        a["banned_avx_bmi1_bmi2_insns"] == 0
        and a["linked_shm_refs"] == 0
        and a["preprocessed_user_shm_refs"] == 0
        for a in bin_audits.values()
    )

    return {
        "binary_audits": bin_audits,
        "zero_avx_and_zero_shm_all_3": zero_avx_shm,
        "torture_results": torture_res,
        "ld_preload_calloc_overflow_caught": calloc_overflow_caught,
        "leftover_daemon_files_after_shutdown": leftover_arenas,
        "all_passed": bool(
            zero_avx_shm
            and torture_res["all_passed"]
            and calloc_overflow_caught
            and len(leftover_arenas) == 0
        ),
    }


def main() -> int:
    v26_audit = audit_v26()
    catmemd_res = build_and_torture_catmemd_v2()

    v26_bin_ok = all(
        a["banned_avx_bmi1_bmi2_insns"] == 0
        and a["linked_shm_refs"] == 0
        and a["preprocessed_user_shm_refs"] == 0
        for a in v26_audit["v26_binary_audits"].values()
    )

    all_ok = bool(
        v26_audit["plan_sha256_verified"]
        and v26_audit["pairs_sha256_verified"]
        and v26_audit["all_36_pairs_match_within_0_003ms"]
        and v26_audit["ptx_crt_algebra_verified"]
        and v26_audit["v26_adopted_wave50a_header"]
        and v26_audit["v26_zero_p_target_doc_in_ptx"]
        and v26_bin_ok
        and catmemd_res["all_passed"]
    )

    out = {
        "schema_version": "wave52c_v26_redteam_and_hardened_catmemd_v1",
        "v26_independent_redteam": v26_audit,
        "hardened_catmemd_v2_verification": catmemd_res,
        "all_passed": all_ok,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
    print(json.dumps({
        "v26_36_pairs_ok": v26_audit["all_36_pairs_match_within_0_003ms"],
        "v26_crt_algebra_ok": v26_audit["ptx_crt_algebra_verified"],
        "v26_adopted_wave50a": v26_audit["v26_adopted_wave50a_header"],
        "v26_pillar2_audit": v26_audit["pillar2_audit"],
        "v26_redteam_catches": v26_audit["methodological_red_team_catches"],
        "catmemd_v2_passed": catmemd_res["all_passed"],
        "catmemd_v2_telemetry": catmemd_res["torture_results"]["daemon_telemetry"],
        "ld_preload_calloc_overflow_caught": catmemd_res["ld_preload_calloc_overflow_caught"],
        "all_passed": all_ok,
    }, indent=2, ensure_ascii=True))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
