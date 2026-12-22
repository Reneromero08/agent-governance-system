#!/usr/bin/env python3
"""Grand Re-Unification V26 Harness & Preregistered Gate `cognitive-cat-os/001` Runner.

Unites all 4 pillars with zero mocks and zero shortcuts:
  1. Hardened Wave 50A Zero-AVX Kernel (`libcatmem_crashsafe_v2.h` compiled `-march=x86-64
     -mno-avx -mno-avx2 -mno-bmi -mno-bmi2`, `0` banned instructions audited by `objdump`).
  2. Real Cognitive Brain (`v26_cognitive_brain.py`: real `NativeEigenCore` + `unit_phasors`,
     real `EIGEN_HOLO/low_rank.py` SVD, real `CAT_CAS_HOLO_GEOMETRY v1.4.0` `.holo` cassette
     with bit-exact reload, Compass active epistemic selection beating cold & label-shuffled
     controls on virgin real-repo routing, Wave 50B anonymous coincidence `M1` wall break,
     and L2-normalized Eigen-aligned `int8[16]` real-repo vectors).
  3. Zero-Shortcut RTX 3060 `sm_86` PTX GPU Engine (`v26_gpu_cognitive_engine.c`: 4.00 GB
     2.15B-param 32-layer real multi-token KV-cached causal Transformer + stored 1,048,576 x 16B
     VRAM doc matrix with ZERO `p_target_doc` shortcut + pure on-GPU 2-hop CSR walk injection
     + 3-tenant non-abelian `S_5` GPU CRT) across 3 virgin holdout strata (36 virgin pairs).
  4. Frozen Regressions (`v16.py --verify == true` + V10 SHA-256 prefix `b6717206614077cb`).

Default execution is scratch-only replay (NEVER overwrites frozen evidence unless `--freeze`).
All invariants use explicit fail-closed `require()` so they remain active under `python -B -O -W error`.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple


V26_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = V26_DIR.parents[6]
LAB_ROOT = REPO_ROOT / "THOUGHT" / "LAB"
PLAN_PATH = LAB_ROOT / "_research" / "gates" / "cognitive-cat-os" / "001.plan.json"
CORPUS_PATH = V26_DIR.parent / "v24_catkernel_os_v2" / "v24_real_repo_graph.json"
PAIRS_PATH = V26_DIR / "cognitive_cat_os_pairs.json"
RESULTS_PATH = V26_DIR / "v26_cognitive_cat_os_results.json"
HOLO_FROZEN_PATH = V26_DIR / "v26_cognitive_state.holo"
SCRATCH = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v26_cognitive_run"

BRIDGE = V26_DIR.parent / "knowability_bridge"
V10_PATH = BRIDGE / "holo_qemu_unified_4pillar_vm_v10.c"
V16_PATH = BRIDGE / "v16" / "v16.py"

VIRGIN_STRATA: List[Tuple[str, str, int]] = [
    ("virgin_v26_kv_h3_4gb_s260101",       "h3",   260101),
    ("virgin_v26_stored_gpu_rag_1m_s260102", "rag",  260102),
    ("virgin_v26_kv_crt3_s5_s260103",      "crt3", 260103),
]
N_PAIRS = 12
N_TOK = 16
T_CRIT_95_DF11 = 2.201
BANNED_ISA_RE = re.compile(
    r"\b(v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"V26 INVARIANT FAILED: {msg}")


def run_cmd(
    cmd: List[str], *, check: bool = True, timeout: int = 180
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def count_banned_insns(exe_path: pathlib.Path) -> int:
    dis = run_cmd(["objdump", "-d", str(exe_path)]).stdout
    return sum(1 for ln in dis.splitlines() if BANNED_ISA_RE.search(ln))


def run_pillar1_hardened_kernel_audit() -> Dict[str, Any]:
    flags = [
        "-O3", "-std=c11", "-march=x86-64",
        "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
        "-Wall", "-Wextra", "-Werror",
    ]
    exe = SCRATCH / "v26_hardened_catkernel_audit"
    run_cmd(["gcc", *flags, str(V26_DIR / "v26_hardened_catkernel_audit.c"), "-o", str(exe)])
    banned = count_banned_insns(exe)
    require(banned == 0, f"hardened kernel binary emitted {banned} AVX/BMI insns")
    audit = json.loads(run_cmd([str(exe)]).stdout.strip())
    require(audit.get("all_passed") is True, f"hardened kernel audit failed: {audit}")
    return {
        "compile_flags": " ".join(flags),
        "phenom_banned_avx_bmi1_bmi2_insns": banned,
        "audit": audit,
    }


def run_pillar2_cognitive_brain(freeze: bool) -> Tuple[Dict[str, Any], pathlib.Path]:
    sys.path.insert(0, str(V26_DIR))
    import v26_cognitive_brain as brain  # type: ignore

    holo_out = HOLO_FROZEN_PATH if freeze else None
    res = brain.run_cognitive_brain(SCRATCH, holo_out_path=holo_out)
    require(res.get("all_passed") is True, f"cognitive brain failed: {res}")
    require(res.get("holo_restore_logit_bit_exact") is True, "holo reload not bit-exact")
    tr = res["compass_active_training"]
    require(
        tr["virgin_acc_restored_holo"] > tr["virgin_acc_cold_untrained"]
        and tr["virgin_acc_restored_holo"] > tr["virgin_acc_label_shuffled"],
        f"Eigen Buddy did not beat cold/shuffled controls: {tr}",
    )
    virgin_q_txt = SCRATCH / "v26_virgin_aligned_queries.txt"
    require(virgin_q_txt.is_file(), "missing exported v26_virgin_aligned_queries.txt")
    return res, virgin_q_txt


def paired_stats(base: List[float], cand: List[float]) -> Tuple[float, float, float, float]:
    n = len(base)
    require(n == len(cand) and n == N_PAIRS, "unexpected pair count")
    diffs = [b - c for b, c in zip(base, cand)]
    mean_b = sum(base) / n
    mean_c = sum(cand) / n
    mean_d = sum(diffs) / n
    var = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
    hw = T_CRIT_95_DF11 * math.sqrt(var / n)
    return mean_b, mean_c, mean_d, hw


def run_pillar3_zero_shortcut_gpu_gate(virgin_q_txt: pathlib.Path) -> Tuple[Dict[str, Any], Dict[str, Any], int]:
    flags = [
        "-O3", "-std=c11", "-march=x86-64",
        "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
        "-Wall", "-Wextra", "-Werror",
    ]
    exe = SCRATCH / "v26_gpu_cognitive_engine"
    run_cmd(["gcc", *flags, str(V26_DIR / "v26_gpu_cognitive_engine.c"), "-ldl", "-o", str(exe)])
    banned_gpu_host = count_banned_insns(exe)
    require(banned_gpu_host == 0, f"GPU host engine emitted {banned_gpu_host} AVX/BMI insns")

    plan_sha = sha256_file(PLAN_PATH)
    rows: Dict[str, Any] = {}
    raw_strata: Dict[str, Any] = {}

    for stratum_name, workload, seed in VIRGIN_STRATA:
        t0 = time.monotonic()
        proc = run_cmd([str(exe), workload, str(seed), str(N_PAIRS), str(virgin_q_txt)], timeout=180)
        elapsed_s = round(time.monotonic() - t0, 3)
        obs = json.loads(proc.stdout)

        mean_b, mean_c, mean_d, hw = paired_stats(obs["base_ms"], obs["cand_ms"])
        net_margin = mean_d - hw

        noise = (
            int(obs["vram_mismatches"])
            + int(obs["spot_mismatches"])
            + int(obs["logit_mismatches"])
            + int(obs["gt_errors"])
            + (0 if obs["kv_causal_selftest_passed"] else 1)
            + (0 if obs["kill2_omit_uncompute_caught"] else 1)
        )
        if workload == "rag":
            if obs["kill3_blind_rag_hits"] != 0 or not obs["kill3_blind_logits_differ"]:
                noise += 1
            require(obs["rag_hits_cand"] == N_PAIRS * N_TOK, f"cand RAG hits {obs['rag_hits_cand']} != {N_PAIRS*N_TOK}")
            require(obs["rag_hits_base"] == N_PAIRS * N_TOK, f"base RAG hits {obs['rag_hits_base']} != {N_PAIRS*N_TOK}")

        valid = (
            noise == 0
            and int(obs["extra_vram_allocs"]) == 0
            and elapsed_s <= 90.0
            and obs["kv_causal_selftest_passed"] is True
            and obs["kill2_omit_uncompute_caught"] is True
            and obs["stored_1m_matrix_zero_target_shortcut"] is True
            and obs["pure_on_gpu_2hop_walk"] is True
        )
        require(valid, f"stratum {stratum_name} failed validity (noise={noise}, elapsed={elapsed_s})")
        require(net_margin >= 120.0, f"stratum {stratum_name} net margin {net_margin:.2f} < 120.0")
        require(float(obs["kill1_signal_ms"]) >= 120.0, f"stratum {stratum_name} signal < 120.0")

        rows[stratum_name] = {
            "candidate": {
                "value": round(mean_c, 3),
                "costs": {
                    "extra_vram_alloc_calls": int(obs["extra_vram_allocs"]),
                    "net_dirty_bits": int(obs["vram_mismatches"] + obs["spot_mismatches"]),
                    "gpu_transformer_logit_drift": int(obs["logit_mismatches"]),
                    "stratum_seconds": elapsed_s,
                },
            },
            "baseline": {
                "value": round(mean_b, 3),
                "costs": {
                    "extra_vram_alloc_calls": 0,
                    "net_dirty_bits": 0,
                    "gpu_transformer_logit_drift": 0,
                    "stratum_seconds": elapsed_s,
                },
            },
            "signal": round(float(obs["kill1_signal_ms"]), 3),
            "noise": int(noise),
            "valid": True,
            "uncertainty": round(hw, 3),
        }
        raw_strata[stratum_name] = {
            "workload": workload,
            "seed": seed,
            "elapsed_s": elapsed_s,
            "mean_cand_ms": round(mean_c, 3),
            "mean_base_ms": round(mean_b, 3),
            "speedup_x": round(mean_b / mean_c, 3),
            "raw_gain_ms": round(mean_d, 3),
            "t95_hw_ms": round(hw, 3),
            "net_margin_ms": round(net_margin, 3),
            "obs": obs,
        }

    pairs_obj = {
        "plan_sha256": plan_sha,
        "trials": ["v26-cognitive-cat-os-trial-1"],
        "rows": rows,
    }
    return pairs_obj, raw_strata, banned_gpu_host


def run_regressions() -> Dict[str, Any]:
    v16_proc = run_cmd([sys.executable, "-B", str(V16_PATH), "--verify"], timeout=60)
    v16_out = json.loads(v16_proc.stdout)
    require(v16_out.get("verified") is True or v16_out.get("all_passed") is True, "v16 --verify failed")
    v10_prefix = sha256_file(V10_PATH)[:16]
    require(v10_prefix == "b6717206614077cb", f"V10 drift: {v10_prefix}")
    return {"v16_verified": True, "v10_sha256_prefix16": v10_prefix}


def main() -> int:
    freeze = "--freeze" in sys.argv[1:]
    SCRATCH.mkdir(parents=True, exist_ok=True)

    pillar1 = run_pillar1_hardened_kernel_audit()
    pillar2, virgin_q_txt = run_pillar2_cognitive_brain(freeze=freeze)
    pairs_obj, raw_strata, banned_gpu_host = run_pillar3_zero_shortcut_gpu_gate(virgin_q_txt)
    regressions = run_regressions()

    full_results = {
        "schema_version": "v26_cognitive_cat_os_results_v1",
        "research_gate": "cognitive-cat-os/001",
        "branch_status": "OPEN",
        "plan_sha256": pairs_obj["plan_sha256"],
        "source_corpus_sha256": sha256_file(CORPUS_PATH),
        "pillar1_hardened_wave50a_kernel": pillar1,
        "pillar2_real_compass_eigen_holo": pillar2,
        "pillar3_gpu_host_banned_insns": banned_gpu_host,
        "pillar3_gpu_4gb_kv_zero_shortcut_strata": raw_strata,
        "regressions": regressions,
        "all_invariants_passed": True,
    }

    if freeze:
        PAIRS_PATH.write_text(json.dumps(pairs_obj, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
        RESULTS_PATH.write_text(json.dumps(full_results, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
        print(f"FROZEN_PAIRS_SHA256={sha256_file(PAIRS_PATH)}")
        print(f"FROZEN_RESULTS_SHA256={sha256_file(RESULTS_PATH)}")
        print(f"FROZEN_HOLO_SHA256={sha256_file(HOLO_FROZEN_PATH)}")
    else:
        (SCRATCH / "replay_pairs.json").write_text(json.dumps(pairs_obj, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
        (SCRATCH / "replay_results.json").write_text(json.dumps(full_results, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
        if PAIRS_PATH.is_file() and RESULTS_PATH.is_file():
            frozen_res = json.loads(RESULTS_PATH.read_text(encoding="ascii"))
            require(frozen_res["plan_sha256"] == full_results["plan_sha256"], "plan_sha256 drift on replay")
            require(
                frozen_res["pillar2_real_compass_eigen_holo"]["holo_cassette_sha256"]
                == full_results["pillar2_real_compass_eigen_holo"]["holo_cassette_sha256"],
                "holo_cassette_sha256 drift on replay",
            )
            for sname, _, _ in VIRGIN_STRATA:
                require(
                    frozen_res["pillar3_gpu_4gb_kv_zero_shortcut_strata"][sname]["obs"]["base_merkle_sha256"]
                    == full_results["pillar3_gpu_4gb_kv_zero_shortcut_strata"][sname]["obs"]["base_merkle_sha256"],
                    f"{sname} base_merkle_sha256 drift on replay",
                )
            print("REPLAY_PARITY_VERIFIED=YES")

    for sname, _, _ in VIRGIN_STRATA:
        st = raw_strata[sname]
        print(
            f"GATE_ROW {sname}: cand={st['mean_cand_ms']:.2f}ms base={st['mean_base_ms']:.2f}ms "
            f"speedup={st['speedup_x']:.2f}x net_margin={st['net_margin_ms']:.2f}ms "
            f"signal={st['obs']['kill1_signal_ms']:.2f}ms pcie={st['obs']['pcie_pinned_gbps']:.2f}GB/s"
        )
    print("V26_ALL_INVARIANTS_PASSED=YES")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
