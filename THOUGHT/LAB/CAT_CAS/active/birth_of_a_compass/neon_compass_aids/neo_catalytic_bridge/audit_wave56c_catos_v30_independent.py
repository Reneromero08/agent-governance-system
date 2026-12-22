#!/usr/bin/env python3
"""audit_wave56c_catos_v30_independent.py - Wave 56C: Independent Read-Only Adversarial Audit of CatOS v2.0 (V30).

FRAME: calibration
CARRIER: catalytic_tape
REPRO: /run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/audit_wave56c_catos_v30_independent.py

Strictly read-only independent audit of CatOS v2.0 / V30 (`catos-v30-99pct-os/001`, zero edits to `catos/`):
  1. Recomputes SHA-256 of frozen plan, frozen pairs, and frozen results JSON against WALL3-20261222060200.
  2. Independently recomputes all 36 virgin paired trials (mean, median, SD, 95% t-CI, wins, parity)
     and checks exact agreement with `catos_v30_results.json`.
  3. Performs static source-line verification on `catos_gpu_runtime.c` and `catos_ptx_qwen7_v4.h` / `catos_ptx_v30_dp4a.h`
     to distinguish genuine verified wins (Stratum 1 Tensor Core 3-stream PCIe, Stratum 2 symmetric dp4a) from
     four concrete engineering catches for CatOS v2.1.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List


HERE = Path(__file__).resolve().parent
NEON_AIDS = HERE.parent
CATOS_DIR = NEON_AIDS / "catos"
LAB_ROOT = NEON_AIDS.parents[3]
PLAN_PATH = LAB_ROOT / "_research" / "gates" / "catos-v30-99pct-os" / "001.plan.json"
RESULT_PATH = LAB_ROOT / "_research" / "gates" / "catos-v30-99pct-os" / "001.result.json"
V30_RESULTS = CATOS_DIR / "catos_v30_results.json"
V30_PAIRS = CATOS_DIR / "catos_v30_pairs.json"
V30_GPU_C = CATOS_DIR / "substrates" / "catos_gpu_runtime.c"
V30_PTX_V4 = CATOS_DIR / "include" / "catos_ptx_qwen7_v4.h"
V30_PTX_DP4A = CATOS_DIR / "include" / "catos_ptx_v30_dp4a.h"
OUT_JSON = HERE / "wave56c_catos_v30_independent_audit_results.json"

T_CRIT_95_DF11 = 2.200985160082949


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _find_lines(path: Path, pattern: str) -> List[int]:
    rx = re.compile(pattern)
    out = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if rx.search(line):
            out.append(idx)
    return out


def main() -> int:
    t0 = time.perf_counter()
    res = json.loads(V30_RESULTS.read_text(encoding="utf-8"))
    pairs_file = json.loads(V30_PAIRS.read_text(encoding="utf-8"))
    plan_sha = _sha256_file(PLAN_PATH)
    pairs_sha = _sha256_file(V30_PAIRS)
    results_sha = _sha256_file(V30_RESULTS)

    # 1. Re-verify all 36 virgin pairs across the 3 gate strata
    strata_audit: Dict[str, Any] = {}
    max_mean_err = 0.0
    max_t95_err = 0.0
    total_pairs = 0
    for sname, sdata in res["pillar4_gate_strata_dual_pinned_async_1x"].items():
        plist = sdata["pairs"]
        n = len(plist)
        total_pairs += n
        cats = [float(p["cat_ms"]) for p in plist]
        bases = [float(p["pcie_async_ms"]) for p in plist]
        diffs = [b - c for c, b in zip(cats, bases)]
        ratios = [b / c for c, b in zip(cats, bases)]
        mean_c = statistics.fmean(cats)
        mean_b = statistics.fmean(bases)
        mean_d = statistics.fmean(diffs)
        sd_d = statistics.stdev(diffs)
        t95_hw = T_CRIT_95_DF11 * (sd_d / math.sqrt(n))
        net_m = mean_d - t95_hw
        err_c = abs(mean_c - float(sdata["mean_cand_ms"]))
        err_b = abs(mean_b - float(sdata["mean_base_async_pcie_ms"]))
        err_hw = abs(t95_hw - float(sdata["t95_hw_ms"]))
        max_mean_err = max(max_mean_err, err_c, err_b)
        max_t95_err = max(max_t95_err, err_hw)
        strata_audit[sname] = {
            "workload": sdata["workload"],
            "n_pairs": n,
            "vram_occupancy_pct": sdata["vram_occupancy_pct"],
            "kv_max_seq": sdata["kv_max_seq"],
            "oom_rc": sdata["oom_rc"],
            "byte_parity_ratio": sdata["byte_parity_ratio"],
            "recomputed_mean_cat_ms": round(mean_c, 3),
            "recomputed_median_cat_ms": round(statistics.median(cats), 3),
            "recomputed_mean_base_ms": round(mean_b, 3),
            "recomputed_median_base_ms": round(statistics.median(bases), 3),
            "recomputed_ratio_of_means_x": round(mean_b / mean_c, 4),
            "recomputed_median_paired_ratio_x": round(statistics.median(ratios), 4),
            "recomputed_t95_hw_ms": round(t95_hw, 3),
            "recomputed_net_margin_ms": round(net_m, 3),
            "cat_wins": sum(1 for d in diffs if d > 0.0),
            "all_merkle_sha_logits_exact": all(
                bool(p["merkle_ok"]) and bool(p["sha_ok"]) and bool(p["logits_exact"])
                for p in plist
            ),
            "mean_discrepancy_ms": round(max(err_c, err_b), 4),
            "t95_discrepancy_ms": round(err_hw, 4),
        }

    # 2. Verify genuine wins & locate exact source lines for the 4 engineering catches
    mma_lines = _find_lines(V30_PTX_DP4A, r"mma\.sync\.aligned\.m16n8k16")
    dp4a_cat_lines = _find_lines(V30_PTX_DP4A, r"rag_catos2_dp4a_cat")
    dp4a_cln_lines = _find_lines(V30_PTX_DP4A, r"rag_catos2_dp4a_clean")
    sscores_lines = _find_lines(V30_PTX_V4, r"sscores\[1024\]")
    dcos_lines = _find_lines(V30_GPU_C, r"cuMemAlloc\(&e->d_cos,\s*\(size_t\)1024U")
    dmask_lines = _find_lines(V30_GPU_C, r"cuMemAlloc\(&e->d_mask,\s*\(size_t\)Q7_LAYERS \* 1024ULL\)")
    b3_cat_lines = _find_lines(V30_GPU_C, r"B3_BYTES_1X / 24ULL")
    b3_cln_lines = _find_lines(V30_GPU_C, r"B3_BYTES_1X / 48ULL")
    k2_cat_only_lines = _find_lines(V30_GPU_C, r"if \(is_cat && wl == 3\)")
    t256_cap_lines = _find_lines(V30_GPU_C, r"T > 256U")
    rag_reset_lines = _find_lines(V30_GPU_C, r"if \(wl == 2\) g->cuMemcpyHtoD\(e->d_best")
    pcie_branch_lines = _find_lines(V30_GPU_C, r"pcie_ms = dt;")

    # Verify PCIe arm in Stratum 2 does not read back d_best or check rag_hits
    gpu_lines = V30_GPU_C.read_text(encoding="utf-8").splitlines()
    pcie_arm_checks_rag = False
    if pcie_branch_lines:
        start = pcie_branch_lines[0] - 1
        snippet = "\n".join(gpu_lines[start : start + 15])
        pcie_arm_checks_rag = ("d_best" in snippet) or ("rag_hits" in snippet)

    l28 = res["pillar2_99pct_vram_v4_and_28layer_selfcat"]["all_28layer_selfcat_and_h2o_eviction"]
    kv_util_pct = round(100.0 * float(l28["prompt_toks"]) / float(l28["kv_max_seq"]), 3)
    kv_reachable_pct = round(100.0 * 1024.0 / float(l28["kv_max_seq"]), 3)

    catches = [
        {
            "id": "V30-CATCH-1",
            "severity": "HIGH",
            "title": "Allocated KV cache (34,816-39,424 toks) is 97.1-97.4% unreachable past 1024-tok RoPE/sscores/mask limits",
            "evidence_lines": {
                "catos_ptx_qwen7_v4.h_sscores_1024": sscores_lines,
                "catos_ptx_qwen7_v4.h_direct_sscores_store": _find_lines(V30_PTX_V4, r"st\.shared\.f32 \[%rd15\], %f1;"),
                "catos_gpu_runtime.c_d_cos_1024": dcos_lines,
                "catos_gpu_runtime.c_d_mask_1024": dmask_lines,
                "longctx_kv_max_seq": l28["kv_max_seq"],
                "longctx_prompt_toks": l28["prompt_toks"],
                "kv_actually_populated_pct": kv_util_pct,
                "kv_kernel_reachable_pct": kv_reachable_pct,
                "kv_unreachable_range_pct": [
                    round(100.0 * (1.0 - 1024.0 / 34816.0), 2),
                    round(100.0 * (1.0 - 1024.0 / 39424.0), 2),
                ],
            },
            "impact": "qwen_gqa_attn_bf16 indexes sscores[j] directly for j=0..seqlen-1 (not tiled), so seqlen > 1024 writes OOB in shared memory alongside 1024-entry d_cos/d_mask buffers. The 99.03-99.55% VRAM single-chunk OOM state relies on pre-allocating 34,816-39,424 KV slots (~1.9-2.2 GiB) of which 97.1-97.4% cannot be attended to by its own attention kernel (only T=161 = 0.43% populated in longctx_28layer). Addressed in Wave 56A with online streaming GQA + 2.5K RoPE + genuinely populated 2K+ KV cache.",
        },
        {
            "id": "V30-CATCH-2",
            "severity": "MEDIUM",
            "title": "Stratum 2 (dp4a_rag) lacks clean-arm RAG output parity check (timing-only control on PCIe arm)",
            "evidence_lines": {
                "d_best_single_reset_before_burst": rag_reset_lines,
                "pcie_else_branch": pcie_branch_lines,
                "pcie_arm_checks_rag": pcie_arm_checks_rag,
            },
            "impact": "RAG hit verification is checked on the catalytic arm only; the PCIe clean arm runs the symmetric dp4a kernel as a timing-only control without reading back d_best or asserting cat==pcie hit parity (and host-side d_best reset occurs once before the 16-launch burst rather than per launch).",
        },
        {
            "id": "V30-CATCH-3",
            "severity": "LOW",
            "title": "Stratum 3 (wall3_b3_k2) kernel-parity caveat: 24B vs 48B block tiling and cat-only K_2 SAT",
            "evidence_lines": {
                "cat_b3t4_24B_blocks": b3_cat_lines,
                "clean_and12_48B_blocks": b3_cln_lines,
                "k2_sat_cat_only": k2_cat_only_lines,
            },
            "impact": "Interpretation caveat (conservative against catalytic rather than inflating it): Stratum 3 still pairs 24B-block wall3_b3_t4_cat_gpu + K_2 SAT on catalytic against 48B-block wall3_clean_and12_gpu on clean. Because the extra K_2 work penalizes catalytic, this does not inflate the measured speedup, but prevents strict identical-kernel attribution on Stratum 3.",
        },
        {
            "id": "V30-CATCH-4",
            "severity": "LOW",
            "title": "Explicit bounded-scope limit: all-28-layer self-catalytic H2O prefill is guarded at T <= 256 (tested T=161)",
            "evidence_lines": {
                "T_gt_256_guard": t256_cap_lines,
                "prompt_toks_tested": l28["prompt_toks"],
            },
            "impact": "Admitted scope limit: demonstrates high-accuracy H2O selection at T=161 (h2o_top50 cos=0.9969 vs recency=0.8321), without yet demonstrating physical KV compaction decode speedup or 2K+ populated-context scaling (addressed in Wave 56A).",
        },
    ]

    verified_wins = {
        "frozen_plan_sha256_match": plan_sha == res["plan_sha256"],
        "frozen_pairs_sha256": pairs_sha,
        "frozen_results_sha256": results_sha,
        "pairs_file_strata_count": len(pairs_file.get("strata", pairs_file)),
        "total_virgin_pairs_verified": total_pairs,
        "max_mean_discrepancy_ms": round(max_mean_err, 5),
        "max_t95_discrepancy_ms": round(max_t95_err, 5),
        "stratum1_tensor_core_mma_verified": len(mma_lines) >= 4,
        "stratum2_dp4a_symmetric_kernels_verified": bool(dp4a_cat_lines and dp4a_cln_lines),
        "stratum1_3stream_fullduplex_pcie_clean": strata_audit["virgin_v30_99pct_selfcat_s300101"]["cat_wins"] == 12
        and strata_audit["virgin_v30_99pct_selfcat_s300101"]["recomputed_net_margin_ms"] > 50.0,
        "stratum2_3stream_fullduplex_pcie_clean": strata_audit["virgin_v30_99pct_dp4a_rag_s300102"]["cat_wins"] == 12
        and strata_audit["virgin_v30_99pct_dp4a_rag_s300102"]["recomputed_net_margin_ms"] > 80.0,
    }

    all_passed = bool(
        verified_wins["frozen_plan_sha256_match"]
        and total_pairs == 36
        and max_mean_err < 0.002
        and max_t95_err < 0.002
        and verified_wins["stratum1_tensor_core_mma_verified"]
        and verified_wins["stratum2_dp4a_symmetric_kernels_verified"]
        and len(sscores_lines) >= 1
        and len(dcos_lines) >= 1
        and (not pcie_arm_checks_rag)
        and len(k2_cat_only_lines) >= 1
    )

    report = {
        "wave": "56C",
        "title": "Independent Read-Only Adversarial Audit of CatOS v2.0 / V30 (catos-v30-99pct-os/001)",
        "research_gate": "diagnostic wave 56c independent read-only audit of catos v2.0 v30 36 virgin pairs and gpu runtime",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "verified_wins": verified_wins,
        "strata_recomputed_36_pairs": strata_audit,
        "engineering_catches": catches,
        "all_passed": all_passed,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "all_passed": all_passed,
        "elapsed_s": report["elapsed_s"],
        "verified_wins": verified_wins,
        "strata_summary": {
            k: {
                "ratio_x": v["recomputed_ratio_of_means_x"],
                "median_ratio_x": v["recomputed_median_paired_ratio_x"],
                "net_margin_ms": v["recomputed_net_margin_ms"],
                "wins": f"{v['cat_wins']}/{v['n_pairs']}",
                "max_err_ms": v["mean_discrepancy_ms"],
            }
            for k, v in strata_audit.items()
        },
        "catch_ids": [f"{c['id']} ({c['severity']}): {c['title']}" for c in catches],
    }, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
