#!/usr/bin/env python3
"""audit_wave57c_catos_v31_independent.py - Wave 57C: Independent Read-Only Adversarial Audit of
CatOS v2.1 / V31 (catos-v30-99pct-os/002). Zero edits to catos/.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: /run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/audit_wave57c_catos_v31_independent.py
HARDWARE DEPENDENCY: none (pure stdlib read-only audit of frozen V31 artifacts & C/PTX sources)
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
CATOS_DIR = HERE.parent / "catos"
LAB_ROOT = HERE.parents[4]
PLAN_FILE = LAB_ROOT / "_research" / "gates" / "catos-v30-99pct-os" / "002.plan.json"
V31_RESULTS = CATOS_DIR / "catos_v31_results.json"
V31_PAIRS = CATOS_DIR / "catos_v31_pairs.json"
V31_PTX = CATOS_DIR / "include" / "catos_ptx_v31_longctx.h"
V31_RT = CATOS_DIR / "substrates" / "catos_v21_runtime.c"
V31_COMPASS = CATOS_DIR / "python" / "catos_active_compass.py"
OUT_JSON = HERE / "wave57c_catos_v31_independent_audit_results.json"

T95_DF11 = 2.200985160082949


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _find_lines(path: Path, pattern: str) -> List[int]:
    rx = re.compile(pattern)
    out: List[int] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if rx.search(line):
            out.append(i)
    return out


def _recompute_stratum(pairs: List[Dict[str, Any]], cand_key: str, base_key: str, rep_cand: float, rep_base: float, rep_hw: float) -> Dict[str, Any]:
    cands = [float(p[cand_key]) for p in pairs]
    bases = [float(p[base_key]) for p in pairs]
    diffs = [b - c for c, b in zip(cands, bases)]
    ratios = [b / c for c, b in zip(cands, bases)]
    n = len(diffs)
    mean_c = sum(cands) / n
    mean_b = sum(bases) / n
    mean_d = sum(diffs) / n
    sd_d = statistics.stdev(diffs) if n > 1 else 0.0
    hw = T95_DF11 * sd_d / math.sqrt(n)
    return {
        "n_pairs": n,
        "recomputed_mean_cand_ms": round(mean_c, 3),
        "reported_mean_cand_ms": rep_cand,
        "recomputed_mean_base_ms": round(mean_b, 3),
        "reported_mean_base_ms": rep_base,
        "recomputed_mean_saved_ms": round(mean_d, 3),
        "recomputed_t95_hw_ms": round(hw, 3),
        "reported_t95_hw_ms": rep_hw,
        "recomputed_net_margin_ms": round(mean_d - hw, 3),
        "recomputed_ratio_of_means_x": round(mean_b / mean_c, 4),
        "recomputed_median_paired_ratio_x": round(statistics.median(ratios), 4),
        "cand_wins": sum(1 for d in diffs if d > 0.0),
        "mean_discrepancy_ms": round(max(abs(mean_c - rep_cand), abs(mean_b - rep_base)), 5),
        "t95_discrepancy_ms": round(abs(hw - rep_hw), 5),
    }


def main() -> int:
    t0 = time.perf_counter()
    res = json.loads(V31_RESULTS.read_text(encoding="utf-8"))
    pairs_doc = json.loads(V31_PAIRS.read_text(encoding="utf-8"))
    plan_sha = _sha256(PLAN_FILE)
    pairs_sha = _sha256(V31_PAIRS)
    results_sha = _sha256(V31_RESULTS)

    raw_strata = res["pillar3_gate_raw_strata"]
    specs = [
        ("virgin_v31_surgical_kv_7b_s310101", "catalytic_selective_ms", "ordinary_full_ms"),
        ("virgin_v31_4k_holo_h2o_s310102", "h2o_2k_64tok_ms", "full4k_64tok_ms"),
        ("virgin_v31_holo2_plugin_dispatch_s310103", "cat_ms", "pcie3_ms"),
    ]
    strata_audit: Dict[str, Any] = {}
    max_mean_err = 0.0
    max_t95_err = 0.0
    total_pairs = 0
    for sname, ck, bk in specs:
        s = raw_strata[sname]
        a = _recompute_stratum(
            s["obs"]["pairs"], ck, bk,
            float(s["mean_candidate_ms"]), float(s["mean_baseline_ms"]), float(s["half_width_ms"])
        )
        strata_audit[sname] = a
        max_mean_err = max(max_mean_err, a["mean_discrepancy_ms"])
        max_t95_err = max(max_t95_err, a["t95_discrepancy_ms"])
        total_pairs += a["n_pairs"]

    # Source-level checks (read-only)
    ptx_tile_lines = _find_lines(V31_PTX, r"sscores\[256\]")
    ptx_bar_mnew = _find_lines(V31_PTX, r"ld\.shared\.f32 %f7, \[%rd16\]; bar\.sync 0;")
    ptx_bar_val = _find_lines(V31_PTX, r"ld\.shared\.f32 %f9, \[%rd16\]; bar\.sync 0;")
    ptx_b8_smem = _find_lines(V31_PTX, r"\.shared \.align 16 \.f32 sx\[1024\];")

    rt_lines = V31_RT.read_text(encoding="utf-8").splitlines()
    plain_block_lines = _find_lines(V31_RT, r"double plain_sel_ms = now_ms\(\) - tp0;")
    plain_scored = False
    if plain_block_lines:
        idx = plain_block_lines[0] - 1
        blk = "\n".join(rt_lines[max(0, idx - 12) : idx + 2])
        plain_scored = ("argmax_f32" in blk)

    cat_receipt_lines = _find_lines(V31_RT, r"words16\[k\] = \(ep->alpha_new_tok")
    direct_rev_step_lines = _find_lines(V31_RT, r"ep->rev_toks\[ep->p_edit \+ s\]")
    fixed_mid_lines = _find_lines(V31_RT, r"ep->p_late_start - ep->p_alpha_end")
    compass_s2_lines = _find_lines(V31_COMPASS, r"FINAL_CODE")

    s2_obs = raw_strata["virgin_v31_4k_holo_h2o_s310102"]["obs"]
    s2_pop_pct = round(100.0 * float(s2_obs["seq_len"]) / float(s2_obs["kv_max_seq"]), 2)

    catches = [
        {
            "id": "V31-CATCH-1",
            "severity": "MEDIUM",
            "title": "Door 2B plain_selective branch is timed but never scored for Alpha/Beta accuracy (confirms NEO-20261222082701)",
            "evidence_lines": {
                "catos_v21_runtime.c_plain_sel_ms": plain_block_lines,
                "plain_branch_calls_argmax": plain_scored,
            },
            "impact": "Condition D measures plain_selective_ms (306.565 ms mean vs 309.857 ms catalytic) but only scores argmax on Condition E (catalytic) and Condition A (ordinary replay). Parity of the plain selective arm should be asserted explicitly.",
        },
        {
            "id": "V31-CATCH-2",
            "severity": "MEDIUM",
            "title": "Door 2B Layer-14 Z/2^32Z kernel round-trips a 16-word token hash receipt rather than causally transporting KV bytes",
            "evidence_lines": {
                "catos_v21_runtime.c_words16_receipt": cat_receipt_lines,
                "catos_v21_runtime.c_direct_rev_toks": direct_rev_step_lines,
            },
            "impact": "The 16-word receipt is round-tripped through Layer-14 and restored, then qwen7_step_1tok runs directly on ep->rev_toks. Unlike Wave 56A/56B kv_cat_roundtrip_q7 (which round-trips the actual 56 KiB BF16 K/V slice and writes recovered bytes back into d_kcache/d_vcache), this tests catalytic receipt integrity rather than causal KV-carrier transport.",
        },
        {
            "id": "V31-CATCH-3",
            "severity": "MEDIUM",
            "title": "Door 2B surgical KV revision still uses a hardcoded frozen middle range (~349 toks) rather than automatic P[:,p_edit] causal-cone discovery",
            "evidence_lines": {
                "catos_v21_runtime.c_fixed_mid_span": fixed_mid_lines,
                "s310101_total_toks": raw_strata["virgin_v31_surgical_kv_7b_s310101"]["obs"]["pairs"][0]["total_toks"],
            },
            "impact": "Acknowledged in WALL3-20261222081929 Next; Wave 57B extends Wave 56A's automatic P[:,p_edit] causal-cone discovery to sparse B=8 batched 4K execution with sequential multi-edit committed state.",
        },
        {
            "id": "V31-CATCH-4",
            "severity": "LOW",
            "title": "Door 2A fixed-order shortcut (NEO-20261222082701) & 12.12% KV population of 33,792-slot OOM buffer",
            "evidence_lines": {
                "catos_active_compass.py_final_code_refs": compass_s2_lines[:5],
                "s310102_seq_len": s2_obs["seq_len"],
                "s310102_kv_max_seq": s2_obs["kv_max_seq"],
                "s310102_populated_pct": s2_pop_pct,
            },
            "impact": "V31 fully closed V30's sscores[1024] OOB ceiling (all 33,792 slots are now kernel-reachable via tiled streaming GQA and 4,096 tokens = 28x more populated than V30's 161), though 87.9% of the OOM KV allocation remains unused padding and Door 2A permits fixed single-probe / S2->S0->S1 solutions (addressed in Wave 57A dual-uncertainty EVOI + abstention).",
        },
    ]

    verified_wins = {
        "frozen_plan_sha256_match": plan_sha == pairs_doc["plan_sha256"],
        "frozen_pairs_sha256": pairs_sha,
        "frozen_results_sha256": results_sha,
        "total_virgin_pairs_verified": total_pairs,
        "max_mean_discrepancy_ms": round(max_mean_err, 5),
        "max_t95_discrepancy_ms": round(max_t95_err, 5),
        "v30_sscores1024_ceiling_closed": bool(ptx_tile_lines and ptx_bar_mnew and ptx_bar_val),
        "shared_mem_b8_gemm_verified": bool(ptx_b8_smem),
        "stratum1_surgical_kv_12_of_12": strata_audit["virgin_v31_surgical_kv_7b_s310101"]["cand_wins"] == 12,
        "stratum2_4k_h2o_compaction_12_of_12": strata_audit["virgin_v31_4k_holo_h2o_s310102"]["cand_wins"] == 12
        and s2_obs["full4k_needle_hits"] == 12 and s2_obs["h2o_2k_needle_hits"] == 12 and s2_obs["recency50_needle_hits"] == 0,
        "stratum3_holo2_pcie_12_of_12": strata_audit["virgin_v31_holo2_plugin_dispatch_s310103"]["cand_wins"] == 12
        and raw_strata["virgin_v31_holo2_plugin_dispatch_s310103"]["obs"]["rag_hits"] == 4608,
    }

    all_passed = bool(
        verified_wins["frozen_plan_sha256_match"]
        and total_pairs == 36
        and max_mean_err < 0.002
        and max_t95_err < 0.002
        and verified_wins["v30_sscores1024_ceiling_closed"]
        and verified_wins["stratum1_surgical_kv_12_of_12"]
        and verified_wins["stratum2_4k_h2o_compaction_12_of_12"]
        and verified_wins["stratum3_holo2_pcie_12_of_12"]
        and (not plain_scored)
        and bool(cat_receipt_lines)
    )

    report = {
        "wave": "57C",
        "title": "Independent Read-Only Adversarial Audit of CatOS v2.1 / V31 (catos-v30-99pct-os/002)",
        "research_gate": "diagnostic wave 57c independent read-only audit of catos v2.1 v31 36 virgin pairs and longctx ptx",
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
                "wins": f"{v['cand_wins']}/{v['n_pairs']}",
                "max_err_ms": v["mean_discrepancy_ms"],
            }
            for k, v in strata_audit.items()
        },
        "catch_ids": [f"{c['id']} ({c['severity']}): {c['title']}" for c in catches],
    }, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
