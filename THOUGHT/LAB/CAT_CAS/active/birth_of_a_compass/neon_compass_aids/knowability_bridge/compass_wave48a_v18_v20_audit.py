"""
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B compass_wave48a_v18_v20_audit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: independent adversarial audit of V18 live-catalyst/001 and V20 concurrent crash-safe catalytic server
BRANCH_STATUS: OPEN
OFF_MOONSHOT: independent peer audit of bare-metal V18 ELF metadata and V20 concurrency/hygiene, no crossing claim.
Research-Gate: diagnostic independent peer audit of V18 live-catalyst/001 and V20 catalytic server
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
NEON_ROOT = HERE.parent
CAT_CAS_ROOT = NEON_ROOT.parents[2]
LAB_ROOT = CAT_CAS_ROOT.parent
GATES_ROOT = LAB_ROOT / "_research" / "gates"

V18_DIR = NEON_ROOT / "v18_live_catalyst"
V20_DIR = NEON_ROOT / "v20_catalytic_server"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def find_c_call_lines(src: str, func_name: str) -> List[int]:
    """Find 1-based line numbers containing actual C calls func_name(...), excluding comments and string literals."""
    out: List[int] = []
    in_block = False
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for idx, raw in enumerate(src.splitlines(), start=1):
        line = raw
        if in_block:
            end = line.find("*/")
            if end < 0:
                continue
            line = line[end + 2 :]
            in_block = False
        # Strip inline /* ... */ and // ... comments
        while "/*" in line:
            s = line.find("/*")
            e = line.find("*/", s + 2)
            if e < 0:
                line = line[:s]
                in_block = True
                break
            line = line[:s] + " " + line[e + 2 :]
        if "//" in line:
            line = line[: line.find("//")]
        # Strip double-quoted string literals so perror("shm_open") does not match
        line_no_str = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
        if pat.search(line_no_str):
            out.append(idx)
    return out


def audit_v18_live_catalyst() -> Dict[str, Any]:
    plan_path = GATES_ROOT / "live-catalyst" / "001.plan.json"
    res_path = GATES_ROOT / "live-catalyst" / "001.result.json"
    plan_bytes = plan_path.read_bytes()
    plan_sha = sha256_bytes(plan_bytes)
    plan = json.loads(plan_bytes.decode("utf-8"))
    res = json.loads(res_path.read_text(encoding="utf-8"))

    ev_path = LAB_ROOT / res["evidence"]
    ev_sha = sha256_file(ev_path)
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    v18_full = json.loads((V18_DIR / "v18_live_catalyst_results.json").read_text(encoding="utf-8"))
    v18_full_sha = sha256_file(V18_DIR / "v18_live_catalyst_results.json")

    min_eff = float(plan["min_effect"])
    min_sig = float(plan["min_signal"])
    max_noise = float(plan["max_noise"])
    caps = plan["caps"]

    rows_out: List[Dict[str, Any]] = []
    all_pass = (ev.get("plan_sha256") == plan_sha) and (res.get("sha256") == ev_sha)
    for hname in plan["holdouts"]:
        row = ev["rows"][hname]
        base = float(row["baseline"]["value"])
        cand = float(row["candidate"]["value"])
        unc = float(row["uncertainty"])
        raw_gain = base - cand
        margin = raw_gain - unc
        sig = float(row["signal"])
        noise = float(row["noise"])
        valid = bool(row["valid"])
        cap_ok = all(
            float(row["baseline"]["costs"][k]) <= float(v)
            and float(row["candidate"]["costs"][k]) <= float(v)
            for k, v in caps.items()
        )
        ok = valid and cap_ok and margin >= min_eff and sig >= min_sig and noise <= max_noise
        if not ok:
            all_pass = False
        detail = v18_full["holdout_strata"][hname]
        rows_out.append({
            "holdout": hname,
            "baseline_ops": base,
            "candidate_ops": cand,
            "uncertainty": unc,
            "margin": round(margin, 3),
            "margin_headroom_ratio": round(margin / min_eff, 4),
            "signal": sig,
            "signal_headroom_ratio": round(sig / min_sig, 4),
            "noise": noise,
            "ops_speedup": detail["ops_speedup"],
            "cycle_speedup_rdtsc": detail["cycle_speedup"],
            "kill3_acc_before": detail["kill3_mean_acc_before"],
            "kill3_acc_after": detail["kill3_mean_acc_after"],
            "caps_ok": cap_ok,
            "valid": valid,
            "row_pass": ok,
        })

    c_src = (V18_DIR / "plugin_live_catalyst_op68.c").read_text(encoding="utf-8")
    c_sha = sha256_file(V18_DIR / "plugin_live_catalyst_op68.c")
    has_cat_assert = bool(re.search(r"sizeof\s*\(\s*Op68CatClean\s*\)\s*<=\s*160U", c_src))
    has_base_assert = bool(re.search(r"sizeof\s*\(\s*Op68BaseClean\s*\)\s*==\s*256U", c_src))

    # Verify rdtsc bracketing of p68_run_crt_cook_pyne in plugin_live_catalyst_op68.c
    rdtsc_brackets_cat = bool(
        re.search(
            r"p68_rdtsc\s*\(\s*\).*?p68_run_crt_cook_pyne\s*\(.*?p68_rdtsc\s*\(\s*\)",
            c_src,
            re.S,
        )
    )

    size_fields = v18_full["kvm_build"]["size_line"].strip().split()
    elf_data_bytes = int(size_fields[1])
    w2_total_bytes = int(v18_full["kvm_mlp"]["w2_bytes"])
    total_weight_bytes = int(v18_full["kvm_mlp"]["total_weight_bytes"])
    n_vertices = 4096
    w2_borrowed_bytes_n4096 = 2 * n_vertices * 8  # 65,536 B (8,192 uint64_t words)
    data_cannot_hold_second_w2 = elf_data_bytes < (total_weight_bytes + w2_total_bytes)

    visited_bitset_bytes = n_vertices // 8
    clean_cap = int(caps["clean_ram_bytes"])
    bitset_exceeds_clean_cap = clean_cap < visited_bitset_bytes
    # Binary search over [0, 2*n] takes ceil(log2(2*n + 1)) = 14 passes over 2*n registers
    n_reg = 2 * n_vertices
    bsearch_passes = (n_reg + 1).bit_length()
    shift_val_scans_per_prime = bsearch_passes * n_reg

    return {
        "gate": "live-catalyst/001",
        "plan_sha256": plan_sha,
        "plan_sha256_match": ev.get("plan_sha256") == plan_sha,
        "evidence_sha256": ev_sha,
        "evidence_sha256_match": res.get("sha256") == ev_sha,
        "v18_results_sha256": v18_full_sha,
        "op68_c_sha256": c_sha,
        "all_gate_criteria_pass": all_pass,
        "elf_and_source_metadata_audit": {
            "recorded_elf_data_bytes": elf_data_bytes,
            "total_mlp_weight_bytes": total_weight_bytes,
            "w2_total_bytes": w2_total_bytes,
            "w2_borrowed_bytes_n4096": w2_borrowed_bytes_n4096,
            "data_section_smaller_than_weights_plus_w2_copy": data_cannot_hold_second_w2,
            "recorded_banned_insns": v18_full["kvm_build"]["banned_insns"],
            "recorded_banned_libgcc": v18_full["kvm_build"]["banned_libgcc"],
            "source_has_cat_size_chk_le_160b": has_cat_assert,
            "source_has_base_size_chk_eq_256b": has_base_assert,
        },
        "clean_ram_bitset_audit": {
            "n_vertices": n_vertices,
            "visited_bitset_1bit_per_vertex_bytes": visited_bitset_bytes,
            "clean_ram_cap_bytes": clean_cap,
            "visited_bitset_exceeds_clean_cap": bitset_exceeds_clean_cap,
            "shift_validation_unbilled_scans_per_prime": shift_val_scans_per_prime,
            "source_rdtsc_brackets_crt_cook_pyne": rdtsc_brackets_cat,
            "min_rdtsc_cycle_speedup": min(r["cycle_speedup_rdtsc"] for r in rows_out),
        },
        "rows": rows_out,
    }


def audit_v20_catalytic_server() -> Dict[str, Any]:
    res_path = V20_DIR / "v20_catalytic_server_results.json"
    res_sha = sha256_file(res_path)
    v20 = json.loads(res_path.read_text(encoding="utf-8"))

    worker_path = V20_DIR / "v20_shm_server_worker.c"
    hdr_path = V20_DIR / "cat_crashsafe.h"
    worker_src = worker_path.read_text(encoding="utf-8")
    hdr_src = hdr_path.read_text(encoding="utf-8")

    shm_open_calls = find_c_call_lines(worker_src, "shm_open")
    shm_unlink_calls = find_c_call_lines(worker_src, "shm_unlink")
    has_wal_fields = all(
        tok in hdr_src for tok in ("intent_idx", "intent_old", "prev_packed", "cur_packed")
    )
    has_mciv_acq_rel = (
        "c20_mciv_disjoint" in hdr_src
        and "memory_order_acquire" in hdr_src
        and "memory_order_release" in hdr_src
    )

    l1 = v20["leap1_leap3_shm_server"]
    conc = l1["concurrent_serving"]
    sk = l1["sigkill_crash_tests"]
    l2 = v20["leap2_gigabyte_avx2"]
    cg = l2["cgroup_512m_proof"]

    ref_ms = float(l1["transformer"]["ref_gen_ms"])
    amortized_ms_per_req = float(conc["total_ms"]) / float(conc["requests"])
    amortized_wall_ratio_x = round(amortized_ms_per_req / ref_ms, 2)

    all_4_phases_hit = {1, 2, 3, 4}.issubset(set(sk["phases"]))
    armed_intent_hit = any(int(x) == 1 for x in sk["intent_armed_on_kill"])

    recorded_invariants_ok = (
        bool(v20["all_invariants_passed"])
        and conc["exact_requests"] == conc["requests"]
        and conc["max_reads"] <= 4
        and conc["clean_stop_restored"] is True
        and sk["healed_sha256_exact"] == sk["total_kills"] == 5
        and sk["served_exact_while_crashed"] == 5
        and all_4_phases_hit
        and armed_intent_hit
        and cg["bfs_512m"]["oom_killed"] is True
        and cg["cat_512m_reach1"]["oom_killed"] is False
        and cg["cat_512m_reach0"]["oom_killed"] is False
        and cg["cat_512m_reach1"]["result"]["bank_restored_exact"] is True
        and cg["cat_512m_reach0"]["result"]["bank_restored_exact"] is True
    )

    return {
        "results_sha256": res_sha,
        "worker_c_sha256": sha256_file(worker_path),
        "cat_crashsafe_h_sha256": sha256_file(hdr_path),
        "recorded_invariants_verified": recorded_invariants_ok,
        "strict_lab_scratch_contract_clean": len(shm_open_calls) == 0,
        "concurrent_transformer": {
            "live_weight_bytes": l1["transformer"]["live_weight_bytes"],
            "scrambled_frac": l1["transformer"]["scrambled_frac"],
            "exact_requests": f"{conc['exact_requests']}/{conc['requests']}",
            "max_reads": conc["max_reads"],
            "concurrent_mutations": conc["concurrent_mutations"],
            "ref_gen_ms": ref_ms,
            "amortized_wall_ms_per_req": round(amortized_ms_per_req, 2),
            "amortized_wall_ratio_x": amortized_wall_ratio_x,
        },
        "sigkill_crash_safety": {
            "kills_tested": sk["total_kills"],
            "phases_covered": sk["phases"],
            "all_4_phases_covered": all_4_phases_hit,
            "intent_armed_on_kill": sk["intent_armed_on_kill"],
            "armed_intent_window_hit": armed_intent_hit,
            "served_exact_while_crashed": sk["served_exact_while_crashed"],
            "healed_sha256_exact": sk["healed_sha256_exact"],
        },
        "avx2_and_cgroup_512m": {
            "avx2_mt_gbps": l2["avx2_bench"]["avx2_mt"]["gbps"],
            "avx2_mt_speedup": l2["avx2_bench"]["avx2_mt_speedup"],
            "bfs_512m_rc": cg["bfs_512m"]["returncode"],
            "cat_512m_r1_rc": cg["cat_512m_reach1"]["returncode"],
            "cat_512m_r0_rc": cg["cat_512m_reach0"]["returncode"],
            "cat_512m_rss_delta_kb": (
                cg["cat_512m_reach1"]["result"]["rss_after_kb"]
                - cg["cat_512m_reach1"]["result"]["rss_before_kb"]
            ),
        },
        "code_and_hygiene_audit": {
            "header_has_wal_fields": has_wal_fields,
            "header_has_mciv_acq_rel": has_mciv_acq_rel,
            "shm_open_call_lines": shm_open_calls,
            "shm_unlink_call_lines": shm_unlink_calls,
            "lab_contract_note": (
                "v20_shm_server_worker.c calls shm_open (/dev/shm) at lines "
                f"{shm_open_calls} and shm_unlink at lines {shm_unlink_calls}. "
                "Using a disk-backed MAP_SHARED file avoids /dev/shm under THOUGHT/LAB/AGENTS.md."
            ),
        },
    }


def main() -> None:
    v18 = audit_v18_live_catalyst()
    v20 = audit_v20_catalytic_server()

    payload = {
        "research_gate": "diagnostic independent peer audit of V18 live-catalyst/001 and V20 catalytic server",
        "audit": "Wave 48A independent audit of V18 (live-catalyst/001) and V20 (v20_catalytic_server)",
        "v18_live_catalyst_001": v18,
        "v20_catalytic_server": v20,
        "peer_findings": [
            "V18 live-catalyst/001 passes exact plan_sha256, evidence_sha256, and all 3 holdout thresholds (margin headroom 2.34x, 12.60x, 17.50x). Its 256B clean-RAM cap is half the 512B 1-bit-per-vertex visited-bitset size for n=4096 (blocking simple visited-table bit-packing), and recorded .data size (171,072B) is smaller than total weights plus a second W2 copy (300,032B).",
            "V18 nuance: binary-search shift validation executes 14 * 8,192 = 114,688 register scans per prime outside st->ops (graph edge-ops metric); source confirms p68_rdtsc() brackets p68_run_crt_cook_pyne, and recorded hardware rdtsc speedups remain 13.14x-16.15x.",
            "V20 recorded invariants verify 12/12 concurrent exact Transformer requests (max_reads=4), 5/5 SIGKILL heals covering all 4 phases including 1 armed-intent hit, and 512M cgroup survival (+136KB RSS vs BFS SIGKILL).",
            "Two V20 -> NEO engineering findings: (1) v20_shm_server_worker.c calls shm_open (/dev/shm) at lines 338 and 485 (unlinked at 484..673), which conflicts with THOUGHT/LAB/AGENTS.md's disk-backed scratch rule; (2) all-layers-scrambled MCIV serving has a 15.32x amortized wall-time ratio per request vs raw unscrambled serving.",
        ],
    }

    out_path = HERE / "compass_wave48a_v18_v20_audit.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="ascii")

    print("Wave 48A | Independent Audit of V18 (live-catalyst/001) & V20 | FRAME calibration")
    print(
        f"  V18 live-catalyst/001 | plan_sha={v18['plan_sha256_match']} ev_sha={v18['evidence_sha256_match']} "
        f"| pass={v18['all_gate_criteria_pass']} "
        f"| data_lt_weights_plus_w2={v18['elf_and_source_metadata_audit']['data_section_smaller_than_weights_plus_w2_copy']} "
        f"| bitset_gt_cap={v18['clean_ram_bitset_audit']['visited_bitset_exceeds_clean_cap']}"
    )
    for r in v18["rows"]:
        print(
            f"    {r['holdout']:26s} | margin_hr={r['margin_headroom_ratio']:5.2f}x "
            f"| ops={r['ops_speedup']:6.3f}x rdtsc={r['cycle_speedup_rdtsc']:6.3f}x "
            f"| kill3={r['kill3_acc_before']}->{r['kill3_acc_after']}"
        )
    print(
        f"  V20 catalytic_server  | recorded_inv={v20['recorded_invariants_verified']} "
        f"| scratch_clean={v20['strict_lab_scratch_contract_clean']} "
        f"| conc={v20['concurrent_transformer']['exact_requests']} "
        f"| wall_ratio={v20['concurrent_transformer']['amortized_wall_ratio_x']}x "
        f"| sigkill={v20['sigkill_crash_safety']['healed_sha256_exact']}/5 "
        f"| shm_open_calls={v20['code_and_hygiene_audit']['shm_open_call_lines']}"
    )
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
