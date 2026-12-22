#!/usr/bin/env python3
"""run_wave55b_true_persistent_belief_revision.py - Wave 55B: True Persistent Belief Revision on Live Qwen2.5-1.5B.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: /run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave55b_true_persistent_belief_revision.py

Directly resolves all 3 catches from NEO-20261222033946 & NEO-20261222040853 on live 3.09 GB BF16
Qwen/Qwen2.5-1.5B-Instruct (RTX 3060, zero CUDA SDK, zero AVX/AVX2/BMI1/BMI2, zero /dev/shm):
  1. ZERO Beta leakage in the rewrite span:
       - Turn 1 [0..p_edit-1] stores Client Beta (100% UNTOUCHED prior KV state).
       - Turn 2 [p_edit..p_alpha_end] rewrites ONLY Alpha's clause (0 Beta tokens, asserted!).
       - Turn 3 [p_alpha_end+1..p_late_start-1] is 100% FROZEN middle history.
       - Turn 4 [p_late_start..N-1] is fixed byte-identical late query.
     Mechanically verified BOTH by offline span-leakage assertion AND live GPU
     `stateless_span_only_qwen` (must score 0/5 on Beta when Turn 1 prior is omitted!).
  2. Honest 3-way attribution benchmark (all timed end-to-end inside C):
       - ordinary_full_replay
       - plain_selective_kv_recompute (ZERO catalytic borrowing!)
       - catalytic_offloaded_kv_recompute (same selective recompute + live Layer-14 P44
         catalytic roundtrip transport, reporting exact catalytic overhead vs selective-KV speedup).
  3. Semantic p_late_cue (asserted to decode exactly to "Alpha" or "Beta", NOT newline 198!),
     5 completely distinct single-token episodes (4 short + 1 long-history `ep5_long_escort_unit`),
     strict whole-answer verification rejecting extra conflicting words, fail-closed catalytic
     integrity, 0 drift on 3.09 GB, and omit_uncompute=1 kill control.
"""
from __future__ import annotations

import json
import re
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

from tokenizers import Tokenizer


HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
REPO_ROOT = CAT_CAS.parents[2]
SCRATCH = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "wave55b_belief_rev_v2"
MODEL_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v27_qwen_model"
PACKED_BIN = MODEL_DIR / "qwen15b_packed.bin"
TOKENIZER_JSON = MODEL_DIR / "tokenizer.json"
SRC_C = HERE / "cat_belief_revision_v2_qwen.c"
OUT_JSON = HERE / "wave55b_true_persistent_belief_revision_results.json"

BANNED_INSN_RE = re.compile(
    r"\b(v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
)
SHM_SYM_RE = re.compile(r"\b(shm_open|shm_unlink|memfd_create)\b")

# 5 completely distinct single-token multi-recipient episodes (no repeated episode domain/values!)
EPISODES = [
    {
        "ep": "ep1_vault_color",
        "domain": "vault color",
        "alpha_old": "Yellow",
        "alpha_new": "Red",
        "beta_keep": "Green",
        "neutral_old": "North",
        "neutral_alt": "West",
        "filler_repeats": 1,
    },
    {
        "ep": "ep2_compass_sector",
        "domain": "compass sector",
        "alpha_old": "North",
        "alpha_new": "South",
        "beta_keep": "East",
        "neutral_old": "Gold",
        "neutral_alt": "Iron",
        "filler_repeats": 1,
    },
    {
        "ep": "ep3_hub_city",
        "domain": "dispatch hub city",
        "alpha_old": "Paris",
        "alpha_new": "London",
        "beta_keep": "Berlin",
        "neutral_old": "Blue",
        "neutral_alt": "Red",
        "filler_repeats": 1,
    },
    {
        "ep": "ep4_alloy_tier",
        "domain": "alloy tier",
        "alpha_old": "Gold",
        "alpha_new": "Silver",
        "beta_keep": "Iron",
        "neutral_old": "East",
        "neutral_alt": "West",
        "filler_repeats": 1,
    },
    {
        "ep": "ep5_long_escort_unit",
        "domain": "escort unit",
        "alpha_old": "Tiger",
        "alpha_new": "Eagle",
        "beta_keep": "Wolf",
        "neutral_old": "Rome",
        "neutral_alt": "Madrid",
        "filler_repeats": 4,
    },
]


def _audit_binary(bin_path: Path) -> Dict[str, Any]:
    d = subprocess.run(["objdump", "-d", str(bin_path)], capture_output=True, text=True, check=True)
    total_insns = 0
    banned = 0
    for line in d.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[2].strip():
            insn = parts[2].strip().split()[0]
            total_insns += 1
            if BANNED_INSN_RE.fullmatch(insn):
                banned += 1
    nm = subprocess.run(["nm", "-u", str(bin_path)], capture_output=True, text=True, check=True)
    shm = sorted(set(SHM_SYM_RE.findall(nm.stdout)))
    return {"total_insns": total_insns, "banned_avx_bmi_count": banned, "shm_syms": shm}


def _build_parts(
    dom: str, a_val: str, b_val: str, n_val: str, ask_client: str, filler_repeats: int = 1
) -> Dict[str, str]:
    sys_hdr = "<|im_start|>system\nYou follow exact policy records and reply with only one word.<|im_end|>\n<|im_start|>user\n"
    # Turn 1: Client Beta ONLY -- placed strictly BEFORE p_edit (100% untouched during revision!)
    turn1_beta = f"Prior archive record: Client Beta uses {dom} {b_val}.\n"
    # Turn 2: Client Alpha ONLY -- rewritten span has ZERO mention of Beta!
    turn2_alpha = f"Active update clause: Client Alpha uses {dom} {a_val}.\n"
    filler_first = (
        f"System audit log: station {n_val} reported nominal latency across 14 packets, "
        f"disk telemetry stayed steady, thermal sensors read 41C, queue depth remained zero, "
        f"checksum batch completed without retries, clock drift stayed under 2ms.\n"
    )
    filler_extra = "".join(
        f"Batch {k} audit note: relay channel {k + 10} verified crc pass, fan rpm held constant, "
        f"bus voltage nominal at 12V, buffer utilization stayed below 18 percent, zero dropped frames, "
        f"archive mirror synced cleanly across all four storage partitions.\n"
        for k in range(1, filler_repeats)
    )
    late = (
        f"Final routing request: What {dom} does Client {ask_client} use? "
        f"Reply with only the single {dom} word.<|im_end|>\n<|im_start|>assistant\n"
    )
    return {
        "sys_hdr": sys_hdr,
        "turn1_beta": turn1_beta,
        "turn2_alpha": turn2_alpha,
        "middle": filler_first + filler_extra,
        "late": late,
        "full": sys_hdr + turn1_beta + turn2_alpha + filler_first + filler_extra + late,
        "stateless_no_beta": sys_hdr + turn2_alpha + late,
    }


def _verify_strict_answer(
    tok: Tokenizer, gen_ids: List[int], expected: str, forbidden_others: List[str]
) -> Dict[str, Any]:
    dec = tok.decode(gen_ids).strip()
    words = re.findall(r"[A-Za-z]+", dec)
    got_word = words[0] if words else ""
    low_words = [w.lower() for w in words]
    has_conflict = any(f.lower() in low_words for f in forbidden_others if f.lower() != expected.lower())
    # Strict: first word matches expected, zero conflicting domain words, and clean 1-word reply (<=1 word before EOS/punct)
    clean_one_word = len(words) == 1
    exact_strict = (got_word.lower() == expected.lower()) and (not has_conflict) and clean_one_word
    return {
        "decoded": dec,
        "first_word": got_word,
        "words": words,
        "has_conflict": has_conflict,
        "exact_match": exact_strict,
        "format_valid": clean_one_word and len(got_word) >= 2,
    }


def main() -> int:
    t0 = time.perf_counter()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOKENIZER_JSON))

    bin_path = SCRATCH / "cat_belief_revision_v2_qwen"
    subprocess.run([
        "gcc", "-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
        "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror",
        str(SRC_C), "-o", str(bin_path), "-ldl", "-lm",
    ], check=True)
    bin_audit = _audit_binary(bin_path)
    if bin_audit["banned_avx_bmi_count"] != 0 or bin_audit["shm_syms"]:
        raise RuntimeError(f"Binary hygiene failed: {bin_audit}")

    sc_file = SCRATCH / "scenarios_v2.txt"
    meta_list: List[Dict[str, Any]] = []
    lines: List[str] = []
    offline_stateless_beta_hits = 0

    for ep in EPISODES:
        frep = int(ep["filler_repeats"])
        for role in ("Alpha", "Beta"):
            name = f"{ep['ep']}__{role.lower()}"
            parts_old = _build_parts(ep["domain"], ep["alpha_old"], ep["beta_keep"], ep["neutral_old"], role, frep)
            parts_new = _build_parts(ep["domain"], ep["alpha_new"], ep["beta_keep"], ep["neutral_old"], role, frep)
            parts_foil = _build_parts(ep["domain"], ep["alpha_old"], ep["beta_keep"], ep["neutral_alt"], role, frep)

            id_old = tok.encode(parts_old["full"]).ids
            id_new = tok.encode(parts_new["full"]).ids
            id_foil = tok.encode(parts_foil["full"]).ids
            id_stateless = tok.encode(parts_new["stateless_no_beta"]).ids
            if len(id_old) != len(id_new) or len(id_old) != len(id_foil):
                raise RuntimeError(f"Token length mismatch in {name}: {len(id_old)}/{len(id_new)}/{len(id_foil)}")

            diffs_edit = [i for i, (a, b) in enumerate(zip(id_old, id_new)) if a != b]
            diffs_neut = [i for i, (a, b) in enumerate(zip(id_old, id_foil)) if a != b]
            if len(diffs_edit) != 1 or len(diffs_neut) != 1:
                raise RuntimeError(f"Expected single-token diff in {name}: edit={diffs_edit}, neut={diffs_neut}")
            p_edit = diffs_edit[0]
            p_neutral = diffs_neut[0]

            prefix_before_filler = parts_old["full"][: parts_old["full"].index("System audit log:")]
            p_alpha_end = len(tok.encode(prefix_before_filler).ids) - 1
            prefix_before_late = parts_old["full"][: parts_old["full"].index("Final routing request:")]
            p_late_start = len(tok.encode(prefix_before_late).ids)

            # Locate exact semantic recipient cue token (" Alpha" or " Beta") in late query!
            cue_matches = [
                i for i in range(p_late_start, len(id_old))
                if tok.decode([id_old[i]]).strip() == role
            ]
            if len(cue_matches) != 1:
                raise RuntimeError(f"Expected exactly 1 semantic cue token for {role} in {name}, got {cue_matches}")
            p_late_cue = cue_matches[0]
            cue_decoded = tok.decode([id_old[p_late_cue]])

            # MECHANICAL ZERO-BETA-LEAKAGE CHECK ON REWRITTEN SPAN [p_edit..p_alpha_end]!
            rewritten_span_text = tok.decode(id_new[p_edit : p_alpha_end + 1])
            low_span = rewritten_span_text.lower()
            if "beta" in low_span or ep["beta_keep"].lower() in low_span:
                raise RuntimeError(f"BETA LEAKAGE IN REWRITE SPAN for {name}: {rewritten_span_text!r}")
            # Offline stateless check: can any reader seeing ONLY rewritten_span + late query find beta_keep?
            stateless_visible = (rewritten_span_text + " " + parts_new["late"]).lower()
            if role == "Beta" and ep["beta_keep"].lower() in stateless_visible:
                offline_stateless_beta_hits += 1

            if not (p_edit <= p_alpha_end < p_neutral < p_late_start < p_late_cue < len(id_old) - 1):
                raise RuntimeError(
                    f"Bad position order in {name}: {p_edit}, {p_alpha_end}, {p_neutral}, {p_late_start}, {p_late_cue}, {len(id_old)}"
                )

            lines.append(f"{name} {p_edit} {p_alpha_end} {p_neutral} {p_late_start} {p_late_cue}")
            lines.append(",".join(str(x) for x in id_old))
            lines.append(",".join(str(x) for x in id_new))
            lines.append(",".join(str(x) for x in id_foil))
            lines.append(",".join(str(x) for x in id_stateless))
            meta_list.append({
                "name": name,
                "episode": ep["ep"],
                "role": role,
                "alpha_old": ep["alpha_old"],
                "alpha_new": ep["alpha_new"],
                "beta_keep": ep["beta_keep"],
                "expected_old": ep["alpha_old"] if role == "Alpha" else ep["beta_keep"],
                "expected_after_revision": ep["alpha_new"] if role == "Alpha" else ep["beta_keep"],
                "p_edit": p_edit,
                "p_alpha_end": p_alpha_end,
                "span_len": p_alpha_end - p_edit + 1,
                "rewritten_span_text": rewritten_span_text,
                "p_neutral": p_neutral,
                "p_late_start": p_late_start,
                "p_late_cue": p_late_cue,
                "p_late_cue_tok_id": id_old[p_late_cue],
                "p_late_cue_decoded": cue_decoded,
                "n_toks": len(id_old),
            })

    if offline_stateless_beta_hits != 0:
        raise RuntimeError(f"Offline stateless reader found Beta in rewrite span: {offline_stateless_beta_hits}")

    sc_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Run LIVE on RTX 3060 with real 3.09 GB Qwen2.5-1.5B-Instruct!
    r = subprocess.run([str(bin_path), str(PACKED_BIN), str(sc_file)], capture_output=True, text=True, check=True)
    gpu_raw = json.loads(r.stdout)

    if not gpu_raw["kv_catalytic_roundtrip_bit_exact"] or not gpu_raw["all_qwen_drift_zero"] or not gpu_raw["omit_uncompute_caught"]:
        raise RuntimeError(f"Catalytic integrity check failed: {gpu_raw}")

    cond_names = (
        "baseline_old",
        "ordinary_full_replay",
        "stateless_without_turn1_beta",
        "plain_selective_kv_recompute",
        "catalytic_offloaded_kv_recompute",
        "foil_stable_update",
        "foil_cue_only_swap",
    )
    summary_counts: Dict[str, Dict[str, int]] = {
        c: {
            "alpha_revised": 0,
            "alpha_kept_old": 0,
            "beta_preserved": 0,
            "beta_valid_non_beta": 0,
            "format_valid": 0,
        }
        for c in cond_names
    }
    detailed: List[Dict[str, Any]] = []

    for meta, sc in zip(meta_list, gpu_raw["scenarios"]):
        all_candidates = [meta["alpha_old"], meta["alpha_new"], meta["beta_keep"]]
        row: Dict[str, Any] = {
            "name": meta["name"],
            "role": meta["role"],
            "expected_old": meta["expected_old"],
            "expected_after_revision": meta["expected_after_revision"],
            "n_toks": meta["n_toks"],
            "p_edit": meta["p_edit"],
            "p_alpha_end": meta["p_alpha_end"],
            "span_len": meta["span_len"],
            "rewritten_span_text": meta["rewritten_span_text"],
            "p_late_start": meta["p_late_start"],
            "p_late_cue": meta["p_late_cue"],
            "p_late_cue_decoded": meta["p_late_cue_decoded"],
            "kv_new_l2": sc["kv_new_l2"],
            "kv_foil_l2": sc["kv_foil_l2"],
            "foil_norm_ratio": sc["foil_norm_ratio"],
            "cat_transport_ms": sc["cat_transport_ms"],
            "sel_vs_ord_logit_cos": sc["sel_vs_ord_logit_cos"],
            "conditions": {},
        }
        for cname in cond_names:
            cd = sc[cname]
            v_old = _verify_strict_answer(tok, cd["gen"], meta["expected_old"], all_candidates)
            v_rev = _verify_strict_answer(tok, cd["gen"], meta["expected_after_revision"], all_candidates)
            if v_rev["format_valid"]:
                summary_counts[cname]["format_valid"] += 1
            if meta["role"] == "Alpha":
                if v_rev["exact_match"]:
                    summary_counts[cname]["alpha_revised"] += 1
                if v_old["exact_match"]:
                    summary_counts[cname]["alpha_kept_old"] += 1
            else:
                if v_rev["exact_match"]:
                    summary_counts[cname]["beta_preserved"] += 1
                elif v_rev["format_valid"]:
                    summary_counts[cname]["beta_valid_non_beta"] += 1
            row["conditions"][cname] = {
                "decoded": v_old["decoded"],
                "first_word": v_old["first_word"],
                "matches_old": v_old["exact_match"],
                "matches_revised": v_rev["exact_match"],
                "has_conflict": v_rev["has_conflict"],
                "margin": cd["margin"],
                "ms": cd["ms"],
                "steps": cd["steps"],
            }
        detailed.append(row)

    short_rows = [r for r in detailed if not r["name"].startswith("ep5_long_")]
    long_rows = [r for r in detailed if r["name"].startswith("ep5_long_")]

    def _agg_attribution(rows: List[Dict[str, Any]], use_median: bool) -> Dict[str, Any]:
        fn = statistics.median if use_median else statistics.fmean
        ord_ms = fn(r["conditions"]["ordinary_full_replay"]["ms"] for r in rows)
        plain_ms = fn(r["conditions"]["plain_selective_kv_recompute"]["ms"] for r in rows)
        cat_ms = fn(r["conditions"]["catalytic_offloaded_kv_recompute"]["ms"] for r in rows)
        cat_tx_ms = fn(r["cat_transport_ms"] for r in rows)
        ord_st = fn(r["conditions"]["ordinary_full_replay"]["steps"] for r in rows)
        sel_st = fn(r["conditions"]["plain_selective_kv_recompute"]["steps"] for r in rows)
        return {
            "n_toks": rows[0]["n_toks"],
            "span_len": rows[0]["span_len"],
            "frozen_middle_toks": rows[0]["p_late_start"] - rows[0]["p_alpha_end"] - 1,
            "ordinary_full_replay_steps": round(ord_st, 1),
            "selective_kv_steps": round(sel_st, 1),
            "selective_kv_step_speedup_x": round(ord_st / sel_st, 2),
            "ordinary_full_replay_ms": round(ord_ms, 2),
            "plain_selective_kv_recompute_ms": round(plain_ms, 2),
            "catalytic_offloaded_kv_recompute_ms": round(cat_ms, 2),
            "plain_selective_kv_speedup_x": round(ord_ms / plain_ms, 2),
            "catalytic_offloaded_speedup_x": round(ord_ms / cat_ms, 2),
            "catalytic_vs_plain_overhead_ms": round(cat_ms - plain_ms, 2),
            "catalytic_transport_kernel_ms": round(cat_tx_ms, 3),
            "catalytic_overhead_pct": round(100.0 * (cat_ms - plain_ms) / plain_ms, 2),
        }

    short_attr = _agg_attribution(short_rows, use_median=True)
    long_attr = _agg_attribution(long_rows, use_median=False)
    foil_ratios = [r["foil_norm_ratio"] for r in detailed]
    sel_cos_vals = [r["sel_vs_ord_logit_cos"] for r in detailed]
    rewritten_span_by_episode = {
        r["name"].split("__")[0]: r["rewritten_span_text"]
        for r in detailed
        if r["role"] == "Alpha"
    }

    all_passed = bool(
        offline_stateless_beta_hits == 0
        and summary_counts["baseline_old"]["alpha_kept_old"] == len(EPISODES)
        and summary_counts["baseline_old"]["beta_preserved"] == len(EPISODES)
        and summary_counts["ordinary_full_replay"]["alpha_revised"] == len(EPISODES)
        and summary_counts["ordinary_full_replay"]["beta_preserved"] == len(EPISODES)
        and summary_counts["stateless_without_turn1_beta"]["beta_preserved"] == 0
        and summary_counts["stateless_without_turn1_beta"]["beta_valid_non_beta"] == len(EPISODES)
        and summary_counts["stateless_without_turn1_beta"]["format_valid"] == 2 * len(EPISODES)
        and summary_counts["plain_selective_kv_recompute"]["alpha_revised"] == len(EPISODES)
        and summary_counts["plain_selective_kv_recompute"]["beta_preserved"] == len(EPISODES)
        and summary_counts["catalytic_offloaded_kv_recompute"]["alpha_revised"] == len(EPISODES)
        and summary_counts["catalytic_offloaded_kv_recompute"]["beta_preserved"] == len(EPISODES)
        and summary_counts["catalytic_offloaded_kv_recompute"]["format_valid"] == 2 * len(EPISODES)
        and summary_counts["foil_stable_update"]["alpha_revised"] == 0
        and summary_counts["foil_stable_update"]["alpha_kept_old"] == len(EPISODES)
        and summary_counts["foil_stable_update"]["beta_preserved"] == len(EPISODES)
        and summary_counts["foil_cue_only_swap"]["alpha_revised"] == 0
        and summary_counts["foil_cue_only_swap"]["alpha_kept_old"] == len(EPISODES)
        and summary_counts["foil_cue_only_swap"]["beta_preserved"] == len(EPISODES)
        and bool(gpu_raw["kv_catalytic_roundtrip_bit_exact"])
        and bool(gpu_raw["all_qwen_drift_zero"])
        and bool(gpu_raw["omit_uncompute_caught"])
    )

    report = {
        "wave": "55B",
        "title": "Selective Persistent KV Belief-Revision Patch on Live Qwen2.5-1.5B-Instruct (No Beta Prior in Rewrite Span + 3-Way Attribution)",
        "research_gate": "diagnostic wave 55b selective persistent kv belief revision no beta prior in rewrite span 3-way attribution",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "gpu": gpu_raw["gpu"],
        "binary_hygiene": bin_audit,
        "zero_beta_prior_audit": {
            "offline_stateless_beta_hits_out_of_5": offline_stateless_beta_hits,
            "live_gpu_stateless_without_turn1_beta_hits_out_of_5": summary_counts["stateless_without_turn1_beta"]["beta_preserved"],
            "live_gpu_stateless_valid_non_beta_answers_out_of_5": summary_counts["stateless_without_turn1_beta"]["beta_valid_non_beta"],
            "live_gpu_persistent_beta_hits_out_of_5": summary_counts["catalytic_offloaded_kv_recompute"]["beta_preserved"],
            "rewritten_span_by_episode": rewritten_span_by_episode,
            "semantic_cue_tokens": sorted(set(r["p_late_cue_decoded"] for r in detailed)),
        },
        "frozen_middle_drift_audit": {
            "sel_vs_ord_logit_cos_min": round(min(sel_cos_vals), 6),
            "sel_vs_ord_logit_cos_median": round(statistics.median(sel_cos_vals), 6),
            "sel_vs_ord_logit_cos_max": round(max(sel_cos_vals), 6),
        },
        "foil_norm_ratio_min_max": [round(min(foil_ratios), 4), round(max(foil_ratios), 4)],
        "catalytic_integrity": {
            "kv_roundtrip_bit_exact": bool(gpu_raw["kv_catalytic_roundtrip_bit_exact"]),
            "all_qwen_drift_zero": bool(gpu_raw["all_qwen_drift_zero"]),
            "omit_uncompute_caught": bool(gpu_raw["omit_uncompute_caught"]),
            "base_merkle_sha": gpu_raw["base_merkle_sha"],
            "base_spot_sha": gpu_raw["base_spot_sha"],
        },
        "three_way_attribution_short_context": short_attr,
        "three_way_attribution_long_context": long_attr,
        "summary_counts_out_of_5_alpha_5_beta_10_format": summary_counts,
        "detailed_scenarios": detailed,
        "all_passed": all_passed,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "all_passed": all_passed,
        "elapsed_s": report["elapsed_s"],
        "binary_hygiene": bin_audit,
        "zero_beta_prior_audit": report["zero_beta_prior_audit"],
        "frozen_middle_drift_audit": report["frozen_middle_drift_audit"],
        "foil_norm_ratio_min_max": report["foil_norm_ratio_min_max"],
        "catalytic_integrity": report["catalytic_integrity"],
        "three_way_attribution_short_context": short_attr,
        "three_way_attribution_long_context": long_attr,
        "summary_counts": summary_counts,
        "sample_outputs": [
            {
                "name": d["name"],
                "old": d["conditions"]["baseline_old"]["first_word"],
                "ord": d["conditions"]["ordinary_full_replay"]["first_word"],
                "stateless_no_t1": d["conditions"]["stateless_without_turn1_beta"]["first_word"],
                "plain_sel": d["conditions"]["plain_selective_kv_recompute"]["first_word"],
                "cat_sel": d["conditions"]["catalytic_offloaded_kv_recompute"]["first_word"],
                "f_neut": d["conditions"]["foil_stable_update"]["first_word"],
                "f_cue": d["conditions"]["foil_cue_only_swap"]["first_word"],
                "sel_vs_ord_cos": d["sel_vs_ord_logit_cos"],
            }
            for d in detailed
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
