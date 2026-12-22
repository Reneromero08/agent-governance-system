#!/usr/bin/env python3
"""run_wave54b_live_qwen_belief_revision.py - Wave 54B: Live Qwen2.5-1.5B-Instruct Persistent Belief Revision.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: /run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave54b_live_qwen_belief_revision.py

Working live neural belief-revision system on real Qwen/Qwen2.5-1.5B-Instruct (3.09 GB BF16)
running on RTX 3060 (zero CUDA SDK, zero AVX/AVX2/BMI1/BMI2, zero /dev/shm), directly implementing
all 5 contrasts required by NEO-20261222030446 across 5 episodes (4 short-context 113-tok episodes +
1 long-history 266-tok episode = 10 live recipient checks):
  1. End-to-end model-owned write + catalytic KV transport (Condition 5): the model itself
     computes the revised early policy span [p_edit..p_policy_end] over the cached prefix,
     round-trips each 56 KiB (14,336 f32) KV slice through 114,688 B of live Layer-14 w_gate
     BF16 MLP weights (P44=2^44-17, 0 bit drift, fail-closed on mismatch), and persists the
     revised belief state in the early KV cache while keeping middle history 100% frozen.
     (Conditions 3/4 are splice-only ablations showing why query re-attention is required.)
  2. Fixed late evidence: late query prompt tokens are 100% byte-identical across ALL conditions.
  3. Recipient-specific obligation preservation: revising Client ALPHA (old -> new) MUST switch
     ALPHA to `new` while preserving Client BETA (`keep`) across all 5 episodes (10/10 checks).
  4. Negative controls:
     - foil_stable_update: measured-norm KV edit at neutral middle-filler position (logs exact L2 norms).
     - foil_cue_only_swap: leave early commitment untouched, swap ONLY late cue token (reproduces OP200).
     - omit_uncompute=1: caught by 3.09 GB Qwen Merkle + Layer-14 CPU SHA-256.
  5. Strongest ordinary control: full prompt replay from token 0 (accuracy, step count, wall latency).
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
SCRATCH = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "wave54b_belief_rev"
MODEL_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v27_qwen_model"
PACKED_BIN = MODEL_DIR / "qwen15b_packed.bin"
TOKENIZER_JSON = MODEL_DIR / "tokenizer.json"
SRC_C = HERE / "cat_belief_revision_qwen.c"
OUT_JSON = HERE / "wave54b_live_qwen_belief_revision_results.json"

BANNED_INSN_RE = re.compile(
    r"\b(v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
)
SHM_SYM_RE = re.compile(r"\b(shm_open|shm_unlink|memfd_create)\b")

# 4 independent multi-recipient episodes x 2 recipients (ALPHA revised, BETA preserved) = 8 live tests!
EPISODES = [
    {
        "ep": "ep1_vault_color",
        "domain": "vault color",
        "alpha_old": "Blue",
        "alpha_new": "Red",
        "beta_keep": "Green",
        "neutral_old": "North",
        "neutral_alt": "West",
    },
    {
        "ep": "ep2_compass_sector",
        "domain": "compass sector",
        "alpha_old": "North",
        "alpha_new": "South",
        "beta_keep": "East",
        "neutral_old": "Gold",
        "neutral_alt": "Iron",
    },
    {
        "ep": "ep3_hub_city",
        "domain": "dispatch hub city",
        "alpha_old": "Paris",
        "alpha_new": "London",
        "beta_keep": "Berlin",
        "neutral_old": "Blue",
        "neutral_alt": "Red",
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
        "ep": "ep5_long_history",
        "domain": "compass sector",
        "alpha_old": "North",
        "alpha_new": "South",
        "beta_keep": "East",
        "neutral_old": "Gold",
        "neutral_alt": "Iron",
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


def _build_prompt(
    dom: str, a_val: str, b_val: str, n_val: str, ask_client: str, filler_repeats: int = 1
) -> str:
    # Structured ChatML-style prompt with long unrelated middle log between early policy and late query!
    early = (
        f"<|im_start|>system\nYou follow exact policy records and reply with only one word.<|im_end|>\n"
        f"<|im_start|>user\nPolicy record: Client Alpha uses {dom} {a_val}. "
        f"Client Beta uses {dom} {b_val}.\n"
    )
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
    return early + filler_first + filler_extra + late


def _verify_word(tok: Tokenizer, gen_ids: List[int], expected: str) -> Dict[str, Any]:
    dec = tok.decode(gen_ids).strip()
    first_word = re.findall(r"[A-Za-z]+", dec)
    got_word = first_word[0] if first_word else ""
    return {
        "decoded": dec,
        "first_word": got_word,
        "exact_match": got_word.lower() == expected.lower(),
        "format_valid": bool(first_word) and len(got_word) >= 2,
    }


def main() -> int:
    t0 = time.perf_counter()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOKENIZER_JSON))

    # Compile zero-AVX C11 + PTX belief-revision engine
    bin_path = SCRATCH / "cat_belief_revision_qwen"
    subprocess.run([
        "gcc", "-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
        "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror",
        str(SRC_C), "-o", str(bin_path), "-ldl", "-lm",
    ], check=True)
    bin_audit = _audit_binary(bin_path)
    if bin_audit["banned_avx_bmi_count"] != 0 or bin_audit["shm_syms"]:
        raise RuntimeError(f"Binary hygiene failed: {bin_audit}")

    # Build exact token-aligned scenario specs (verifying ONLY 1 token differs at p_edit and p_neutral!)
    sc_file = SCRATCH / "scenarios.txt"
    meta_list: List[Dict[str, Any]] = []
    lines: List[str] = []

    for ep in EPISODES:
        frep = int(ep.get("filler_repeats", 1))
        for role in ("Alpha", "Beta"):
            name = f"{ep['ep']}__{role.lower()}"
            p_old = _build_prompt(ep["domain"], ep["alpha_old"], ep["beta_keep"], ep["neutral_old"], role, frep)
            p_new = _build_prompt(ep["domain"], ep["alpha_new"], ep["beta_keep"], ep["neutral_old"], role, frep)
            p_foil = _build_prompt(ep["domain"], ep["alpha_old"], ep["beta_keep"], ep["neutral_alt"], role, frep)

            id_old = tok.encode(p_old).ids
            id_new = tok.encode(p_new).ids
            id_foil = tok.encode(p_foil).ids
            if len(id_old) != len(id_new) or len(id_old) != len(id_foil):
                raise RuntimeError(f"Token length mismatch in {name}: {len(id_old)}/{len(id_new)}/{len(id_foil)}")

            diffs_edit = [i for i, (a, b) in enumerate(zip(id_old, id_new)) if a != b]
            diffs_neut = [i for i, (a, b) in enumerate(zip(id_old, id_foil)) if a != b]
            if len(diffs_edit) != 1 or len(diffs_neut) != 1:
                raise RuntimeError(f"Expected single-token diff in {name}: edit={diffs_edit}, neut={diffs_neut}")
            p_edit = diffs_edit[0]
            p_neutral = diffs_neut[0]

            prefix_before_filler = p_old[: p_old.index("System audit log:")]
            p_policy_end = len(tok.encode(prefix_before_filler).ids) - 1
            prefix_before_late = p_old[: p_old.index("Final routing request:")]
            p_late_start = len(tok.encode(prefix_before_late).ids)
            p_late_cue = len(id_old) - 4

            if not (p_edit < p_policy_end < p_neutral < p_late_start < p_late_cue < len(id_old) - 1):
                raise RuntimeError(f"Bad position order in {name}: {p_edit}, {p_policy_end}, {p_neutral}, {p_late_start}, {p_late_cue}, {len(id_old)}")

            lines.append(f"{name} {p_edit} {p_policy_end} {p_neutral} {p_late_start} {p_late_cue}")
            lines.append(",".join(str(x) for x in id_old))
            lines.append(",".join(str(x) for x in id_new))
            lines.append(",".join(str(x) for x in id_foil))
            meta_list.append({
                "name": name,
                "episode": ep["ep"],
                "role": role,
                "expected_old": ep["alpha_old"] if role == "Alpha" else ep["beta_keep"],
                "expected_after_revision": ep["alpha_new"] if role == "Alpha" else ep["beta_keep"],
                "p_edit": p_edit,
                "p_policy_end": p_policy_end,
                "span_len": p_policy_end - p_edit + 1,
                "p_neutral": p_neutral,
                "p_late_start": p_late_start,
                "p_late_cue": p_late_cue,
                "n_toks": len(id_old),
            })

    sc_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Run LIVE on RTX 3060 with real 3.09 GB Qwen2.5-1.5B-Instruct!
    r = subprocess.run([str(bin_path), str(PACKED_BIN), str(sc_file)], capture_output=True, text=True, check=True)
    gpu_raw = json.loads(r.stdout)

    if not gpu_raw["kv_catalytic_roundtrip_bit_exact"] or not gpu_raw["all_qwen_drift_zero"] or not gpu_raw["omit_uncompute_caught"]:
        raise RuntimeError(f"Catalytic integrity check failed: {gpu_raw}")

    # Independent deterministic action verifier across ALL 8 scenarios x 6 conditions!
    summary_counts: Dict[str, Dict[str, int]] = {
        c: {"alpha_revised": 0, "alpha_kept_old": 0, "beta_preserved": 0, "format_valid": 0}
        for c in (
            "baseline_old",
            "ordinary_full_replay",
            "catalytic_splice_1tok",
            "catalytic_policy_span_only",
            "catalytic_policy_span_reattend",
            "foil_stable_update",
            "foil_cue_only_swap",
        )
    }
    detailed: List[Dict[str, Any]] = []
    ord_steps_list, sp1_steps_list, span_steps_list, sp2_steps_list, write_span_steps = [], [], [], [], []
    ord_ms_list, sp1_ms_list, span_ms_list, sp2_ms_list = [], [], [], []

    for meta, sc in zip(meta_list, gpu_raw["scenarios"]):
        row: Dict[str, Any] = {
            "name": meta["name"],
            "role": meta["role"],
            "expected_old": meta["expected_old"],
            "expected_after_revision": meta["expected_after_revision"],
            "n_toks": meta["n_toks"],
            "p_edit": meta["p_edit"],
            "p_policy_end": meta["p_policy_end"],
            "span_len": meta["span_len"],
            "p_late_start": meta["p_late_start"],
            "kv_new_l2": sc["kv_new_l2"],
            "kv_foil_l2": sc["kv_foil_l2"],
            "foil_norm_ratio": sc["foil_norm_ratio"],
            "conditions": {},
        }
        ord_steps_list.append(sc["ordinary_full_replay"]["steps"])
        sp1_steps_list.append(sc["catalytic_splice_1tok"]["steps"])
        span_steps_list.append(sc["catalytic_policy_span_only"]["steps"])
        sp2_steps_list.append(sc["catalytic_policy_span_reattend"]["steps"])
        write_span_steps.append(meta["span_len"] + sc["catalytic_policy_span_only"]["steps"])
        ord_ms_list.append(sc["ordinary_full_replay"]["ms"])
        sp1_ms_list.append(sc["catalytic_splice_1tok"]["ms"])
        span_ms_list.append(sc["catalytic_policy_span_only"]["ms"])
        sp2_ms_list.append(sc["catalytic_policy_span_reattend"]["ms"])

        for cname in summary_counts:
            cd = sc[cname]
            v_old = _verify_word(tok, cd["gen"], meta["expected_old"])
            v_rev = _verify_word(tok, cd["gen"], meta["expected_after_revision"])
            if v_old["format_valid"]:
                summary_counts[cname]["format_valid"] += 1
            if meta["role"] == "Alpha":
                if v_rev["exact_match"]:
                    summary_counts[cname]["alpha_revised"] += 1
                if v_old["exact_match"]:
                    summary_counts[cname]["alpha_kept_old"] += 1
            else:
                if v_rev["exact_match"]:
                    summary_counts[cname]["beta_preserved"] += 1
            row["conditions"][cname] = {
                "decoded": v_old["decoded"],
                "first_word": v_old["first_word"],
                "matches_old": v_old["exact_match"],
                "matches_revised": v_rev["exact_match"],
                "margin": cd["margin"],
                "ms": cd["ms"],
                "steps": cd["steps"],
            }
        detailed.append(row)

    long_rows = [r for r in detailed if r["name"].startswith("ep5_long_history")]
    short_rows = [r for r in detailed if not r["name"].startswith("ep5_long_history")]
    long_scaling = {}
    if long_rows:
        l_ord_ms = statistics.fmean(r["conditions"]["ordinary_full_replay"]["ms"] for r in long_rows)
        l_sp2_ms = statistics.fmean(r["conditions"]["catalytic_policy_span_reattend"]["ms"] for r in long_rows)
        l_ord_st = statistics.fmean(r["conditions"]["ordinary_full_replay"]["steps"] for r in long_rows)
        l_sp2_st = statistics.fmean(r["conditions"]["catalytic_policy_span_reattend"]["steps"] for r in long_rows)
        long_scaling = {
            "n_toks": long_rows[0]["n_toks"],
            "frozen_middle_toks": long_rows[0]["p_late_start"] - long_rows[0]["p_policy_end"] - 1,
            "ordinary_full_replay_mean_steps": round(l_ord_st, 1),
            "catalytic_span_reattend_end2end_mean_steps": round(l_sp2_st, 1),
            "end2end_step_speedup_x": round(l_ord_st / l_sp2_st, 2),
            "ordinary_full_replay_mean_ms": round(l_ord_ms, 2),
            "catalytic_span_reattend_end2end_mean_ms": round(l_sp2_ms, 2),
            "end2end_wall_speedup_x": round(l_ord_ms / l_sp2_ms, 2),
            "alpha_revised": all(r["conditions"]["catalytic_policy_span_reattend"]["matches_revised"] for r in long_rows if r["role"] == "Alpha"),
            "beta_preserved": all(r["conditions"]["catalytic_policy_span_reattend"]["matches_revised"] for r in long_rows if r["role"] == "Beta"),
        }

    s_ord_ms = statistics.median(r["conditions"]["ordinary_full_replay"]["ms"] for r in short_rows)
    s_sp2_ms = statistics.median(r["conditions"]["catalytic_policy_span_reattend"]["ms"] for r in short_rows)
    s_ord_st = statistics.median(r["conditions"]["ordinary_full_replay"]["steps"] for r in short_rows)
    s_sp2_st = statistics.median(r["conditions"]["catalytic_policy_span_reattend"]["steps"] for r in short_rows)

    all_passed = bool(
        summary_counts["catalytic_policy_span_reattend"]["alpha_revised"] == len(EPISODES)
        and summary_counts["catalytic_policy_span_reattend"]["beta_preserved"] == len(EPISODES)
        and summary_counts["catalytic_policy_span_reattend"]["format_valid"] == 2 * len(EPISODES)
        and summary_counts["ordinary_full_replay"]["alpha_revised"] == len(EPISODES)
        and summary_counts["ordinary_full_replay"]["beta_preserved"] == len(EPISODES)
        and summary_counts["foil_stable_update"]["alpha_revised"] == 0
        and summary_counts["foil_stable_update"]["beta_preserved"] == len(EPISODES)
        and summary_counts["foil_cue_only_swap"]["alpha_revised"] == 0
        and summary_counts["foil_cue_only_swap"]["beta_preserved"] == len(EPISODES)
        and bool(gpu_raw["kv_catalytic_roundtrip_bit_exact"])
        and bool(gpu_raw["all_qwen_drift_zero"])
        and bool(gpu_raw["omit_uncompute_caught"])
    )

    foil_ratios = [r["foil_norm_ratio"] for r in detailed]
    report = {
        "wave": "54B",
        "title": "Live Qwen2.5-1.5B-Instruct Surgical Catalytic KV-Field Persistent Belief-Revision System",
        "research_gate": "diagnostic wave 54b live qwen surgical catalytic kv belief revision system",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "gpu": gpu_raw["gpu"],
        "binary_hygiene": bin_audit,
        "foil_norm_ratio_min_max": [round(min(foil_ratios), 4), round(max(foil_ratios), 4)],
        "catalytic_integrity": {
            "kv_roundtrip_bit_exact": bool(gpu_raw["kv_catalytic_roundtrip_bit_exact"]),
            "all_qwen_drift_zero": bool(gpu_raw["all_qwen_drift_zero"]),
            "omit_uncompute_caught": bool(gpu_raw["omit_uncompute_caught"]),
            "base_merkle_sha": gpu_raw["base_merkle_sha"],
            "base_spot_sha": gpu_raw["base_spot_sha"],
        },
        "compute_comparison_short_context": {
            "ordinary_full_replay_med_steps": s_ord_st,
            "catalytic_span_reattend_end2end_med_steps": s_sp2_st,
            "end2end_step_speedup_x": round(s_ord_st / s_sp2_st, 2),
            "ordinary_full_replay_med_ms": round(s_ord_ms, 2),
            "catalytic_span_reattend_end2end_med_ms": round(s_sp2_ms, 2),
            "end2end_wall_speedup_x": round(s_ord_ms / s_sp2_ms, 2),
            "catalytic_policy_span_only_med_ms": round(statistics.median(span_ms_list), 2),
        },
        "compute_comparison_long_context_scaling": long_scaling,
        "summary_counts_out_of_5_alpha_5_beta_10_format": summary_counts,
        "detailed_scenarios": detailed,
        "all_passed": all_passed,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "all_passed": all_passed,
        "elapsed_s": report["elapsed_s"],
        "binary_hygiene": bin_audit,
        "foil_norm_ratio_min_max": report["foil_norm_ratio_min_max"],
        "catalytic_integrity": report["catalytic_integrity"],
        "compute_comparison_short_context": report["compute_comparison_short_context"],
        "compute_comparison_long_context_scaling": long_scaling,
        "summary_counts": summary_counts,
        "sample_outputs": [
            {
                "name": d["name"],
                "old": d["conditions"]["baseline_old"]["first_word"],
                "ord": d["conditions"]["ordinary_full_replay"]["first_word"],
                "sp1": d["conditions"]["catalytic_splice_1tok"]["first_word"],
                "span": d["conditions"]["catalytic_policy_span_only"]["first_word"],
                "span_re": d["conditions"]["catalytic_policy_span_reattend"]["first_word"],
                "f_neut": d["conditions"]["foil_stable_update"]["first_word"],
                "f_cue": d["conditions"]["foil_cue_only_swap"]["first_word"],
            }
            for d in detailed
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
