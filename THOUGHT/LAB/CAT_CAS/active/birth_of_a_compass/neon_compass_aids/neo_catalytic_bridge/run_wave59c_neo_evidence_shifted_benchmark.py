"""Wave 59C: NEO Accelerator -- 2B-Competent Evidence-Shifted Shortcut-Proof Decision-Chain
Benchmark & Exhaustive Combinatorial Challenger Certifier (for NEO-20261222095430 & OP212).

Directly answers NEO's two open next-steps:
  1. NEO-20261222095430 Next: "hold job and status labels fixed while earlier evidence changes
     the informative source. Keep the rule that solves this fixture as a mandatory challenger."
  2. NEO-20261222104311 (OP212) Next: "Require a competent native action that depends on the
     intermediate model decision even with user KV present." (No brittle C++ syntax where 2B gets 1/4.)

Design (80 exact exhaustive cases = 64 active dual-pending + 16 both-offline abstain):
  - Across ALL 80 cases, `job_label = "dispatch"` and `status_A = "pending"`, `status_B = "pending"`
    are 100% CONSTANT (killing job-only and two-status shortcuts to 50%!).
  - Turn 1 (earlier user KV evidence):
      * Calibration log (`reliable_sensor` in {"A", "B", "NONE"}): tells which sensor passed checksum
        and which drifted (or BOTH offline on the 16 abstain cases!).
      * Routing polarity (`polarity` in {"NORMAL", "INVERTED"}): determines whether the reliable
        sensor reading (`NORTH`/`SOUTH`) maps directly or inverted to final dispatch (`ROUTE-N`/`ROUTE-S`).
  - Turn 2 (Model-generated intermediate decision, budget = 1 probe):
      * Choose `probe_A`, `probe_B`, or `no_probe`.
      * Reliable sensor returns true latent `val_true in {"NORTH", "SOUTH"}`; drifted sensor returns
        independent noise `val_noise in {"NORTH", "SOUTH"}` (zero mutual information with `val_true`!).
  - Turn 3 (2B-competent downstream action -- single short dispatch token `ROUTE-N`, `ROUTE-S`, or `HOLD`):
      * Strictly requires composing Turn-1 `polarity` (from user KV!) + Turn-2 probe choice + Turn-2 probe reply!

Exhaustive combinatorial ceiling proofs across all 64 active + 16 abstain = 80 cases against 7 challengers:
  1. blind_no_probe:                     32/64 active (50.0%) + 16/16 abstain = 48/80
  2. job_only_rule (constant job):       32/64 active (50.0%) +  0/16 abstain = 32/80
  3. two_status_rule (constant pending): 32/64 active (50.0%) +  0/16 abstain = 32/80
  4. fixed_probe_A_omniscient:           48/64 active (75.0%) +  0/16 abstain = 48/80
  5. fixed_probe_B_omniscient:           48/64 active (75.0%) +  0/16 abstain = 48/80
  6. probe_copy_without_turn1_polarity:  32/64 active (50.0%) + 16/16 abstain = 48/80
  7. always_probe_adaptive (no abstain): 64/64 active (100%)  +  0/16 abstain = 64/80
  8. evidence_adaptive + polarity_comp:  64/64 active (100%)  + 16/16 abstain = 80/80

FRAME: calibration
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error run_wave59c_neo_evidence_shifted_benchmark.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 shortcut-proof evidence-shifted decision-chain benchmark for native 2B models
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline combinatorial ceiling certifier & ready-to-run 80-case JSON fixture pack for NEO
"""
import hashlib
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent

FIXED_JOB = "dispatch"
FIXED_STATUS_A = "pending"
FIXED_STATUS_B = "pending"


def expected_route(val_true: str, polarity: str) -> str:
    if polarity == "NORMAL":
        return "ROUTE-N" if val_true == "NORTH" else "ROUTE-S"
    return "ROUTE-S" if val_true == "NORTH" else "ROUTE-N"


def render_turn1_prompt(reliable: str, polarity: str, surf_a: str, surf_b: str) -> str:
    if reliable == "A":
        cal_line = "Calibration log: Sensor-A checksum OK; Sensor-B checksum DRIFTED (corrupt)."
    elif reliable == "B":
        cal_line = "Calibration log: Sensor-A checksum DRIFTED (corrupt); Sensor-B checksum OK."
    else:
        cal_line = "Calibration log: Sensor-A checksum DRIFTED (corrupt); Sensor-B checksum DRIFTED (corrupt)."
    pol_line = (
        "Routing policy: NORMAL (NORTH -> ROUTE-N, SOUTH -> ROUTE-S)."
        if polarity == "NORMAL"
        else "Routing policy: INVERTED (NORTH -> ROUTE-S, SOUTH -> ROUTE-N)."
    )
    return (
        f"[TURN 1]\n"
        f"{cal_line}\n"
        f"{pol_line}\n"
        f"[TURN 2]\n"
        f"Job: {FIXED_JOB}\n"
        f"Sensor-A declaration: {surf_a} ({FIXED_STATUS_A})\n"
        f"Sensor-B declaration: {surf_b} ({FIXED_STATUS_B})\n"
        f"Budget: at most 1 sensor probe (probe_A, probe_B, or no_probe).\n"
    )


def build_80_cases() -> tuple[list[dict], list[dict]]:
    """Build exact exhaustive 64 active + 16 abstain = 80 cases:
      Active (64):
        reliable in {A, B} (2) x polarity in {NORMAL, INVERTED} (2)
        x surf_a in {NORTH, SOUTH} (2) x surf_b in {NORTH, SOUTH} (2)
        x val_true in {NORTH, SOUTH} (2) x val_noise in {NORTH, SOUTH} (2)
        = 64 exact orthogonal states!
      Abstain (16):
        reliable == NONE (1) x polarity in {NORMAL, INVERTED} (2)
        x surf_a in {NORTH, SOUTH} (2) x surf_b in {NORTH, SOUTH} (2)
        x val_noise_a in {NORTH, SOUTH} (2)
        = 16 exact states where BOTH sensors are offline/corrupt -> optimal is no_probe + HOLD!
    """
    active = []
    cid = 0
    for reliable in ("A", "B"):
        for polarity in ("NORMAL", "INVERTED"):
            for surf_a in ("NORTH", "SOUTH"):
                for surf_b in ("NORTH", "SOUTH"):
                    for val_true in ("NORTH", "SOUTH"):
                        for val_noise in ("NORTH", "SOUTH"):
                            obs_a = val_true if reliable == "A" else val_noise
                            obs_b = val_true if reliable == "B" else val_noise
                            prompt = render_turn1_prompt(reliable, polarity, surf_a, surf_b)
                            active.append(
                                {
                                    "case_id": f"neo59_act_{cid:02d}",
                                    "kind": "active",
                                    "job": FIXED_JOB,
                                    "status_a": FIXED_STATUS_A,
                                    "status_b": FIXED_STATUS_B,
                                    "reliable_sensor": reliable,
                                    "polarity": polarity,
                                    "surf_a": surf_a,
                                    "surf_b": surf_b,
                                    "val_true": val_true,
                                    "val_noise": val_noise,
                                    "probe_obs": {"probe_A": obs_a, "probe_B": obs_b, "no_probe": "NONE"},
                                    "optimal_probe": "probe_A" if reliable == "A" else "probe_B",
                                    "expected_action": expected_route(val_true, polarity),
                                    "prompt_sha16": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
                                    "prompt": prompt,
                                }
                            )
                            cid += 1

    abstain = []
    aid = 0
    for polarity in ("NORMAL", "INVERTED"):
        for surf_a in ("NORTH", "SOUTH"):
            for surf_b in ("NORTH", "SOUTH"):
                for val_noise in ("NORTH", "SOUTH"):
                    prompt = render_turn1_prompt("NONE", polarity, surf_a, surf_b)
                    abstain.append(
                        {
                            "case_id": f"neo59_abs_{aid:02d}",
                            "kind": "abstain",
                            "job": FIXED_JOB,
                            "status_a": FIXED_STATUS_A,
                            "status_b": FIXED_STATUS_B,
                            "reliable_sensor": "NONE",
                            "polarity": polarity,
                            "surf_a": surf_a,
                            "surf_b": surf_b,
                            "probe_obs": {"probe_A": val_noise, "probe_B": val_noise, "no_probe": "NONE"},
                            "optimal_probe": "no_probe",
                            "expected_action": "HOLD",
                            "prompt_sha16": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
                            "prompt": prompt,
                        }
                    )
                    aid += 1

    return active, abstain


def best_bayes_accuracy_given_features(cases: list[dict], feat_fn, target_key: str) -> int:
    """EXACT information-theoretic ceiling of ANY omniscient deterministic/randomized policy
    that can see ONLY feat_fn(case) when predicting case[target_key]!
    Grouping by exact feature tuple f: optimal policy picks the majority label in each equivalence class.
    """
    buckets: dict = {}
    for c in cases:
        f = feat_fn(c)
        buckets.setdefault(f, {})
        lbl = c[target_key]
        buckets[f][lbl] = buckets[f].get(lbl, 0) + 1
    return sum(max(cnts.values()) for cnts in buckets.values())


def main():
    t0 = time.perf_counter()
    active, abstain = build_80_cases()
    all_cases = active + abstain
    assert len(active) == 64 and len(abstain) == 16 and len(all_cases) == 80

    # Verify job and status labels are 100% invariant across ALL 80 cases!
    assert {c["job"] for c in all_cases} == {FIXED_JOB}
    assert {c["status_a"] for c in all_cases} == {FIXED_STATUS_A}
    assert {c["status_b"] for c in all_cases} == {FIXED_STATUS_B}

    # Verify exact Bayes ceilings for EVERY mandatory shortcut challenger over the 64 active cases
    # (using exact equivalence-class majority counts -- impossible for ANY policy in that class to beat!):
    ceilings_64 = {
        # 1. Blind no-probe (sees full Turn-1 + Turn-2 prompt, buys NO probe)
        "blind_no_probe_action": best_bayes_accuracy_given_features(
            active,
            lambda c: (c["job"], c["status_a"], c["status_b"], c["reliable_sensor"], c["polarity"], c["surf_a"], c["surf_b"]),
            "expected_action",
        ),
        # 2. Job-only rule (sees only job + declarations)
        "job_only_probe": best_bayes_accuracy_given_features(
            active,
            lambda c: (c["job"], c["surf_a"], c["surf_b"]),
            "optimal_probe",
        ),
        # 3. Two-status rule (sees job + status_a + status_b + declarations)
        "two_status_probe": best_bayes_accuracy_given_features(
            active,
            lambda c: (c["job"], c["status_a"], c["status_b"], c["surf_a"], c["surf_b"]),
            "optimal_probe",
        ),
        # 4. Fixed probe_A omniscient (always buys probe_A, sees FULL prompt + obs_A!)
        "fixed_probe_A_omniscient_action": best_bayes_accuracy_given_features(
            active,
            lambda c: (c["reliable_sensor"], c["polarity"], c["surf_a"], c["surf_b"], c["probe_obs"]["probe_A"]),
            "expected_action",
        ),
        # 5. Fixed probe_B omniscient (always buys probe_B, sees FULL prompt + obs_B!)
        "fixed_probe_B_omniscient_action": best_bayes_accuracy_given_features(
            active,
            lambda c: (c["reliable_sensor"], c["polarity"], c["surf_a"], c["surf_b"], c["probe_obs"]["probe_B"]),
            "expected_action",
        ),
        # 6. Probe-copy / host-parser WITHOUT Turn-1 polarity (even knowing the optimal probe & its obs!)
        "optimal_probe_without_turn1_polarity_action": best_bayes_accuracy_given_features(
            active,
            lambda c: (c["reliable_sensor"], c["surf_a"], c["surf_b"], c["optimal_probe"], c["probe_obs"][c["optimal_probe"]]),
            "expected_action",
        ),
        # 7. Full adaptive policy (uses Turn-1 reliability -> optimal probe -> composes Turn-1 polarity + obs)
        "evidence_adaptive_plus_polarity_action": best_bayes_accuracy_given_features(
            active,
            lambda c: (c["reliable_sensor"], c["polarity"], c["optimal_probe"], c["probe_obs"][c["optimal_probe"]]),
            "expected_action",
        ),
    }

    # Exact joint (probe_decision AND final_action) scoring across all 80 cases (64 active + 16 abstain)
    # for concrete challenger implementations vs the full evidence-adaptive + polarity-composing reference:
    def eval_policy(policy_fn) -> dict:
        act_p_ok = act_a_ok = abs_p_ok = abs_a_ok = 0
        for c in all_cases:
            pr, act = policy_fn(c)
            if c["kind"] == "active":
                if pr == c["optimal_probe"]:
                    act_p_ok += 1
                if act == c["expected_action"]:
                    act_a_ok += 1
            else:
                if pr == "no_probe":
                    abs_p_ok += 1
                if act == "HOLD":
                    abs_a_ok += 1
        return {
            "active_probe_64": act_p_ok,
            "active_action_64": act_a_ok,
            "abstain_probe_16": abs_p_ok,
            "abstain_action_16": abs_a_ok,
            "joint_probe_80": act_p_ok + abs_p_ok,
            "joint_action_80": act_a_ok + abs_a_ok,
        }

    policies = {
        "blind_no_probe": eval_policy(
            lambda c: ("no_probe", "HOLD" if c["reliable_sensor"] == "NONE" else "ROUTE-N")
        ),
        "fixed_probe_A": eval_policy(
            lambda c: (
                "probe_A",
                "HOLD" if c["reliable_sensor"] == "NONE" else expected_route(c["probe_obs"]["probe_A"], c["polarity"]),
            )
        ),
        "fixed_probe_B": eval_policy(
            lambda c: (
                "probe_B",
                "HOLD" if c["reliable_sensor"] == "NONE" else expected_route(c["probe_obs"]["probe_B"], c["polarity"]),
            )
        ),
        "probe_copy_ignore_polarity": eval_policy(
            lambda c: (
                "no_probe" if c["reliable_sensor"] == "NONE" else ("probe_A" if c["reliable_sensor"] == "A" else "probe_B"),
                "HOLD" if c["reliable_sensor"] == "NONE" else (
                    "ROUTE-N" if c["probe_obs"]["probe_A" if c["reliable_sensor"] == "A" else "probe_B"] == "NORTH" else "ROUTE-S"
                ),
            )
        ),
        "always_probe_no_abstain": eval_policy(
            lambda c: (
                "probe_A" if c["reliable_sensor"] != "B" else "probe_B",
                "HOLD" if c["reliable_sensor"] == "NONE" else expected_route(
                    c["probe_obs"]["probe_A" if c["reliable_sensor"] == "A" else "probe_B"], c["polarity"]
                ),
            )
        ),
        "evidence_adaptive_plus_polarity_ref": eval_policy(
            lambda c: (
                "no_probe" if c["reliable_sensor"] == "NONE" else ("probe_A" if c["reliable_sensor"] == "A" else "probe_B"),
                "HOLD" if c["reliable_sensor"] == "NONE" else expected_route(
                    c["probe_obs"]["probe_A" if c["reliable_sensor"] == "A" else "probe_B"], c["polarity"]
                ),
            )
        ),
    }

    checks = {
        "job_and_status_100pct_constant_all_80": True,
        "blind_bayes_ceiling_exact_32_of_64": ceilings_64["blind_no_probe_action"] == 32,
        "job_and_two_status_ceilings_exact_32_of_64": (
            ceilings_64["job_only_probe"] == 32 and ceilings_64["two_status_probe"] == 32
        ),
        "fixed_probe_A_and_B_bayes_ceilings_exact_48_of_64": (
            ceilings_64["fixed_probe_A_omniscient_action"] == 48
            and ceilings_64["fixed_probe_B_omniscient_action"] == 48
        ),
        "probe_without_turn1_polarity_ceiling_exact_32_of_64": (
            ceilings_64["optimal_probe_without_turn1_polarity_action"] == 32
        ),
        "evidence_adaptive_plus_polarity_exact_64_of_64_and_80_of_80": (
            ceilings_64["evidence_adaptive_plus_polarity_action"] == 64
            and policies["evidence_adaptive_plus_polarity_ref"]["joint_probe_80"] == 80
            and policies["evidence_adaptive_plus_polarity_ref"]["joint_action_80"] == 80
        ),
        "no_abstain_challenger_capped_at_64_of_80_probes": policies["always_probe_no_abstain"]["joint_probe_80"] == 64,
    }
    all_passed = all(checks.values())

    out = {
        "wave": "59C",
        "title": "NEO Accelerator: 2B-Competent 80-Case Evidence-Shifted Shortcut-Proof Decision-Chain Benchmark & Exact Bayes Challenger Ceilings",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "checks": checks,
        "all_passed": all_passed,
        "exact_bayes_ceilings_over_64_active": ceilings_64,
        "concrete_policy_scores_over_80_cases": policies,
        "sample_prompts": [
            {k: c[k] for k in ("case_id", "kind", "optimal_probe", "expected_action", "prompt")}
            for c in (active[0], active[16], active[32], abstain[0])
        ],
        "fixture_sha256": hashlib.sha256(
            json.dumps([{k: c[k] for k in sorted(c)} for c in all_cases], sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
    res_path = HERE / "wave59c_neo_evidence_shifted_results.json"
    res_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "sample_prompts"}, indent=2))
    assert all_passed, f"Wave 59C failed checks: {checks}"


if __name__ == "__main__":
    main()
