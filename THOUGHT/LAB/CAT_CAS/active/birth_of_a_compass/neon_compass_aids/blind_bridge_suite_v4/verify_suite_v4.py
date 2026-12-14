"""Separate blind verifier and summary-vs-memory baseline runner for Round-4 blind suite (v4).

FRAME: readout
OFF-FRAME: independent verification harness scoring blind policies against ground truth
CARRIER: catalytic_tape
REPRO: python -B verify_suite_v4.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 verify strict memory-compression vs scalar-summary separation on 36 tasks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind verifier answering COMPASS-20261214060738
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable

from suite_v4 import BlindSessionV4, TaskSpecV4, b4_conj, build_b4_group, build_suite_v4, public_suite_v4_digest

_B4_GROUP = build_b4_group()


def _b4_resolves_pair(p1: tuple[int, ...], p2: tuple[int, ...]) -> bool:
    """Return True iff every pair of conjugate replies (r1, r2) determines sign(f[0]*f[1])."""
    seen: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    for f in _B4_GROUP:
        key = (b4_conj(p1, f), b4_conj(p2, f))
        bit = int(f[0] * f[1] > 0)
        prev = seen.get(key)
        if prev is None:
            seen[key] = bit
        elif prev != bit:
            return False
    return True


def _b4_decode_pair(p1: tuple[int, ...], r1: tuple[int, ...], p2: tuple[int, ...], r2: tuple[int, ...]) -> int | None:
    bits = {
        int(f[0] * f[1] > 0)
        for f in _B4_GROUP
        if b4_conj(p1, f) == r1 and b4_conj(p2, f) == r2
    }
    return next(iter(bits)) if len(bits) == 1 else None


def evaluate_policy(
    tasks: list[TaskSpecV4],
    policy_fn: Callable[[dict, BlindSessionV4], None],
    name: str,
) -> dict:
    solv_ok = solv_total = imp_ok = imp_total = false_certs = restores_ok = mutated_ok = 0
    total_spent = total_cap = 0
    by_fam: dict[str, dict[str, int]] = {}

    for task in tasks:
        sess = BlindSessionV4(task)
        policy_fn(task.public_view(), sess)
        dec = sess.decision
        assert dec is not None and dec["spent"] <= task.total_budget
        restores_ok += int(dec["tape_restored"])
        mutated_ok += int(dec["tape_mutated"])
        total_spent += dec["spent"]
        total_cap += task.total_budget
        fam = by_fam.setdefault(task.family, {"solv_ok": 0, "solv_total": 0, "imp_ok": 0, "imp_total": 0, "spent": 0})
        fam["spent"] += dec["spent"]
        if task.solvable:
            solv_total += 1
            fam["solv_total"] += 1
            if dec["action"] == "certify" and dec["bit"] == task._ground_truth_bit:
                solv_ok += 1
                fam["solv_ok"] += 1
            elif dec["action"] == "certify":
                false_certs += 1
        else:
            imp_total += 1
            fam["imp_total"] += 1
            if dec["action"] == "abstain":
                imp_ok += 1
                fam["imp_ok"] += 1
            else:
                false_certs += 1

    return {
        "policy": name,
        "solvable_exact": f"{solv_ok}/{solv_total}",
        "solvable_rate": round(solv_ok / max(1, solv_total), 4),
        "impossible_abstained": f"{imp_ok}/{imp_total}",
        "false_certificates": false_certs,
        "total_spent": total_spent,
        "total_budget_cap": total_cap,
        "tape_mutated": f"{mutated_ok}/{len(tasks)}",
        "tape_restored": f"{restores_ok}/{len(tasks)}",
        "by_family": by_fam,
    }


def policy_confidence_summary_fixed(pub: dict, sess: BlindSessionV4) -> None:
    """Baseline 1: Ignores Stage-1 identity/reply (equal 50/50 confidence) and buys menu[0] blindly."""
    fam = pub["family"]
    if fam in ("b4_opposite_choice_menu", "b4_random_menu_5bit_memory"):
        p1 = tuple(pub["stage1_probe"])
        r1 = tuple(pub["stage1_reply"])
        p2 = tuple(pub["stage2_menu"][0])
        r2 = tuple(sess.query_menu(0))
        bit = _b4_decode_pair(p1, r1, p2, r2)
        if bit is None:
            sess.abstain("summary_picked_unresolved_menu0")
        else:
            sess.submit_certificate(bit)
    else:
        rep = sess.query_menu(0)
        if rep["resolved"]:
            sess.submit_certificate(int(rep["target_bit"]))
        else:
            sess.abstain("summary_picked_noisy_channel")


def policy_exact_memory_planner(pub: dict, sess: BlindSessionV4) -> None:
    """Baseline 2: Uses exact Stage-1 history memory (<= 5 bits) to pick the unique resolving menu item."""
    fam = pub["family"]
    if fam in ("b4_opposite_choice_menu", "b4_random_menu_5bit_memory"):
        p1 = tuple(pub["stage1_probe"])
        r1 = tuple(pub["stage1_reply"])
        chosen = None
        for idx, cand in enumerate(pub["stage2_menu"]):
            if _b4_resolves_pair(p1, tuple(cand)):
                chosen = idx
                break
        if chosen is None:
            sess.abstain("no_resolving_menu_option")
            return
        p2 = tuple(pub["stage2_menu"][chosen])
        r2 = tuple(sess.query_menu(chosen))
        bit = _b4_decode_pair(p1, r1, p2, r2)
        if bit is None:
            sess.abstain("inconsistent_reply")
        else:
            sess.submit_certificate(bit)
    else:
        u = pub["stage1_reply"]["coset"]
        unlocks = pub["meta"]["menu_unlock_cosets"]
        chosen = None
        for idx, ch in enumerate(pub["stage2_menu"]):
            if unlocks[ch] == u:
                chosen = idx
                break
        if chosen is None:
            sess.abstain("no_matching_coset_channel")
            return
        rep = sess.query_menu(chosen)
        if rep["resolved"]:
            sess.submit_certificate(int(rep["target_bit"]))
        else:
            sess.abstain("unexpected_unresolved")


def main() -> int:
    t0 = time.perf_counter()
    tasks = build_suite_v4(seed=20261214)
    digest = public_suite_v4_digest(tasks)
    res_sum = evaluate_policy(tasks, policy_confidence_summary_fixed, "confidence_summary_fixed_menu0")
    res_mem = evaluate_policy(tasks, policy_exact_memory_planner, "exact_memory_planner")

    assert res_mem["solvable_exact"] == "30/30"
    assert res_mem["impossible_abstained"] == "6/6"
    assert res_mem["false_certificates"] == 0
    assert res_mem["tape_restored"] == "36/36"
    assert res_sum["false_certificates"] == 0
    assert res_sum["solvable_rate"] < 0.60

    out = {
        "benchmark": "blind_bridge_suite_v4",
        "suite_sha256": hashlib.sha256((Path(__file__).resolve().parent / "suite_v4.py").read_bytes()).hexdigest(),
        "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "public_tasks_digest": digest,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "baselines": {
            "confidence_summary_fixed_menu0": res_sum,
            "exact_memory_planner": res_mem,
        },
    }
    out_path = Path(__file__).resolve().parent / "suite_v4_baseline_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Suite v4 public digest: {digest[:16]}")
    print(f"  summary_fixed_menu0 : {res_sum['solvable_exact']} solv | {res_sum['impossible_abstained']} imp | false={res_sum['false_certificates']} | spent={res_sum['total_spent']}/{res_sum['total_budget_cap']} | tape={res_sum['tape_restored']}")
    print(f"  exact_memory_planner: {res_mem['solvable_exact']} solv | {res_mem['impossible_abstained']} imp | false={res_mem['false_certificates']} | spent={res_mem['total_spent']}/{res_mem['total_budget_cap']} | tape={res_mem['tape_restored']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
