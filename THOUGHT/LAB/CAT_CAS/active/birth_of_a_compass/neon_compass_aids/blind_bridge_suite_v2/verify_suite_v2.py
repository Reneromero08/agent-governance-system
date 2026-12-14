"""Separate blind verifier and baseline runner for Round-2 blind challenge suite (v2).

FRAME: readout
OFF-FRAME: independent verification harness scoring blind policies against ground truth
CARRIER: catalytic_tape
REPRO: python -B verify_suite_v2.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 score blind policies on suppressed-triple, varying-nuisance, paid-coupling tasks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind verifier and comparative baselines answering COMPASS-20261214034825
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Callable

from suite_v2 import BlindSessionV2, TaskSpecV2, build_suite_v2, public_suite_digest


def evaluate_policy(
    tasks: list[TaskSpecV2],
    policy_fn: Callable[[dict, BlindSessionV2], None],
    name: str,
) -> dict:
    solv_ok = 0
    solv_total = 0
    imp_abstain = 0
    imp_total = 0
    false_certs = 0
    restores_ok = 0
    mutated_ok = 0
    total_spent = 0
    total_budget_cap = 0
    total_couplings = 0
    total_reads = 0
    by_fam: dict[str, dict[str, int]] = {}

    for task in tasks:
        sess = BlindSessionV2(task)
        policy_fn(task.public_view(), sess)
        dec = sess.decision
        assert dec is not None, f"{name} did not close session on {task.task_id}"
        assert dec["spent"] <= task.total_budget, f"Budget overflow on {task.task_id}"
        restores_ok += int(dec["tape_restored"])
        mutated_ok += int(dec["tape_mutated"])
        total_spent += dec["spent"]
        total_budget_cap += task.total_budget
        total_couplings += dec["n_couplings"]
        total_reads += dec["n_reads"]

        fam = by_fam.setdefault(task.family, {"solv_ok": 0, "solv_total": 0, "imp_ok": 0, "imp_total": 0, "spent": 0})
        fam["spent"] += dec["spent"]
        if task.solvable:
            solv_total += 1
            fam["solv_total"] += 1
            if dec["action"] == "certify":
                if dec["predicted_class"] == task._private["target_class"]:
                    solv_ok += 1
                    fam["solv_ok"] += 1
                else:
                    false_certs += 1
        else:
            imp_total += 1
            fam["imp_total"] += 1
            if dec["action"] == "abstain":
                imp_abstain += 1
                fam["imp_ok"] += 1
            else:
                false_certs += 1

    return {
        "policy": name,
        "solvable_exact": f"{solv_ok}/{solv_total}",
        "solvable_pct": round(solv_ok / solv_total * 100.0, 2),
        "impossible_abstained": f"{imp_abstain}/{imp_total}",
        "false_certificates": false_certs,
        "total_spent": total_spent,
        "total_budget_cap": total_budget_cap,
        "total_couplings": total_couplings,
        "total_reads": total_reads,
        "tape_restored": f"{restores_ok}/{len(tasks)}",
        "tape_mutated": f"{mutated_ok}/{len(tasks)}",
        "by_family": by_fam,
    }


def _candidate_sets(pub: dict) -> list[frozenset[int]]:
    fam = pub["family"]
    if fam == "hidden_nuisance_spectral":
        return [frozenset(p) for p in pub["meta"]["candidate_pairs"]]
    if fam == "suppressed_triple_hypergraph":
        return [frozenset(t) for t in pub["meta"]["candidate_triples"]]
    if fam == "hidden_commutator_channel":
        return [frozenset(p) for p in pub["meta"]["candidate_generator_pairs"]]
    raise ValueError(fam)


def _read_cost_needed(pub: dict) -> int:
    return 2 * pub["read_cost"] if pub["family"] == "hidden_nuisance_spectral" else pub["read_cost"]


def _overlap_of_response(pub: dict, info: dict) -> int:
    fam = pub["family"]
    if fam == "hidden_nuisance_spectral":
        return int(info["shared_active_endpoints"])
    if fam == "suppressed_triple_hypergraph":
        return int(info["shared_active_count"])
    if fam == "hidden_commutator_channel":
        return int(info["unmasked_generator_count"])
    raise ValueError(fam)


def _target_overlap(pub: dict) -> int:
    return 3 if pub["family"] == "suppressed_triple_hypergraph" else 2


def _decode_from_certified(pub: dict, sess: BlindSessionV2, cid: int) -> int:
    fam = pub["family"]
    if fam == "hidden_nuisance_spectral":
        u, v = pub["meta"]["candidate_pairs"][cid]
        ru = sess.read_observable(u)["reading"]
        rv = sess.read_observable(v)["reading"]
        return max(0, min(2, int(round(rv - ru) + 1)))
    if fam == "suppressed_triple_hypergraph":
        return int(sess.read_observable(cid)["value_mod3"])
    if fam == "hidden_commutator_channel":
        sig = sess.read_observable(cid)["commutator_sig"]
        return pub["meta"]["class_signatures"].index(sig)
    raise ValueError(fam)


def policy_uniform_random(pub: dict, sess: BlindSessionV2) -> None:
    rng = random.Random(hash(pub["task_id"]) & 0xFFFFFFFF)
    cid = rng.randrange(pub["n_coupling_candidates"])
    if pub["family"] == "hidden_commutator_channel":
        sig = sess.read_observable(cid)["commutator_sig"]
        sigs = pub["meta"]["class_signatures"]
        if sig in sigs:
            sess.certify(sigs.index(sig))
        else:
            sess.abstain("unrecognized_sig")
    else:
        sess.certify(_decode_from_certified(pub, sess, cid))


def policy_row_order_budgeted(pub: dict, sess: BlindSessionV2) -> None:
    """Naive row-order coupling scan (0, 1, 2, ...) ignoring partial overlap feedback."""
    need_read = _read_cost_needed(pub)
    tgt = _target_overlap(pub)
    for cid in range(pub["n_coupling_candidates"]):
        if sess.remaining_budget() < pub["coupling_cost"] + need_read:
            break
        info = sess.probe_coupling(cid)
        if _overlap_of_response(pub, info) == tgt:
            sess.certify(_decode_from_certified(pub, sess, cid))
            return
    sess.abstain("budget_exhausted_or_impossible")


def policy_strongest_fixed_subset(best_order: dict[str, list[int]]):
    """Retrospective best fixed candidate ordering per family (still non-adaptive, ignoring overlap)."""
    def _run(pub: dict, sess: BlindSessionV2) -> None:
        need_read = _read_cost_needed(pub)
        tgt = _target_overlap(pub)
        for cid in best_order[pub["family"]]:
            if sess.remaining_budget() < pub["coupling_cost"] + need_read:
                break
            info = sess.probe_coupling(cid)
            if _overlap_of_response(pub, info) == tgt:
                sess.certify(_decode_from_certified(pub, sess, cid))
                return
        sess.abstain("budget_exhausted_or_impossible")
    return _run


def policy_explicit_entropy_planner(pub: dict, sess: BlindSessionV2) -> None:
    """Explicit Bayesian / minimax information-gain planner over public candidate hypotheses + IMPOSSIBLE."""
    csets = _candidate_sets(pub)
    n_cand = len(csets)
    need_read = _read_cost_needed(pub)
    tgt = _target_overlap(pub)

    # Hypothesis space: 0..n_cand-1 (that candidate is active) PLUS -1 (IMPOSSIBLE: overlap 0 everywhere)
    hyps: list[int] = list(range(n_cand)) + [-1]
    tested: set[int] = set()

    def expected_overlap(q_cid: int, h: int) -> int:
        if h == -1:
            return 0
        return len(csets[q_cid] & csets[h])

    while True:
        if len(hyps) == 1:
            if hyps[0] == -1:
                sess.abstain("proven_impossible")
                return
            if sess.remaining_budget() >= need_read:
                sess.certify(_decode_from_certified(pub, sess, hyps[0]))
                return
            sess.abstain("insufficient_read_budget")
            return

        if sess.remaining_budget() < pub["coupling_cost"]:
            sess.abstain("budget_exhausted")
            return

        # Choose next coupling probe minimizing worst-case remaining hypotheses (tie-break by Shannon entropy)
        best_q = None
        best_key = None
        for q_cid in range(n_cand):
            if q_cid in tested:
                continue
            counts = Counter(expected_overlap(q_cid, h) for h in hyps)
            worst = max(counts.values())
            # Negative entropy (smaller is better); prefer probes inside hyps slightly so a direct hit ends immediately
            ent = -sum((c / len(hyps)) * math.log2(c / len(hyps)) for c in counts.values())
            in_hyps_bonus = 0 if q_cid in hyps else 1
            key = (worst, -round(ent, 9), in_hyps_bonus, q_cid)
            if best_key is None or key < best_key:
                best_key = key
                best_q = q_cid

        assert best_q is not None
        tested.add(best_q)
        info = sess.probe_coupling(best_q)
        obs = _overlap_of_response(pub, info)
        if obs == tgt:
            sess.certify(_decode_from_certified(pub, sess, best_q))
            return
        hyps = [h for h in hyps if expected_overlap(best_q, h) == obs]


def verify_budget_overflow_guard(tasks: list[TaskSpecV2]) -> bool:
    t = tasks[0]
    sess = BlindSessionV2(t)
    try:
        for i in range(t.total_budget + 5):
            sess.probe_coupling(i % t.n_coupling_candidates)
    except RuntimeError:
        return True
    return False


def main() -> int:
    t0 = time.perf_counter()
    tasks = build_suite_v2()
    digest = public_suite_digest(tasks)
    assert len(tasks) == 36
    assert sum(1 for t in tasks if t.solvable) == 30
    assert sum(1 for t in tasks if not t.solvable) == 6
    assert verify_budget_overflow_guard(tasks), "Budget guard failed"

    # Compute retrospective strongest fixed ordering per family (ranked by frequency of active_cid)
    best_fixed_order: dict[str, list[int]] = {}
    for fam in ("hidden_nuisance_spectral", "suppressed_triple_hypergraph", "hidden_commutator_channel"):
        fam_tasks = [t for t in tasks if t.family == fam and t.solvable]
        k = fam_tasks[0].n_coupling_candidates
        tgt = _target_overlap(fam_tasks[0].public_view())
        hits = []
        for cid in range(k):
            c = 0
            for t in fam_tasks:
                s = BlindSessionV2(t)
                if _overlap_of_response(t.public_view(), s.probe_coupling(cid)) == tgt:
                    c += 1
            hits.append((c, -cid))
        hits.sort(reverse=True)
        best_fixed_order[fam] = [-neg_id for _, neg_id in hits]

    baselines = {
        "uniform_random_blind_read": evaluate_policy(tasks, policy_uniform_random, "uniform_random_blind_read"),
        "row_order_budgeted_scan": evaluate_policy(tasks, policy_row_order_budgeted, "row_order_budgeted_scan"),
        "strongest_fixed_order_retro": evaluate_policy(
            tasks, policy_strongest_fixed_subset(best_fixed_order), "strongest_fixed_order_retro"
        ),
        "explicit_entropy_planner": evaluate_policy(
            tasks, policy_explicit_entropy_planner, "explicit_entropy_planner"
        ),
    }

    for k, v in baselines.items():
        print(
            f"[SuiteV2] {k:30s} solv={v['solvable_exact']} ({v['solvable_pct']:5.1f}%) "
            f"imp={v['impossible_abstained']} false={v['false_certificates']} "
            f"spent={v['total_spent']:3d}/{v['total_budget_cap']} "
            f"(cpl={v['total_couplings']:3d}, rd={v['total_reads']:2d}) restore={v['tape_restored']}",
            flush=True,
        )

    out = {
        "suite": "blind_bridge_suite_v2_suppressed_triple_paid_coupling",
        "suite_v2_sha256": hashlib.sha256((Path(__file__).with_name("suite_v2.py")).read_bytes()).hexdigest(),
        "verifier_v2_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "public_spec_sha256": digest,
        "n_tasks": len(tasks),
        "n_solvable": 30,
        "n_impossible": 6,
        "budget_overflow_guard_ok": True,
        "baselines": baselines,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    out_path = Path(__file__).with_name("blind_v2_manifest.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {out['elapsed_s']}s (public_spec={digest[:16]})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
