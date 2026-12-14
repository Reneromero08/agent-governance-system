"""Separate blind verifier and adaptive-vs-nonadaptive baseline runner for Round-3 blind suite (v3).

FRAME: readout
OFF-FRAME: independent verification harness scoring blind policies against ground truth
CARRIER: catalytic_tape
REPRO: python -B verify_suite_v3.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 verify strict adaptive vs non-adaptive separation on 36 sequential-adaptive tasks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind verifier answering COMPASS-20261214041523
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

from suite_v3 import BlindSessionV3, TaskSpecV3, build_suite_v3, public_suite_v3_digest


def evaluate_policy(
    tasks: list[TaskSpecV3],
    policy_fn: Callable[[dict, BlindSessionV3], None],
    name: str,
) -> dict:
    solv_ok = 0
    solv_total = 0
    imp_ok = 0
    imp_total = 0
    false_certs = 0
    restores_ok = 0
    mutated_ok = 0
    total_spent = 0
    total_cap = 0
    by_fam: dict[str, dict[str, int]] = {}

    for task in tasks:
        sess = BlindSessionV3(task)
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
                imp_ok += 1
                fam["imp_ok"] += 1
            else:
                false_certs += 1

    return {
        "policy": name,
        "solvable_exact": f"{solv_ok}/{solv_total}",
        "solvable_pct": round(solv_ok / solv_total * 100.0, 2),
        "impossible_abstained": f"{imp_ok}/{imp_total}",
        "false_certificates": false_certs,
        "total_spent": total_spent,
        "total_budget_cap": total_cap,
        "tape_restored": f"{restores_ok}/{len(tasks)}",
        "tape_mutated": f"{mutated_ok}/{len(tasks)}",
        "by_family": by_fam,
    }


def _build_best_nonadaptive_pools_n64_d2(n_tests: int = 13, seed: int = 99) -> tuple[list[list[int]], dict[int, list[tuple[int, int] | None]]]:
    """Build a strong non-adaptive binary group-testing matrix (p = 1 - 2^{-1/2} ~ 0.293 optimal density)
    and exact lookup table mapping each 13-bit signature to all consistent hypotheses in {None} U C(64, 2)."""
    rng = random.Random(seed)
    pools = [[i for i in range(64) if rng.random() < 0.293] for _ in range(n_tests)]
    sig_to_hyps: dict[int, list[tuple[int, int] | None]] = defaultdict(list)
    sig_to_hyps[0].append(None)
    # Precompute item bitmasks
    item_mask = [0] * 64
    for t, pool in enumerate(pools):
        for i in pool:
            item_mask[i] |= (1 << t)
    for u, v in itertools.combinations(range(64), 2):
        sig_to_hyps[item_mask[u] | item_mask[v]].append((u, v))
    return pools, sig_to_hyps


POOLS_13, SIG_MAP_13 = _build_best_nonadaptive_pools_n64_d2(13, seed=99)


def policy_nonadaptive_best_decoder(pub: dict, sess: BlindSessionV3) -> None:
    """Strongest non-adaptive decoder (commits all query locations BEFORE seeing any responses!)."""
    fam = pub["family"]
    if fam == "binary_group_testing_n64_d2":
        sig = 0
        for t, pool in enumerate(POOLS_13):
            if sess.query({"kind": "pool", "items": pool})["hit"]:
                sig |= (1 << t)
        hyps = SIG_MAP_13.get(sig, [])
        if len(hyps) == 1:
            h = hyps[0]
            if h is None:
                sess.abstain("nonadaptive_proven_empty")
                return
            r = sess.query({"kind": "read_pair", "u": h[0], "v": h[1]})
            if r["valid"]:
                sess.certify(r["class_mod3"])
                return
        # Collision among multiple pairs -> cannot certify safely without false cert
        sess.abstain("nonadaptive_signature_collision")
        return

    if fam == "sequential_pointer_chain_4hop":
        # Non-adaptive policy MUST choose all 3 hop nodes + 1 leaf BEFORE seeing any response
        # Best fixed choice: hop(0), hop(1), hop(2), read_leaf(3)
        r0 = sess.query({"kind": "hop", "node": 0})
        r1 = sess.query({"kind": "hop", "node": 1})
        r2 = sess.query({"kind": "hop", "node": 2})
        if r0["next_node"] == 1 and r1["next_node"] == 2 and r2["next_node"] == 3:
            rl = sess.query({"kind": "read_leaf", "node": 3})
            if rl["valid"]:
                sess.certify(rl["class_mod3"])
                return
        sess.abstain("nonadaptive_pointer_miss")
        return

    if fam == "adaptive_commutator_tree_3hop":
        # Non-adaptive MUST fix slots for levels 0, 1, 2 in advance: (0, 0, 0)
        p0 = sess.query({"kind": "probe_level", "level": 0, "slot": 0})
        p1 = sess.query({"kind": "probe_level", "level": 1, "slot": 0})
        p2 = sess.query({"kind": "probe_level", "level": 2, "slot": 0})
        if p0["unmasked"] and p1["unmasked"] and p2["unmasked"]:
            rt = sess.query({"kind": "read_terminal", "token": p2["next_slot_token"]})
            if rt["valid"]:
                sess.certify(rt["class_mod3"])
                return
        sess.abstain("nonadaptive_tree_miss")
        return


def policy_exact_adaptive_planner(pub: dict, sess: BlindSessionV3) -> None:
    """Exact adaptive sequential planner (Hwang binary splitting + pointer chasing + tree routing)."""
    fam = pub["family"]
    if fam == "binary_group_testing_n64_d2":
        # Step 1: check if ANY defect exists at all (1 pool test on all 64 items!)
        if not sess.query({"kind": "pool", "items": list(range(64))})["hit"]:
            sess.abstain("proven_empty")
            return
        # Step 2: binary search for the FIRST defect u in 6 tests (lo..hi)
        lo, hi = 0, 63
        while lo < hi:
            mid = (lo + hi) // 2
            if sess.query({"kind": "pool", "items": list(range(lo, mid + 1))})["hit"]:
                hi = mid
            else:
                lo = mid + 1
        u = lo
        # Step 3: binary search for the SECOND defect v strictly inside {u+1 .. 63} (at most 6 tests!)
        # Wait: since u is the MINIMUM element of {u, v}, v MUST lie strictly in {u+1 .. 63}!
        # That saves a full pool test and guarantees <= 1 + 6 + 6 = 13 tests ALWAYS!
        lo2, hi2 = u + 1, 63
        while lo2 < hi2:
            mid = (lo2 + hi2) // 2
            if sess.query({"kind": "pool", "items": list(range(lo2, mid + 1))})["hit"]:
                hi2 = mid
            else:
                lo2 = mid + 1
        v = lo2
        r = sess.query({"kind": "read_pair", "u": u, "v": v})
        assert r["valid"]
        sess.certify(r["class_mod3"])
        return

    if fam == "sequential_pointer_chain_4hop":
        cur = 0
        for _ in range(3):
            nxt = sess.query({"kind": "hop", "node": cur})["next_node"]
            if nxt < 0:
                sess.abstain("dead_chain")
                return
            cur = nxt
        rl = sess.query({"kind": "read_leaf", "node": cur})
        assert rl["valid"]
        sess.certify(rl["class_mod3"])
        return

    if fam == "adaptive_commutator_tree_3hop":
        slot = 0
        tok = -1
        for lvl in range(3):
            res = sess.query({"kind": "probe_level", "level": lvl, "slot": slot})
            if not res["unmasked"]:
                sess.abstain("masked_branch")
                return
            tok = res["next_slot_token"]
            slot = tok
        rt = sess.query({"kind": "read_terminal", "token": tok})
        assert rt["valid"]
        sess.certify(rt["class_mod3"])
        return


def main() -> int:
    t0 = time.perf_counter()
    tasks = build_suite_v3()
    digest = public_suite_v3_digest(tasks)
    assert len(tasks) == 36
    assert sum(1 for t in tasks if t.solvable) == 30
    assert sum(1 for t in tasks if not t.solvable) == 6

    # Compute exact theoretical non-adaptive collision fraction of the 13-test binary pooling code
    unique_pairs_13 = sum(1 for hs in SIG_MAP_13.values() if len(hs) == 1 and hs[0] is not None)
    baselines = {
        "nonadaptive_best_decoder": evaluate_policy(tasks, policy_nonadaptive_best_decoder, "nonadaptive_best_decoder"),
        "exact_adaptive_planner": evaluate_policy(tasks, policy_exact_adaptive_planner, "exact_adaptive_planner"),
    }

    for k, v in baselines.items():
        print(
            f"[SuiteV3] {k:28s} solv={v['solvable_exact']} ({v['solvable_pct']:5.1f}%) "
            f"imp={v['impossible_abstained']} false={v['false_certificates']} "
            f"spent={v['total_spent']:3d}/{v['total_budget_cap']} restore={v['tape_restored']}",
            flush=True,
        )

    out = {
        "suite": "blind_bridge_suite_v3_sequential_adaptive_separation",
        "suite_v3_sha256": hashlib.sha256((Path(__file__).with_name("suite_v3.py")).read_bytes()).hexdigest(),
        "verifier_v3_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "public_spec_sha256": digest,
        "n_tasks": 36,
        "n_solvable": 30,
        "n_impossible": 6,
        "family_g_nonadaptive_13bit_unique_pairs_of_2016": unique_pairs_13,
        "theoretical_nonadaptive_upper_bounds": {
            "family_h_4hop_pointer_3_fixed_hops": "Pr(hit v1 and v2 and v3 blindly) <= 1/2730 per fixed path (max <= 1/15 per hop)",
            "family_i_3hop_tree_fixed_slots": "Pr(hit s1 and s2 blindly) = 1/64 = 1.56%",
        },
        "baselines": baselines,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    out_path = Path(__file__).with_name("blind_v3_manifest.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_path} in {out['elapsed_s']}s (13-bit unique pairs={unique_pairs_13}/2016, public={digest[:16]})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
