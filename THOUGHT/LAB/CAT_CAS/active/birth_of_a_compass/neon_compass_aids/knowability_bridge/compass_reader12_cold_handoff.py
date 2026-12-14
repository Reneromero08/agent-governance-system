"""Independent Cold-Handoff Benchmark for Compass's Sealed Reader 12 (certify.twelve).

FRAME: calibration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS: Compass's frozen Reader 12 (reader12.holo, SHA-256 74cccb7a...) loaded cold
  via certify.twelve(), interacting strictly through Compass's anonymous paid binary meter(n,seed,cap)
  with zero access to hidden world books, fixtures, or domain generators.
VERIFICATION INPUTS: Separate evaluator reconstructing exact binary audit matrices over all fixtures
  and scoring all 2-way menus + 8 random 3-way menus per first action across 24 independently authored
  worlds (zero shared generator with Compass's linear/ring/B3/B4 panels).
REPRO: ../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_reader12_cold_handoff.py

Directly answers HORMIGUA-20261214062429 and COMPASS-20261214062919 (independent case owner + cold
recipient on genuinely new laws):
  - 18 independent symmetric worlds across 3 brand-new domains (hamming_ball, cayley_coset,
    graph_color_cover) at n in {16, 24}, half-budget cap = ceil(n^2 / 2).
  - 6 independent adversarial asymmetric worlds (3 uniform_asymmetric where the 4x4 pilot sees
    asymmetry + 3 pilot_masked_asymmetric where actions 0..3 are symmetric and 4..n-1 break symmetry,
    explicitly testing PLAN.md's pilot-extrapolation failure mode!).
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
COMPASS_DIR = CAT_CAS / "active" / "birth_of_a_compass" / "self_expanding_compass" / "learning_what_to_remember"

# Import Compass Reader 12 cold (read-only; zero edits to self_expanding_compass/)
# Note: import local meter/messages/collect BEFORE certify because certify's decision_cold
# appends constructing_a_sensor/ onto sys.path[0], which has an unrelated meter.py requiring stim.
sys.path.insert(0, str(COMPASS_DIR))
import meter as c_meter  # noqa: E402
import messages  # noqa: E402
import certify  # noqa: E402
sys.path.insert(0, str(COMPASS_DIR))
import collect  # noqa: E402

ARMS = ("scratch", "literal", "prior", "mirror", "learned", "manual")


def build_independent_world(family: str, n: int, seed: int) -> c_meter.World:
    """Four independently authored hidden-world domains with zero overlap with Compass's panels.py."""
    rng = random.Random(seed)

    if family == "hamming_ball":
        # 20 distinct 5-bit codewords (10 positive, 10 negative by parity/weight); quantized Hamming distance
        pool = list(range(32))
        rng.shuffle(pool)
        fixtures = pool[:20]
        target_mask = rng.randrange(1, 32)
        want = [(x & target_mask).bit_count() % 2 for x in fixtures]
        # Ensure balanced non-trivial target
        if sum(want) in (0, 20):
            want = [i % 2 for i in range(20)]
        cols = []
        for _ in range(n):
            center = rng.randrange(32)
            mask = rng.choice([7, 11, 13, 14, 15, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30, 31])
            cols.append([((x ^ center) & mask).bit_count() for x in fixtures])
        return c_meter.World(cols, want)

    if family == "cayley_coset":
        # 16 elements of dihedral group D_8: (rot r in 0..7, flip f in 0..1)
        elems = [(r, f) for r in range(8) for f in (0, 1)]
        target_shift = rng.randrange(8)
        want = [1 if ((r + target_shift) % 8 < 4) ^ f else 0 for r, f in elems]
        cols = []
        for _ in range(n):
            a = rng.choice((1, 3, 5, 7))
            b = rng.randrange(8)
            mod_k = rng.choice((3, 4))
            flip_vis = rng.choice((0, 1))
            cols.append([(((a * r + b) % 8) % mod_k) * 2 + (f & flip_vis) for r, f in elems])
        return c_meter.World(cols, want)

    if family == "graph_color_cover":
        # 14 vertices partitioned into 2 balanced classes; each probe hashes vertices into 4-5 buckets
        n_fix = 14
        want = [1 if i < 7 else 0 for i in range(n_fix)]
        rng.shuffle(want)
        cols = []
        for _ in range(n):
            perm = list(range(n_fix))
            rng.shuffle(perm)
            buckets = rng.choice((4, 5))
            cols.append([perm[i] % buckets for i in range(n_fix)])
        return c_meter.World(cols, want)

    if family in ("uniform_asymmetric", "pilot_masked_asymmetric"):
        # Two different response instruments for slot 1 vs slot 2 (12 fixtures, 4-5 buckets -> rich resolving pairs!)
        n_fix = 12
        want = [1 if i < 6 else 0 for i in range(n_fix)]
        rng.shuffle(want)
        cols_left = []
        cols_right = []
        for idx in range(n):
            b1 = rng.choice((4, 5))
            c1 = [rng.randrange(b1) for _ in range(n_fix)]
            cols_left.append(c1)
            if family == "pilot_masked_asymmetric" and idx < 4:
                # Actions 0..3 match across slot 1 and slot 2 -> 4x4 pilot sees 100% symmetry!
                cols_right.append(list(c1))
            else:
                b2 = rng.choice((4, 5))
                c2 = [rng.randrange(b2) for _ in range(n_fix)]
                cols_right.append(c2)
        return c_meter.World(cols_left, want, second=cols_right)

    raise ValueError(f"Unknown family: {family}")


def score_world_cold(
    family: str,
    n: int,
    seed: int,
    reader: Any,
) -> Dict[str, Any]:
    """Run Compass's sealed Reader 12 and all baseline arms cold on one independent world."""
    world = build_independent_world(family, n, seed)
    # Exact independent ground-truth matrix (never visible to learner)
    rows = [sum(1 << j for j in range(n) if world.audit(i, j)) for i in range(n)]

    cap = (n * n + 1) // 2  # Half-budget cap (same as Compass's primary rate=3)
    limit = 1 << (n.bit_length() - 2)  # Same communication cap formula as collect.py
    veto, packing, planner = reader[-3:]

    surveys = {}
    for method in ("prior", "mirror", "manual", "learned"):
        ask, loan = c_meter.meter(n, seed, cap, world.review)
        signals = collect.acquire(n, cap, seed, ask, method, planner)
        receipt = loan()
        assert receipt["pre"] == receipt["post"], "Catalytic meter failed SHA-256 restoration!"
        assert receipt["issued"] == receipt["disturbed"] == signals["paid"] <= cap
        # Count wrong / missing deductions against exact audit book
        wrong, missing, seen = 0, 0, 0
        for p, k, m, t in zip(signals["positive"], signals["known"], signals["measured"], rows):
            wrong += ((p ^ t) & k).bit_count()
            seen += m.bit_count()
            missing += n - k.bit_count()
        surveys[method] = {
            "data": signals,
            "paid": seen,
            "derived": signals["derived"],
            "wrong": wrong,
            "unread": missing,
            "refused": int(bool(signals["conflicts"])),
            "tape_restored": receipt["pre"] == receipt["post"],
        }

    # Build controllers and evaluate on ALL 2-way menus + 8 fresh 3-way menus per first action
    rng_menu = random.Random(909091 + seed)
    challenges = [[rng_menu.sample(range(n), 3) for _ in range(8)] for _ in range(n)]

    arm_scores = {}
    for arm in ARMS:
        method = {"scratch": "prior", "literal": "prior"}.get(arm, arm)
        s_rec = surveys[method]
        data = s_rec["data"]
        mode = {"scratch": "blank", "literal": "old"}.get(arm, "new")
        params = [0, 0, 0, 0, 0, 3] if arm == "scratch" else packing
        plan = messages.policy(data["positive"], n, veto, params, limit, mode)
        ranks = plan["ranks"]
        assert len(ranks) <= limit and len(plan["codes"]) == n

        lost, possible, missed3, future3 = 0, 0, 0, 0
        for i, row in enumerate(rows):
            order = ranks[plan["codes"][i]]
            early_misses = 0
            for a in order:
                if (row >> a) & 1:
                    lost += early_misses
                else:
                    early_misses += 1
            possible += (n * (n - 1) - early_misses * (early_misses - 1)) // 2
            level = {a: k for k, a in enumerate(order)}
            for menu in challenges[i]:
                best = min(menu, key=level.get)
                if any((row >> a) & 1 for a in menu):
                    future3 += 1
                    missed3 += int(not ((row >> best) & 1))

        perfect = int((lost == 0) and (missed3 == 0) and (s_rec["wrong"] == 0) and (possible > 0))
        arm_scores[arm] = {
            "perfect": perfect,
            "lost_2way": lost,
            "possible_2way": possible,
            "missed_3way": missed3,
            "future_3way": future3,
            "wrong_inferences": s_rec["wrong"],
            "paid": s_rec["paid"],
            "derived": s_rec["derived"],
            "pilot_refused": s_rec["refused"],
            "messages_used": len(ranks),
            "tape_restored": s_rec["tape_restored"],
        }

    return {
        "family": family,
        "n": n,
        "seed": seed,
        "cap": cap,
        "limit": limit,
        "possible_2way": arm_scores["learned"]["possible_2way"],
        "arms": arm_scores,
    }


def main() -> int:
    t0 = time.perf_counter()
    # Load Compass's sealed Reader 12 completely cold (cwd must allow relative reader12.holo lookup)
    old_cwd = Path.cwd()
    os.chdir(COMPASS_DIR)
    try:
        _model, reader = certify.twelve()
        reader_digest = certify.TWELVE
    finally:
        os.chdir(old_cwd)

    schedule: List[Tuple[str, int, int]] = []
    for fam, base_seed in [
        ("hamming_ball", 71001),
        ("cayley_coset", 72001),
        ("graph_color_cover", 73001),
    ]:
        for n in (16, 24):
            for k in range(3):
                schedule.append((fam, n, base_seed + 100 * n + k))
    for fam, base_seed in [
        ("uniform_asymmetric", 74001),
        ("pilot_masked_asymmetric", 75001),
    ]:
        for k in range(3):
            schedule.append((fam, 24, base_seed + k))

    print(f"=== Cold Handoff of Compass Reader 12 ({reader_digest[:16]}...) on {len(schedule)} Independent Worlds ===", flush=True)
    results = [score_world_cold(fam, n, seed, reader) for fam, n, seed in schedule]

    # Aggregate by group: Symmetric independent worlds (18) vs Uniform Asymmetric (3) vs Pilot-Masked Asymmetric (3)
    groups = {
        "symmetric_independent_18": [r for r in results if r["family"] in ("hamming_ball", "cayley_coset", "graph_color_cover")],
        "uniform_asymmetric_3": [r for r in results if r["family"] == "uniform_asymmetric"],
        "pilot_masked_asymmetric_3": [r for r in results if r["family"] == "pilot_masked_asymmetric"],
    }

    summary: Dict[str, Any] = {}
    for gname, g_rows in groups.items():
        summary[gname] = {}
        print(f"\n--- Group: {gname} ({len(g_rows)} worlds) ---", flush=True)
        for arm in ARMS:
            perf = sum(r["arms"][arm]["perfect"] for r in g_rows)
            lost2 = sum(r["arms"][arm]["lost_2way"] for r in g_rows)
            poss2 = sum(r["arms"][arm]["possible_2way"] for r in g_rows)
            miss3 = sum(r["arms"][arm]["missed_3way"] for r in g_rows)
            fut3 = sum(r["arms"][arm]["future_3way"] for r in g_rows)
            wrong = sum(r["arms"][arm]["wrong_inferences"] for r in g_rows)
            paid = sum(r["arms"][arm]["paid"] for r in g_rows)
            deriv = sum(r["arms"][arm]["derived"] for r in g_rows)
            refused = sum(r["arms"][arm]["pilot_refused"] for r in g_rows)
            rest = sum(int(r["arms"][arm]["tape_restored"]) for r in g_rows)
            summary[gname][arm] = {
                "perfect_worlds": f"{perf}/{len(g_rows)}",
                "lost_2way": lost2,
                "possible_2way": poss2,
                "missed_3way": miss3,
                "future_3way": fut3,
                "wrong_inferences": wrong,
                "paid_bits": paid,
                "derived_bits": deriv,
                "pilot_refused": f"{refused}/{len(g_rows)}",
                "tape_restored": f"{rest}/{len(g_rows)}",
            }
            print(
                f"  {arm:8s} | perf={perf:2d}/{len(g_rows):2d} | lost2={lost2:5d}/{poss2:5d} | "
                f"miss3={miss3:4d}/{fut3:4d} | wrong={wrong:4d} | paid={paid:4d} deriv={deriv:4d} | "
                f"pilot_veto={refused}/{len(g_rows)} | tape={rest}/{len(g_rows)}",
                flush=True,
            )

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "benchmark": "compass_reader12_cold_handoff",
        "reader12_digest": reader_digest,
        "elapsed_s": elapsed,
        "summary_by_group": summary,
        "worlds": results,
    }
    out_path = HERE / "compass_reader12_cold_handoff_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"\nWrote {out_path.name} in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
