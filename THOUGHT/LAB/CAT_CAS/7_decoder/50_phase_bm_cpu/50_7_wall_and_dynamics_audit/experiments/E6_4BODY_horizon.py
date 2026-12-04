"""E6: does the 4-body rung survive a longer horizon?

FRAME: calibration

E5 tests the size axis (3-body, n=126 vs n=252). This tests the arity axis: E3 measured
4-body at n=128 with a 5,000-sweep cap and got 2/200. If that is a truncation artifact, the
"8x per arity step" trend is partly a budget effect.

The construction is imported from E3_4BODY_energy.py rather than re-typed, so the instance
is identical to the one that produced the committed 4-body result. The sampler loop is
copied from E3 and validated against e3.run before the long run, because the 40,000-sweep
attempt was killed at 50 minutes with no checkpoint and lost its work.

Pre-registered, with one recorded deviation.

Hypothesis
  the 4-body rate at n=128 is limited by the 5,000-sweep budget.

Prediction if artifact
  p(hit by 20,000) is at least 0.03 (three times the 5,000-sweep rate), with substantial
  first-hit mass after sweep 5,000.

Prediction if the arity effect is real
  p(hit by 20,000) stays near 0.01-0.02.

Falsifier of the artifact hypothesis
  p(hit by 20,000) < 0.02.

Deviation from the pre-registration
  The registered horizon was 40,000. That run was killed by a 50-minute wall-clock limit
  before it wrote anything. This run uses 20,000 sweeps, which is 4x the original budget,
  and writes partial results every 2,500 sweeps. If the rate moves, a longer run follows.

Decision rule
  artifact confirmed -> the arity ladder must be re-run at matched effective horizon.
  artifact rejected   -> the 4-body point survives 4x the original budget; report the control.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHECKPOINTS = (1000, 2000, 5000, 10000, 20000, 40000, 80000)


def load_e3():
    spec = importlib.util.spec_from_file_location("e3", HERE / "E3_4BODY_energy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gf2_rank(n, triples):
    rows = []
    for q in triples:
        r = 0
        for i in q:
            r ^= 1 << i
        rows.append(r)
    rank = 0
    for col in range(n):
        bit = 1 << col
        piv = next((r for r in range(rank, len(rows)) if rows[r] & bit), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        for r in range(len(rows)):
            if r != rank and rows[r] & bit:
                rows[r] ^= rows[rank]
        rank += 1
    return rank


def run_checkpointed(e3, T, seed, sweeps, chains, out_path):
    """E3's arm-S clause-energy loop, with the hit array written every 2,500 sweeps."""
    rng = np.random.default_rng(seed)
    v = rng.uniform(-0.01, 0.01, (chains, e3.N))
    hit = np.full(chains, -1, dtype=np.int64)

    def dump(done):
        out = {"n": e3.N, "constraints": len(e3.TRIPLES), "arm": "S",
               "energy": "clause", "T": T, "chains": chains, "seed": seed,
               "sweeps_completed": done, "sweeps_requested": sweeps,
               "hit_times": [int(x) for x in hit]}
        out_path.write_text(json.dumps(out, indent=2))

    for sweep in range(sweeps):
        for i in range(e3.N):
            cidx = e3.CONS_OF_VAR[i]
            old = e3.E_clause_subset(v, cidx)
            save = v[:, i].copy()
            flip = rng.random(chains) < 0.5
            g = np.clip(save + 0.5 * rng.standard_normal(chains), -1.0, 1.0)
            prop = np.where(flip, -save, g)
            v[:, i] = prop
            dE = e3.E_clause_subset(v, cidx) - old
            acc = rng.random(chains) < np.exp(-np.clip(dE, 0.0, None) / T)
            v[:, i] = np.where(acc, prop, save)
        good = e3.accepted(v)
        new = good & (hit < 0)
        hit[new] = sweep  # E3 records the 0-based sweep index
        if (sweep + 1) % 2500 == 0 or (hit >= 0).all():
            dump(sweep + 1)
        if (hit >= 0).all():
            break
    dump(sweeps)
    return hit


def validate_loop(e3):
    """The copied loop must reproduce e3.run exactly on a short identical run."""
    old_chains, old_sweeps = e3.CHAINS, e3.SWEEPS
    try:
        e3.CHAINS, e3.SWEEPS = 10, 50
        ref = e3.run("clause", 0.2, 12345, True)
        mine = run_checkpointed(e3, 0.2, 12345, 50, 10, HERE / ".e6_validate.json")
    finally:
        e3.CHAINS, e3.SWEEPS = old_chains, old_sweeps
    assert np.array_equal(ref, mine), (
        f"copied loop diverges from e3.run: ref {ref.tolist()} mine {mine.tolist()}")
    (HERE / ".e6_validate.json").unlink(missing_ok=True)
    print("loop validation: copied loop reproduces e3.run exactly on 10 chains x 50 sweeps")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", type=int, default=200)
    ap.add_argument("--sweeps", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--T", type=float, default=0.2)
    a = ap.parse_args()

    e3 = load_e3()
    rank = gf2_rank(e3.N, e3.TRIPLES)
    print(f"n={e3.N}, {len(e3.TRIPLES)} 4-body constraints, GF(2) rank {rank}, "
          f"{2 ** (e3.N - rank)} solutions")
    assert e3.N - rank == 1, "expected exactly 2 solutions"

    validate_loop(e3)

    print(f"arm S, T={a.T}, {a.chains} chains, {a.sweeps} sweeps, clause energy")
    partial = HERE / "E6_horizon_4body_partial.json"
    hit = run_checkpointed(e3, a.T, a.seed, a.sweeps, a.chains, partial)
    ok = hit >= 0
    print(f"\n{'horizon':>8} {'solved':>10} {'p':>7} {'95% CI':>15}")
    rows = []
    for h in CHECKPOINTS:
        if h > a.sweeps:
            continue
        k = int((ok & (hit <= h)).sum())
        p = k / a.chains
        lo = max(0.0, p - 1.96 * np.sqrt(p * (1 - p) / a.chains))
        hi = min(1.0, p + 1.96 * np.sqrt(p * (1 - p) / a.chains))
        rows.append({"horizon": h, "solved": k, "chains": a.chains, "p": p,
                     "ci95": [lo, hi]})
        print(f"{h:>8} {k:>4}/{a.chains:<5} {p:>7.3f} [{lo:.3f},{hi:.3f}]")

    late = int((ok & (hit > 5000)).sum())
    print(f"\nfirst hits after sweep 5000: {late}/{a.chains} = {late / a.chains:.3f}")
    if ok.any():
        print(f"median first-hit sweep (among hits): {int(np.median(hit[ok]))}")

    out = {"n": e3.N, "constraints": len(e3.TRIPLES), "rank": rank,
           "solutions": 2 ** (e3.N - rank), "arm": "S", "energy": "clause",
           "T": a.T, "chains": a.chains, "sweeps": a.sweeps, "seed": a.seed,
           "rows": rows, "late_hits": late,
           "median_hit": int(np.median(hit[ok])) if ok.any() else None,
           "hit_times": [int(x) for x in hit]}
    tag = f"n{e3.N}_s{a.sweeps}"
    (HERE / f"E6_horizon_{tag}.json").write_text(json.dumps(out, indent=2))
    partial.unlink(missing_ok=True)
    print(f"\nwrote E6_horizon_{tag}.json")


if __name__ == "__main__":
    main()
