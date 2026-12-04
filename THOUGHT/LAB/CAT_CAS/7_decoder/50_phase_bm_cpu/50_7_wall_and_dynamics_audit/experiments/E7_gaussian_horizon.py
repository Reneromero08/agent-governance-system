"""E7: does the Gaussian arm solve at a long horizon?

FRAME: calibration

The energy ablation says Gaussian proposals fail at 5,000 sweeps while sign flips succeed.
That is the paper's central "update rule, not energy" claim, and it was measured at a fixed
budget. If the Gaussian arm rises at 40,000 sweeps, the claim is a mixing-time difference
rather than a qualitative one.

Construction and sampler are imported from E_3BODY_energy.py, so the instance and the
proposal match the committed 3-body result. The loop is copied with checkpointing and
validated against e3b.run before the long run.

Pre-registered.

Hypothesis
  the Gaussian arm's 0/200 at 5,000 sweeps is a horizon effect.

Prediction if artifact
  p(hit by 40,000) is at least 0.05, with substantial first-hit mass after sweep 5,000.

Prediction if the update-rule effect is qualitative
  p(hit by 40,000) stays at 0 or near 0.

Falsifier of the artifact hypothesis
  p(hit by 40,000) < 0.02.

Decision rule
  artifact confirmed -> "update rule, not energy" becomes a mixing-time claim; rewrite
                       the negative paper's central sentence.
  artifact rejected   -> the qualitative claim survives an 8x budget; report the control.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHECKPOINTS = (1000, 2000, 5000, 10000, 20000, 40000, 80000)


def load_e3b():
    spec = importlib.util.spec_from_file_location("e3b", HERE / "E_3BODY_energy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_checkpointed(e3b, T, seed, sweeps, chains, out_path, energy="clause"):
    """E_3BODY_energy.run with signflip=False, plus a checkpoint every 2,500 sweeps."""
    rng = np.random.default_rng(seed)
    v = rng.uniform(-0.01, 0.01, (chains, e3b.N))
    hit = np.full(chains, -1, dtype=np.int64)
    f = e3b.E_clause_subset if energy == "clause" else e3b.E_triple_subset

    def dump(done):
        out = {"n": e3b.N, "constraints": len(e3b.TRIPLES), "arm": "G",
               "energy": energy, "T": T, "chains": chains, "seed": seed,
               "sweeps_completed": done, "sweeps_requested": sweeps,
               "hit_times": [int(x) for x in hit]}
        out_path.write_text(json.dumps(out, indent=2))

    for sweep in range(sweeps):
        for i in range(e3b.N):
            cidx = e3b.CONS_OF_VAR[i]
            old = f(v, cidx)
            save = v[:, i].copy()
            prop = np.clip(save + e3b.PROP_SD * rng.standard_normal(chains), -1.0, 1.0)
            v[:, i] = prop
            dE = f(v, cidx) - old
            acc = rng.random(chains) < np.exp(-np.clip(dE, 0.0, None) / T)
            v[:, i] = np.where(acc, prop, save)
        good = e3b.accepted(v)
        new = good & (hit < 0)
        hit[new] = sweep  # e3b records the 0-based sweep index
        if (sweep + 1) % 2500 == 0 or (hit >= 0).all():
            dump(sweep + 1)
        if (hit >= 0).all():
            break
    dump(sweeps)
    return hit


def validate_loop(e3b):
    old_chains, old_sweeps = e3b.CHAINS, e3b.SWEEPS
    try:
        e3b.CHAINS, e3b.SWEEPS = 10, 50
        ref = e3b.run("clause", 0.2, 12345, False)[0]  # run returns (hit, v, rate)
        mine = run_checkpointed(e3b, 0.2, 12345, 50, 10, HERE / ".e7_validate.json")
    finally:
        e3b.CHAINS, e3b.SWEEPS = old_chains, old_sweeps
    assert np.array_equal(ref, mine), (
        f"copied loop diverges from e3b.run: ref {ref.tolist()} mine {mine.tolist()}")
    (HERE / ".e7_validate.json").unlink(missing_ok=True)
    print("loop validation: copied Gaussian loop reproduces e3b.run exactly")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", type=int, default=200)
    ap.add_argument("--sweeps", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--T", type=float, default=0.2)
    ap.add_argument("--energy", choices=["clause", "triple"], default="clause")
    a = ap.parse_args()

    e3b = load_e3b()
    print(f"n={e3b.N}, {len(e3b.TRIPLES)} 3-XOR constraints, arm G, energy {a.energy}")
    validate_loop(e3b)

    print(f"T={a.T}, {a.chains} chains, {a.sweeps} sweeps")
    partial = HERE / "E7_gaussian_partial.json"
    hit = run_checkpointed(e3b, a.T, a.seed, a.sweeps, a.chains, partial, a.energy)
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

    out = {"n": e3b.N, "constraints": len(e3b.TRIPLES), "arm": "G",
           "energy": a.energy, "T": a.T, "chains": a.chains, "sweeps": a.sweeps,
           "seed": a.seed, "rows": rows, "late_hits": late,
           "median_hit": int(np.median(hit[ok])) if ok.any() else None,
           "hit_times": [int(x) for x in hit]}
    tag = f"{a.energy}_n{e3b.N}_s{a.sweeps}"
    (HERE / f"E7_gaussian_{tag}.json").write_text(json.dumps(out, indent=2))
    partial.unlink(missing_ok=True)
    print(f"\nwrote E7_gaussian_{tag}.json")


if __name__ == "__main__":
    main()
