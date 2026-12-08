"""E8: does the Gaussian arm stay at zero at 4-body?

FRAME: calibration

E7 showed the Gaussian arm reaches only 0.010 at 3-body, n=126, 40,000 sweeps, against
0.620 for sign flips. This asks the same question at 4-body: if the Gaussian arm stays at
zero while sign flips reach 0.025 at 20,000, the update-rule effect is arity-independent;
if it rises, the update-rule effect is arity-dependent too.

Construction imported from E3_4BODY_energy.py. The loop is copied with checkpointing and
validated against e3.run before the long run.

Pre-registered.

Hypothesis
  the Gaussian arm is at or near zero at 4-body, n=128, 20,000 sweeps.

Prediction if arity-independent
  p(hit by 20,000) <= 0.01.

Prediction if arity-dependent
  p(hit by 20,000) >= 0.03.

Falsifier of arity-independence
  p(hit by 20,000) >= 0.03.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHECKPOINTS = (1000, 2000, 5000, 10000, 20000, 40000)


def load_e3():
    spec = importlib.util.spec_from_file_location("e3", HERE / "E3_4BODY_energy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_checkpointed(e3, T, seed, sweeps, chains, out_path):
    rng = np.random.default_rng(seed)
    v = rng.uniform(-0.01, 0.01, (chains, e3.N))
    hit = np.full(chains, -1, dtype=np.int64)

    def dump(done):
        out = {"n": e3.N, "constraints": len(e3.TRIPLES), "arm": "G",
               "energy": "clause", "T": T, "chains": chains, "seed": seed,
               "sweeps_completed": done, "sweeps_requested": sweeps,
               "hit_times": [int(x) for x in hit]}
        out_path.write_text(json.dumps(out, indent=2))

    for sweep in range(sweeps):
        for i in range(e3.N):
            cidx = e3.CONS_OF_VAR[i]
            old = e3.E_clause_subset(v, cidx)
            save = v[:, i].copy()
            prop = np.clip(save + e3.PROP_SD * rng.standard_normal(chains), -1.0, 1.0)
            v[:, i] = prop
            dE = e3.E_clause_subset(v, cidx) - old
            acc = rng.random(chains) < np.exp(-np.clip(dE, 0.0, None) / T)
            v[:, i] = np.where(acc, prop, save)
        good = e3.accepted(v)
        new = good & (hit < 0)
        hit[new] = sweep
        if (sweep + 1) % 2500 == 0 or (hit >= 0).all():
            dump(sweep + 1)
        if (hit >= 0).all():
            break
    dump(sweeps)
    return hit


def validate_loop(e3):
    old_chains, old_sweeps = e3.CHAINS, e3.SWEEPS
    try:
        e3.CHAINS, e3.SWEEPS = 10, 50
        ref = e3.run("clause", 0.2, 12345, False)  # E3 returns the hit array
        mine = run_checkpointed(e3, 0.2, 12345, 50, 10, HERE / ".e8_validate.json")
    finally:
        e3.CHAINS, e3.SWEEPS = old_chains, old_sweeps
    assert np.array_equal(ref, mine), "copied loop diverges from e3.run"
    (HERE / ".e8_validate.json").unlink(missing_ok=True)
    print("loop validation: copied Gaussian loop reproduces e3.run exactly")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", type=int, default=200)
    ap.add_argument("--sweeps", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--T", type=float, default=0.2)
    a = ap.parse_args()

    e3 = load_e3()
    print(f"n={e3.N}, {len(e3.TRIPLES)} 4-body constraints, arm G, clause energy")
    validate_loop(e3)

    print(f"T={a.T}, {a.chains} chains, {a.sweeps} sweeps")
    partial = HERE / "E8_4body_gaussian_partial.json"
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

    out = {"n": e3.N, "constraints": len(e3.TRIPLES), "arm": "G", "energy": "clause",
           "T": a.T, "chains": a.chains, "sweeps": a.sweeps, "seed": a.seed,
           "rows": rows, "hit_times": [int(x) for x in hit]}
    tag = f"n{e3.N}_s{a.sweeps}"
    (HERE / f"E8_gaussian_4body_{tag}.json").write_text(json.dumps(out, indent=2))
    partial.unlink(missing_ok=True)
    print(f"\nwrote E8_gaussian_4body_{tag}.json")


if __name__ == "__main__":
    main()
