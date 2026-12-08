"""E2: stochastic versus deterministic on the bare cycle. Pre-registered.

FRAME: calibration

Arm A  thrml 0.1.4 block Gibbs on the ferromagnetic ring (J=+1, consistent with
       the XOR charges). Even/odd checkerboard blocks. beta grid.
Arm B  Langevin-ised clause flow on the SAME instance and the SAME clause energy:
       v <- clip(step(v) + sqrt(2*T*h) * xi). This arm matters more than arm A
       because it perturbs the actual clause energy rather than a quadratic
       surrogate.

Pre-registered decision rule:
  sampler succeeds, ODE fails  -> deterministic-flow artifact, fix is noise
  sampler also stalls          -> genuine local-dynamics obstruction

ODE reference on this instance, from E1: 1/20 at init scale 0.01, 0/20 at 0.1 and
0.5, with max-violation growing to ~0.80 and voltage variance to ~0.9. The ODE
converges to a spurious frozen attractor.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E2_stochastic.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

# --- CAT_CAS post-refactor path resolver (Pass 2) ---
def _cat_cas_paths():
    for _p in Path(__file__).resolve().parents:
        if _p.name == 'CAT_CAS' and (_p / '_lib' / 'paths.py').is_file():
            if str(_p) not in sys.path:
                sys.path.insert(0, str(_p))
            break
    from _lib.paths import cat_cas_root as _cc_root, repo_root as _repo_root, resolve_path as _resolve_path
    return _cc_root, _repo_root, _resolve_path
_cc_root, _repo_root, _resolve_path = _cat_cas_paths()


HERE = Path(__file__).resolve().parent
REPO = _repo_root()
sys.path.insert(0, str(HERE))
sys.path.insert(
    0,
    str(REPO) + "/"
    "THOUGHT/LAB/CAT_CAS/baselines/b08_phase_bm_reference/phase6_construct_terminus/"
    "14_noncollapse_frontier",
)

from vector_flow import VecParams, arrays, accepts, max_violation, step  # noqa: E402
from constraint_relational_trace_v1.constraint_holo import ConstraintHolo  # noqa: E402
from constraint_relational_trace_v1.structured_clause_families import (  # noqa: E402
    xor_edge_clauses,
)

N = 128
H = 0.002
T_MAX = 600.0
SEEDS = 20


def bare_cycle(n):
    edges = [(i, (i + 1) % n) for i in range(n)]
    holo = ConstraintHolo.build(
        tuple(f"x{i}" for i in range(n)),
        tuple(c for a, b in edges for c in xor_edge_clauses(f"x{a}", f"x{b}", 0)),
    )
    return holo, edges


def wilson(k, m, z=1.959963985):
    if m == 0:
        return 0.0, 1.0
    pp = k / m
    d = 1 + z * z / m
    c = (pp + z * z / (2 * m)) / d
    hw = z * math.sqrt(pp * (1 - pp) / m + z * z / (4 * m * m)) / d
    return max(0.0, c - hw), min(1.0, c + hw)


def arm_a_thrml(betas, seeds):
    import jax
    import jax.numpy as jnp
    from thrml import Block, SamplingSchedule, SpinNode, sample_states
    from thrml.models import IsingEBM, IsingSamplingProgram

    nodes = [SpinNode() for _ in range(N)]
    edges = [(nodes[i], nodes[(i + 1) % N]) for i in range(N)]
    biases = jnp.zeros((N,), dtype=jnp.float32)
    weights = jnp.ones((N,), dtype=jnp.float32)
    even = Block([nodes[i] for i in range(0, N, 2)])
    odd = Block([nodes[i] for i in range(1, N, 2)])

    out = []
    print(f"  arm A: thrml block Gibbs, J=+1 ring, even/odd blocks, "
          f"4000 sweeps, {seeds} seeds", flush=True)
    print(f"  {'beta':>6} {'T':>6} {'ground-frac':>12} {'TTS median':>11} "
          f"{'TTS p90':>8} {'seeds reaching':>14}", flush=True)
    for beta in betas:
        ebm = IsingEBM(nodes, edges, biases, weights,
                       jnp.array(float(beta), dtype=jnp.float32))
        prog = IsingSamplingProgram(ebm, [even, odd], [])
        sched = SamplingSchedule(n_warmup=0, n_samples=4000, steps_per_sample=1)
        tts, fracs = [], []
        for s in range(seeds):
            init = [jnp.zeros((N // 2,), dtype=jnp.bool_),
                    jnp.zeros((N // 2,), dtype=jnp.bool_)]
            res = sample_states(jax.random.PRNGKey(9000 + s), prog, sched,
                                init, [], [even, odd])
            ev = np.asarray(res[0])
            od = np.asarray(res[1])
            full = np.zeros((ev.shape[0], N), dtype=bool)
            full[:, 0::2] = ev
            full[:, 1::2] = od
            ground = (full.all(axis=1)) | (~full.any(axis=1))
            fracs.append(float(ground.mean()))
            hit = np.flatnonzero(ground)
            tts.append(int(hit[0]) + 1 if hit.size else None)
        ok = [t for t in tts if t is not None]
        med = float(np.median(ok)) if ok else None
        p90 = float(np.percentile(ok, 90)) if ok else None
        print(f"  {beta:>6.2f} {1/beta:>6.2f} {np.mean(fracs):>12.3f} "
              f"{(f'{med:.0f}' if med else '-'):>11} "
              f"{(f'{p90:.0f}' if p90 else '-'):>8} "
              f"{len(ok):>3}/{seeds:<10}", flush=True)
        out.append({"beta": beta, "T": 1 / beta,
                    "ground_frac_mean": float(np.mean(fracs)),
                    "tts_median": med, "tts_p90": p90,
                    "reached": len(ok), "n": seeds})
    return out


def arm_b_langevin(ts, seeds):
    holo, _edges = bare_cycle(N)
    idx, sgn = arrays(holo)
    p = VecParams()
    cap = int(T_MAX / H)
    out = []
    print(f"\n  arm B: Langevin on the clause flow, {seeds} seeds, T_MAX={T_MAX}",
          flush=True)
    print(f"  {'T':>10} {'sigma':>9} {'solved':>8} {'p':>6} {'95% CI':>14} "
          f"{'maxviol(end)':>13}", flush=True)
    for T in ts:
        sig = math.sqrt(2.0 * T * H)
        oks, ends = [], []
        for s in range(seeds):
            rng = np.random.default_rng(500000 + 977 * s)
            v = rng.uniform(-0.01, 0.01, N)
            sh = np.ones(len(holo.clauses))
            lo = np.ones(len(holo.clauses))
            solved = False
            for _k in range(cap + 1):
                if max_violation(idx, sgn, v) < 0.5 and accepts(idx, sgn, v):
                    solved = True
                    break
                v, sh, lo = step(idx, sgn, v, sh, lo, p, H)
                v = np.clip(v + sig * rng.standard_normal(N), -1.0, 1.0)
            oks.append(solved)
            ends.append(max_violation(idx, sgn, v))
        k = sum(oks)
        lo_, hi_ = wilson(k, len(oks))
        print(f"  {T:>10.1e} {sig:>9.2e} {k:>3}/{len(oks):<3} {k/len(oks):>6.2f} "
              f"[{lo_:.2f},{hi_:.2f}] {np.mean(ends):>13.4f}", flush=True)
        out.append({"T": T, "sigma": sig, "solved": k, "n": len(oks),
                    "ci95": [lo_, hi_],
                    "maxviol_end_mean": float(np.mean(ends))})
    return out


def main():
    res = {"n": N, "object": "bare cycle, degree 2, 2 solutions",
           "ode_reference": "1/20 at s=0.01, 0/20 at s=0.1 and 0.5"}
    print("=== E2a: thrml block Gibbs ===", flush=True)
    res["arm_a"] = arm_a_thrml((0.5, 1.0, 2.0, 4.0), SEEDS)
    print("\n=== E2b: Langevin on the clause flow ===", flush=True)
    res["arm_b"] = arm_b_langevin((5e-5, 2e-4, 1e-3), SEEDS)
    (HERE / "E2_stochastic_results.json").write_text(json.dumps(res, indent=2))
    print(f"\nwrote {HERE / 'E2_stochastic_results.json'}")


if __name__ == "__main__":
    main()
