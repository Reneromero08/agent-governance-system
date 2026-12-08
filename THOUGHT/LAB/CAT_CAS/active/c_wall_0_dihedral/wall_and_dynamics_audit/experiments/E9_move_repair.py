"""E9: move repair at 4-body.

FRAME: calibration

Pre-registered in goals/PREREGISTRATION_MOVE_REPAIR.md, committed before any chain ran.

Arms:
  signflip   E3's arm S, 400 chains, clause energy, T=0.2
  blockB     systematic scan over n/B contiguous blocks; flip all B signs; Metropolis
             on the union of constraints touching the block
  defect     per-site defect; flip the three-site neighbourhood of each chain's
             maximum-defect site; 10 percent random single-site perturbation. A
             state-dependent heuristic, not a reversible sampler.
  pt         parallel tempering, 100 chains at each of T in {0.1,0.2,0.4,0.8},
             sign-flip sweeps, swaps every 100 sweeps

The sign-flip loop is validated against e3.run before the long run. The other arms have
no exact reference; their 5,000-sweep checkpoint is compared to the baseline.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHECKPOINTS = (2500, 5000, 10000, 20000)
SPROP = 0.5  # E3's arm S Gaussian component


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


def dump(path, arm, e3, T, chains, seed, done, requested, hit, extra=None):
    out = {"n": e3.N, "constraints": len(e3.TRIPLES), "arm": arm,
           "energy": "clause", "T": T, "chains": chains, "seed": seed,
           "sweeps_completed": done, "sweeps_requested": requested,
           "hit_times": [int(x) for x in hit]}
    if extra:
        out.update(extra)
    path.write_text(json.dumps(out, indent=2))


def run_signflip(e3, T, seed, sweeps, chains, out_path):
    rng = np.random.default_rng(seed)
    v = rng.uniform(-0.01, 0.01, (chains, e3.N))
    hit = np.full(chains, -1, dtype=np.int64)
    for sweep in range(sweeps):
        for i in range(e3.N):
            cidx = e3.CONS_OF_VAR[i]
            old = e3.E_clause_subset(v, cidx)
            save = v[:, i].copy()
            flip = rng.random(chains) < 0.5
            g = np.clip(save + SPROP * rng.standard_normal(chains), -1.0, 1.0)
            prop = np.where(flip, -save, g)
            v[:, i] = prop
            dE = e3.E_clause_subset(v, cidx) - old
            acc = rng.random(chains) < np.exp(-np.clip(dE, 0.0, None) / T)
            v[:, i] = np.where(acc, prop, save)
        good = e3.accepted(v)
        new = good & (hit < 0)
        hit[new] = sweep
        if (sweep + 1) % 2500 == 0 or (hit >= 0).all():
            dump(out_path, "signflip", e3, T, chains, seed, sweep + 1, sweeps, hit)
        if (hit >= 0).all():
            break
    dump(out_path, "signflip", e3, T, chains, seed, sweeps, sweeps, hit)
    return hit


def validate_signflip(e3):
    old_chains, old_sweeps = e3.CHAINS, e3.SWEEPS
    try:
        e3.CHAINS, e3.SWEEPS = 10, 50
        ref = e3.run("clause", 0.2, 12345, True)
        mine = run_signflip(e3, 0.2, 12345, 50, 10, HERE / ".e9_validate.json")
    finally:
        e3.CHAINS, e3.SWEEPS = old_chains, old_sweeps
    assert np.array_equal(ref, mine), "sign-flip loop diverges from e3.run"
    (HERE / ".e9_validate.json").unlink(missing_ok=True)
    print("validation: sign-flip loop reproduces e3.run exactly")


def block_plan(e3, b):
    blocks = [list(range(s, min(s + b, e3.N))) for s in range(0, e3.N, b)]
    cons = [sorted({ci for i in blk for ci in e3.CONS_OF_VAR[i]}) for blk in blocks]
    return blocks, cons


def run_block(e3, T, seed, sweeps, chains, b, out_path):
    rng = np.random.default_rng(seed)
    v = rng.uniform(-0.01, 0.01, (chains, e3.N))
    hit = np.full(chains, -1, dtype=np.int64)
    blocks, cons = block_plan(e3, b)
    for sweep in range(sweeps):
        for blk, cidx in zip(blocks, cons):
            old = e3.E_clause_subset(v, cidx)
            save = v[:, blk].copy()
            v[:, blk] = -v[:, blk]
            dE = e3.E_clause_subset(v, cidx) - old
            acc = rng.random(chains) < np.exp(-np.clip(dE, 0.0, None) / T)
            v[:, blk] = np.where(acc[:, None], -save, save)
        good = e3.accepted(v)
        new = good & (hit < 0)
        hit[new] = sweep
        if (sweep + 1) % 2500 == 0 or (hit >= 0).all():
            dump(out_path, f"block{b}", e3, T, chains, seed, sweep + 1, sweeps, hit,
                 {"block": b})
        if (hit >= 0).all():
            break
    dump(out_path, f"block{b}", e3, T, chains, seed, sweeps, sweeps, hit, {"block": b})
    return hit


def site_defects(e3, v, chains):
    d = np.zeros((chains, e3.N))
    for ci, q in enumerate(e3.TRIPLES):
        p = np.zeros(chains)
        for cl in e3.CLAUSES[ci]:
            p += e3.clause_penalty(v, cl)
        for i in q:
            d[:, i] += p
    return d


def run_defect(e3, T, seed, sweeps, chains, perturb, out_path):
    rng = np.random.default_rng(seed)
    v = rng.uniform(-0.01, 0.01, (chains, e3.N))
    hit = np.full(chains, -1, dtype=np.int64)
    rows = np.arange(chains)
    idx = rng.integers(0, e3.N, chains)
    for sweep in range(sweeps):
        if sweep % 5 == 0:
            d = site_defects(e3, v, chains)
            idx = np.argmax(d, axis=1)
        for off in (-1, 0, 1):
            cols = (idx + off) % e3.N
            v[rows, cols] = -v[rows, cols]
        rand = rng.random(chains) < perturb
        if rand.any():
            ridx = rng.integers(0, e3.N, int(rand.sum()))
            v[rows[rand], ridx] = -v[rows[rand], ridx]
        good = e3.accepted(v)
        new = good & (hit < 0)
        hit[new] = sweep
        if (sweep + 1) % 2500 == 0 or (hit >= 0).all():
            dump(out_path, "defect", e3, T, chains, seed, sweep + 1, sweeps, hit,
                 {"perturb": perturb})
        if (hit >= 0).all():
            break
    dump(out_path, "defect", e3, T, chains, seed, sweeps, sweeps, hit,
         {"perturb": perturb})
    return hit


def total_energy(e3, v):
    return e3.E_clause_subset(v, list(range(len(e3.TRIPLES))))


def run_pt(e3, temps, seed, sweeps, chains, swap_every, out_path):
    n_t = len(temps)
    cpt = chains // n_t
    rng = np.random.default_rng(seed)
    v = rng.uniform(-0.01, 0.01, (n_t, cpt, e3.N))
    ids = np.arange(n_t * cpt).reshape(n_t, cpt)
    hit = np.full(n_t * cpt, -1, dtype=np.int64)
    betas = 1.0 / np.asarray(temps)
    for sweep in range(sweeps):
        for t in range(n_t):
            for i in range(e3.N):
                cidx = e3.CONS_OF_VAR[i]
                old = e3.E_clause_subset(v[t], cidx)
                save = v[t][:, i].copy()
                flip = rng.random(cpt) < 0.5
                g = np.clip(save + SPROP * rng.standard_normal(cpt), -1.0, 1.0)
                prop = np.where(flip, -save, g)
                v[t][:, i] = prop
                dE = e3.E_clause_subset(v[t], cidx) - old
                acc = rng.random(cpt) < np.exp(-np.clip(dE, 0.0, None) / temps[t])
                v[t][:, i] = np.where(acc, prop, save)
        for t in range(n_t):
            good = e3.accepted(v[t])
            for j in range(cpt):
                if good[j] and hit[ids[t, j]] < 0:
                    hit[ids[t, j]] = sweep
        if (sweep + 1) % swap_every == 0:
            for k in range(n_t - 1):
                e_k = total_energy(e3, v[k])
                e_k1 = total_energy(e3, v[k + 1])
                log_a = (betas[k] - betas[k + 1]) * (e_k - e_k1)
                acc = np.log(rng.random(cpt)) < log_a
                if acc.any():
                    j = np.where(acc)[0]
                    v[k][j], v[k + 1][j] = v[k + 1][j].copy(), v[k][j].copy()
                    ids[k][j], ids[k + 1][j] = ids[k + 1][j], ids[k][j]
        if (sweep + 1) % 2500 == 0 or (hit >= 0).all():
            dump(out_path, "pt", e3, temps[0], n_t * cpt, seed, sweep + 1, sweeps, hit,
                 {"temps": list(temps), "swap_every": swap_every})
        if (hit >= 0).all():
            break
    dump(out_path, "pt", e3, temps[0], n_t * cpt, seed, sweeps, sweeps, hit,
         {"temps": list(temps), "swap_every": swap_every})
    return hit


def run_ptv(e3, temps, seed, sweeps, chains, swap_every, out_path):
    """Vectorized parallel tempering: one 400-chain array with a per-chain temperature.

    Same algorithm as run_pt (100 chains at each temperature, swaps every swap_every
    sweeps), but the four temperature groups are updated in one array so the Python loop
    count matches the sign-flip arm. The RNG order differs from run_pt, which is recorded.
    """
    n_t = len(temps)
    cpt = chains // n_t
    rng = np.random.default_rng(seed)
    v = rng.uniform(-0.01, 0.01, (chains, e3.N))
    tvec = np.repeat(np.asarray(temps, dtype=float), cpt)
    ids = np.arange(chains)
    hit = np.full(chains, -1, dtype=np.int64)

    for sweep in range(sweeps):
        for i in range(e3.N):
            cidx = e3.CONS_OF_VAR[i]
            old = e3.E_clause_subset(v, cidx)
            save = v[:, i].copy()
            flip = rng.random(chains) < 0.5
            g = np.clip(save + SPROP * rng.standard_normal(chains), -1.0, 1.0)
            prop = np.where(flip, -save, g)
            v[:, i] = prop
            dE = e3.E_clause_subset(v, cidx) - old
            acc = rng.random(chains) < np.exp(-np.clip(dE, 0.0, None) / tvec)
            v[:, i] = np.where(acc, prop, save)
        good = e3.accepted(v)
        new = good & (hit[ids] < 0)
        if new.any():
            hit[ids[new]] = sweep
        if (sweep + 1) % swap_every == 0:
            for k in range(n_t - 1):
                rk = np.arange(k * cpt, (k + 1) * cpt)
                rk1 = np.arange((k + 1) * cpt, (k + 2) * cpt)
                e_k = e3.E_clause_subset(v[rk], list(range(len(e3.TRIPLES))))
                e_k1 = e3.E_clause_subset(v[rk1], list(range(len(e3.TRIPLES))))
                log_a = (1.0 / temps[k] - 1.0 / temps[k + 1]) * (e_k - e_k1)
                acc = np.log(rng.random(cpt)) < log_a
                j = np.where(acc)[0]
                if len(j):
                    a_rows, b_rows = rk[j], rk1[j]
                    tmp_v = v[a_rows].copy()
                    v[a_rows] = v[b_rows]
                    v[b_rows] = tmp_v
                    tmp_id = ids[a_rows].copy()
                    ids[a_rows] = ids[b_rows]
                    ids[b_rows] = tmp_id
        if (sweep + 1) % 2500 == 0 or (hit >= 0).all():
            dump(out_path, "ptv", e3, temps[0], chains, seed, sweep + 1, sweeps, hit,
                 {"temps": list(temps), "swap_every": swap_every})
        if (hit >= 0).all():
            break
    dump(out_path, "ptv", e3, temps[0], chains, seed, sweeps, sweeps, hit,
         {"temps": list(temps), "swap_every": swap_every})
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True,
                    choices=["signflip", "block2", "block4", "block8", "defect", "pt",
                             "ptv"])
    ap.add_argument("--chains", type=int, default=400)
    ap.add_argument("--sweeps", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--T", type=float, default=0.2)
    ap.add_argument("--perturb", type=float, default=0.1)
    ap.add_argument("--swap-every", type=int, default=100)
    a = ap.parse_args()

    e3 = load_e3()
    rank = gf2_rank(e3.N, e3.TRIPLES)
    print(f"n={e3.N}, {len(e3.TRIPLES)} constraints, GF(2) rank {rank}, "
          f"{2 ** (e3.N - rank)} solutions")
    assert e3.N - rank == 1
    validate_signflip(e3)

    suffix = a.arm.replace("block", "b")
    out_path = HERE / f"E9_{suffix}_n128_s{a.sweeps}.json"
    print(f"arm={a.arm}, T={a.T}, {a.chains} chains, {a.sweeps} sweeps, seed {a.seed}")
    if a.arm == "signflip":
        hit = run_signflip(e3, a.T, a.seed, a.sweeps, a.chains, out_path)
    elif a.arm.startswith("block"):
        b = int(a.arm[5:])
        hit = run_block(e3, a.T, a.seed, a.sweeps, a.chains, b, out_path)
    elif a.arm == "defect":
        hit = run_defect(e3, a.T, a.seed, a.sweeps, a.chains, a.perturb, out_path)
    elif a.arm == "pt":
        hit = run_pt(e3, (0.1, 0.2, 0.4, 0.8), a.seed, a.sweeps, a.chains,
                     a.swap_every, out_path)
    else:
        hit = run_ptv(e3, (0.1, 0.2, 0.4, 0.8), a.seed, a.sweeps, a.chains,
                      a.swap_every, out_path)

    ok = hit >= 0
    print(f"\n{'horizon':>8} {'solved':>10} {'p':>7}")
    for h in CHECKPOINTS:
        if h > a.sweeps:
            continue
        k = int((ok & (hit <= h)).sum())
        print(f"{h:>8} {k:>4}/{len(hit):<5} {k / len(hit):>7.3f}")
    print(f"\nwrote {out_path.name}")


if __name__ == "__main__":
    main()
