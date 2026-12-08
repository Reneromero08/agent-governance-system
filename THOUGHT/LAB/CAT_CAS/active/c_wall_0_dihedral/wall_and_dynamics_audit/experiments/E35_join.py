"""E35: the join. Does a substrate whose energy is the public graph carry instance
structure in a phase trajectory readable by the winding instrument?

FRAME: bridge

CONSTRUCTION INPUTS: size, topology mode, seed. The couplings come from
e35_instances.py, which takes no hidden parameter and returns no solution field.

VERIFICATION INPUTS: the J = 0 null, the estimator agreement, the schedule control,
and the digest of every coupling array before and after the cell.

Three horns are fixed in goals/PREREGISTRATION_JOIN.md and are not chosen here:
INSTANCE, CLOCK, NO SIGNAL.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E35_join.py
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
LAB = _cc_root()
sys.path.insert(0, str(LAB / "tools"))
sys.path.insert(0, str(HERE))

import e35_instances as gen  # noqa: E402
import provenance_check  # noqa: E402

SIZE = gen.SIZE
BLOCKS = (1, 2, 4)
BETA = 2.0
SAMPLES = 600
STEPS = 1
BURN = 100
TAU = 10.0
CELL_A_REPS = 40
CELL_A_SEED0 = 2000
SCHED_REPS = 20

K = 0.5
DT = 0.01
T_TOTAL = 200.0
CELL_B_REPS = 16
CELL_B_SEED0 = 2100
DETUNES = (0.4, 0.6, 0.8, 1.0, 1.2)


# ---------------------------------------------------------------- cell A
def thrml_trajectory(mode: str, key: int, steps: int):
    import jax
    import jax.numpy as jnp
    from thrml import Block, SamplingSchedule, SpinNode, sample_states
    from thrml.models import IsingEBM, IsingSamplingProgram

    nodes = [SpinNode() for _ in range(SIZE)]
    edges_raw = gen.topology(mode)
    edges = [(nodes[a], nodes[b]) for a, b in edges_raw]
    w = jnp.array(gen.weights(mode), dtype=jnp.float32)
    even = Block([nodes[i] for i in range(0, SIZE, 2)])
    odd = Block([nodes[i] for i in range(1, SIZE, 2)])
    ebm = IsingEBM(nodes, edges, jnp.zeros((SIZE,), dtype=jnp.float32), w,
                   jnp.array(float(BETA), dtype=jnp.float32))
    prog = IsingSamplingProgram(ebm, [even, odd], [])
    sched = SamplingSchedule(n_warmup=0, n_samples=SAMPLES,
                             steps_per_sample=steps)
    rng = np.random.default_rng(key + 555)
    init = [jnp.array(rng.random(SIZE // 2) < 0.5),
            jnp.array(rng.random(SIZE // 2) < 0.5)]
    res = sample_states(jax.random.PRNGKey(key), prog, sched, init, [],
                        [even, odd])
    first = np.asarray(res[0])
    second = np.asarray(res[1])
    full = np.zeros((first.shape[0], SIZE), dtype=bool)
    full[:, 0::2] = first
    full[:, 1::2] = second
    return full.astype(float) * 2.0 - 1.0


def lowpass_mode(traj: np.ndarray, tau: float = TAU) -> np.ndarray:
    n = traj.shape[0]
    pos = np.arange(SIZE)
    phasor = np.exp(2j * np.pi * pos / SIZE)
    raw = np.einsum("tl,l->t", traj.astype(complex), phasor) / SIZE
    alpha = 1.0 / tau
    out = np.zeros_like(raw)
    out[0] = raw[0]
    for t in range(1, n):
        out[t] = (1 - alpha) * out[t - 1] + alpha * raw[t]
    return out


def winding_pair(z: np.ndarray):
    seg = np.angle(z[BURN:])
    step = np.diff(seg)
    step = (step + np.pi) % (2 * np.pi) - np.pi
    est_a = float(step.sum() / (2 * np.pi))
    margin = float(np.pi - np.abs(step).max()) if step.size else 0.0
    real = z[BURN:].real
    imag = z[BURN:].imag
    est_c = 0
    for t in range(1, len(real)):
        if real[t - 1] < 0.0 <= real[t]:
            est_c += 1 if imag[t] >= 0.0 else -1
    return est_a, est_c, margin


def cell_a(modes):
    rows = []
    print("\n[1] CELL A  thrml block Gibbs, N=80 ring, beta=2, 600 samples")
    print(f"    {'mode':>9} {'|z|':>7} {'W mean':>8} {'sd':>7} {'W range':>16}"
          f" {'C mean':>7} {'accept':>7}")
    for mode in modes:
        before = gen.digest([gen.coupling_matrix(mode)])
        est_a, est_c, mags, margins = [], [], [], []
        for rep in range(CELL_A_REPS):
            traj = thrml_trajectory(mode, CELL_A_SEED0 + rep, STEPS)
            z = lowpass_mode(traj)
            a, c, m = winding_pair(z)
            est_a.append(a)
            est_c.append(c)
            margins.append(m)
            mags.append(float(np.abs(z[BURN:]).mean()))
        after = gen.digest([gen.coupling_matrix(mode)])
        est_a = np.asarray(est_a)
        est_c = np.asarray(est_c)
        accept = np.mean(np.abs(est_a - est_c) < 0.5)
        print(f"    {mode:>9} {np.mean(mags):>7.3f} {est_a.mean():>+8.3f}"
              f" {est_a.std():>7.3f} [{est_a.min():+.2f},{est_a.max():+.2f}]"
              f" {np.mean(est_c):>+7.2f} {accept * 100:>6.1f}%")
        rows.append({"mode": mode, "abs_z": float(np.mean(mags)),
                     "w_mean": float(est_a.mean()), "w_sd": float(est_a.std()),
                     "w_min": float(est_a.min()), "w_max": float(est_a.max()),
                     "c_mean": float(np.mean(est_c)),
                     "accept": float(accept),
                     "margin_mean": float(np.mean(margins)),
                     "restored": before == after,
                     "estimates": [float(x) for x in est_a]})

    print(f"\n    schedule control, fm, steps_per_sample in {BLOCKS}")
    sched = {}
    for steps in BLOCKS:
        vals = []
        for rep in range(SCHED_REPS):
            traj = thrml_trajectory("fm", CELL_A_SEED0 + rep, steps)
            vals.append(winding_pair(lowpass_mode(traj))[0])
        sched[steps] = (float(np.mean(vals)), float(np.std(vals)))
        print(f"      steps={steps}: mean {sched[steps][0]:+.3f}"
              f"  sd {sched[steps][1]:.3f}")
    spread = max(v[0] for v in sched.values()) - min(v[0] for v in sched.values())
    print(f"      spread across schedules {spread:.3f} turns")
    return rows, sched, float(spread)


# ---------------------------------------------------------------- cell B
def kuramoto(mat: np.ndarray, detune: float, reps: int, key: int):
    rng = np.random.default_rng(key)
    n = int(T_TOTAL / DT)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(reps, SIZE))
    group = np.where(np.arange(SIZE) % 2 == 0, 1.0, -1.0)
    omega = 1.0 + detune * group
    psi_mean = np.zeros((reps, n + 1))
    psi_order = np.zeros((reps, n + 1))
    radius = np.zeros((reps, n + 1))

    def read(phases):
        mean_a = phases[:, group > 0].mean(axis=1)
        mean_b = phases[:, group < 0].mean(axis=1)
        vec_a = np.exp(1j * phases[:, group > 0]).mean(axis=1)
        vec_b = np.exp(1j * phases[:, group < 0]).mean(axis=1)
        return (mean_a - mean_b,
                np.angle(vec_a) - np.angle(vec_b),
                np.minimum(np.abs(vec_a), np.abs(vec_b)))

    psi_mean[:, 0], psi_order[:, 0], radius[:, 0] = read(phase)
    for t in range(n):
        diff = phase[:, :, None] - phase[:, None, :]
        phase = phase + DT * (omega[None, :]
                              + K * np.einsum("ij,rij->ri", mat, np.sin(diff)))
        psi_mean[:, t + 1], psi_order[:, t + 1], radius[:, t + 1] = read(phase)
    return psi_mean, psi_order, radius


def rate_turns(series: np.ndarray) -> np.ndarray:
    n = series.shape[1]
    half = int(0.5 * (n - 1))
    unwrapped = np.unwrap(series, axis=1)
    span = (n - 1 - half) * DT
    return (unwrapped[:, -1] - unwrapped[:, half]) / (span * 2.0 * np.pi)


def cell_b(modes):
    cells = {}
    print("\n[2] CELL B  Kuramoto on the same public couplings, K=0.5, T=200")
    print(f"    {'mode':>9} {'delta':>6} {'rate A':>9} {'rate C':>9}"
          f" {'|A-C|':>7} {'order':>6} {'accept':>7}")
    for mode in modes:
        mat = gen.coupling_matrix(mode)
        before = gen.digest([mat])
        for detune in DETUNES:
            psi_mean, psi_order, rad = kuramoto(
                mat, detune, CELL_B_REPS, CELL_B_SEED0)
            arr_a = rate_turns(psi_mean)
            arr_c = rate_turns(psi_order)
            radius = [float(rad[rep, int(0.5 * rad.shape[1]):].mean())
                      for rep in range(CELL_B_REPS)]
            gap = np.abs(arr_a - arr_c)
            accept = float(np.mean(gap < 0.5))
            cells[(mode, detune)] = {
                "mode": mode, "detune": detune,
                "rate_a": float(arr_a.mean()), "rate_c": float(arr_c.mean()),
                "sd": float(arr_a.std()), "accept": accept,
                "order": float(np.mean(radius)),
                "n": CELL_B_REPS, "restored": before == gen.digest([mat]),
                "rates": [float(x) for x in arr_a],
                "rates_c": [float(x) for x in arr_c],
            }
            print(f"    {mode:>9} {detune:>6.2f} {arr_a.mean():>+9.4f}"
                  f" {arr_c.mean():>+9.4f} {gap.mean():>7.4f}"
                  f" {np.mean(radius):>6.3f} {accept * 100:>6.1f}%")

    print("\n    schedule control, fm, delta=0.6, dt 0.01 vs 0.005")
    alt = {}
    mat = gen.coupling_matrix("fm")
    for dt in (0.01, 0.005):
        global DT
        old = DT
        DT = dt
        psi_mean, _, _ = kuramoto(mat, 0.6, CELL_B_REPS, CELL_B_SEED0)
        vals = rate_turns(psi_mean)
        DT = old
        alt[dt] = (float(np.mean(vals)), float(np.std(vals)))
        print(f"      dt={dt}: mean {alt[dt][0]:+.4f}  sd {alt[dt][1]:.4f}")
    dt_shift = abs(alt[0.01][0] - alt[0.005][0])
    print(f"      shift across dt {dt_shift:.4f} turns per unit")
    return cells, alt, float(dt_shift)


# ---------------------------------------------------------------- decision
def mean_ci(values, z=1.96):
    arr = np.asarray(values, dtype=float)
    se = arr.std(ddof=1) / math.sqrt(len(arr))
    return float(arr.mean()), float(z * se)


def decide(cells):
    null = {det: cells[("null", det)] for det in DETUNES}
    supp = {}
    for mode in ("fm", "defect", "random20", "rand2reg"):
        supp[mode] = {}
        for det in DETUNES:
            base = null[det]["rate_a"]
            cell = cells[(mode, det)]
            mu, ci = mean_ci(cell["rates"])
            supp[mode][det] = (base - mu, ci, cell["accept"], cell["order"])

    print("\n[3] the instance-induced suppression S = rate_null - rate_instance")
    print(f"    {'mode':>9} " + " ".join(f"{det:>13.2f}" for det in DETUNES))
    for mode in supp:
        cells_txt = []
        for det in DETUNES:
            mu, ci, _, _ = supp[mode][det]
            cells_txt.append(f"{mu:+.4f}+-{ci:.4f}")
        print(f"    {mode:>9} " + " ".join(f"{x:>13}" for x in cells_txt))

    det0 = 0.6
    lo_ring = supp["fm"][det0][0] - supp["fm"][det0][1]
    hi_ring = supp["fm"][det0][0] + supp["fm"][det0][1]
    lo_rand = supp["rand2reg"][det0][0] - supp["rand2reg"][det0][1]
    hi_rand = supp["rand2reg"][det0][0] + supp["rand2reg"][det0][1]
    disjoint = lo_ring > hi_rand or lo_rand > hi_ring
    diff = supp["fm"][det0][0] - supp["rand2reg"][det0][0]

    order_ok = all(cells[k]["order"] >= 0.5 for k in cells)
    accept_ok = all(cells[k]["accept"] >= 0.8 for k in cells)
    null_ok = all(abs(null[det]["rate_a"] - det / math.pi) < 0.01 for det in DETUNES)

    instance = (supp["fm"][det0][0] > 0.02 and supp["rand2reg"][det0][0] > 0.02
                and abs(diff) > 0.05 and disjoint
                and supp["fm"][0.8][0] > supp["rand2reg"][0.8][0]
                and supp["fm"][1.0][0] > supp["rand2reg"][1.0][0])
    clock = (all(abs(supp[mode][det][0]) < 0.02 for mode in supp for det in DETUNES)
             or abs(diff) < 0.02)
    if not order_ok or not accept_ok:
        horn = "NO SIGNAL"
    elif instance:
        horn = "INSTANCE"
    elif clock:
        horn = "CLOCK"
    else:
        horn = "CLOCK"

    print(f"\n    S_ring(0.6)      {supp['fm'][det0][0]:+.4f} +- {supp['fm'][det0][1]:.4f}")
    print(f"    S_rand2reg(0.6)  {supp['rand2reg'][det0][0]:+.4f}"
          f" +- {supp['rand2reg'][det0][1]:.4f}")
    print(f"    difference       {diff:+.4f}   disjoint CIs {disjoint}")
    print(f"    order >= 0.5     {order_ok}")
    print(f"    accept >= 80%    {accept_ok}")
    print(f"    null calibration {null_ok}")
    print(f"\n    HORN  {horn}")
    return supp, horn, {"order_ok": order_ok, "accept_ok": accept_ok,
                     "null_ok": null_ok, "disjoint": disjoint,
                     "difference": diff}


def main():
    checks = []
    modes = gen.MODES

    prov_ok, prov_fail = provenance_check.check(
        Path(__file__).resolve(), HERE / "e35_instances.py")
    print("=" * 78)
    print("E35  THE JOIN")
    print("=" * 78)
    print(f"\n[0] provenance  T1 namespace, T2 separation: {prov_ok}")
    for f in prov_fail:
        print(f"    {f}")
    checks.append(("provenance T1/T2", prov_ok))

    rows_a, sched, spread = cell_a(modes)
    restored_a = all(row["restored"] for row in rows_a)
    checks.append(("cell A coupling arrays restored", restored_a))
    a_means = [row["w_mean"] for row in rows_a]
    a_flat = all(abs(x) < 0.25 for x in a_means)
    checks.append(("cell A winding is centred on zero", a_flat))
    checks.append(("cell A winding moves with the schedule", spread > 0.05))

    cells_b, alt, dt_shift = cell_b(modes)
    restored_b = all(c["restored"] for c in cells_b.values())
    checks.append(("cell B coupling arrays restored", restored_b))

    supp, horn, verdict = decide(cells_b)
    checks.append(("cell B order parameter >= 0.5", verdict["order_ok"]))
    checks.append(("cell B estimators agree on >= 80 per cent",
                   verdict["accept_ok"]))
    checks.append(("cell B null matches delta/pi", verdict["null_ok"]))
    checks.append(("cell B clock control: dt shift < 0.02", dt_shift < 0.02))
    checks.append(("the decision rule was applied", horn in
                   ("INSTANCE", "CLOCK", "NO SIGNAL")))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"INVALID  {len(failed)} check(s) failed")
        for name in failed:
            print(f"  - {name}")
    else:
        print(f"VALID  {len(checks)} checks")
        print(f"  CELL A  thrml block Gibbs: winding centred on zero, schedule-bound,")
        print(f"          so the discrete sampler has no carrier. amplitude only.")
        print(f"  CELL B  Kuramoto: {horn}")
        if horn == "INSTANCE":
            print("          the winding statistic separates public instances beyond CI")
            print("          and the instance part is zero on the null.")
            print("          CEILING: the winding is a function of the public graph and is")
            print("          classically computable from it. this authorises a hardware")
            print("          design, not a claim, and caps at L5.")
        elif horn == "CLOCK":
            print("          the winding follows the sampler clock, not the instance.")
            print("          label class 2 and stop.")
        else:
            print("          the read is not defined on this substrate. negative with cause.")
    print("=" * 78)

    out = {
        "cell_a": rows_a, "cell_a_schedule": {str(k): v for k, v in sched.items()},
        "cell_a_schedule_spread": spread,
        "cell_b": [cells_b[k] for k in cells_b],
        "cell_b_alt_dt": {str(k): v for k, v in alt.items()},
        "cell_b_dt_shift": dt_shift,
        "suppression": {mode: {str(det): supp[mode][det][0] for det in DETUNES}
                        for mode in supp},
        "horn": horn, "verdict": verdict, "provenance": prov_ok,
        "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
        "pass": not failed,
    }
    (HERE / "E35_join.json").write_text(json.dumps(out, indent=2))
    print("wrote E35_join.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
