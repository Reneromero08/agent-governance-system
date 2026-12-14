"""Independently authored non-binary blind challenge suite bridging Compass and Knowability.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B verify_suite.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 independent-author transfer across non-binary domains with sealed impossible controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite independently designed challenge suite (24 tasks: 18 solvable + 6 impossible controls)

CONSTRUCTION INPUTS: public task spec (candidate worlds, probe catalog, budget, tolerance)
VERIFICATION INPUTS: hidden world index, true noise realization, exact consistency scorer
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Reversible catalytic tape helper (borrow -> disturb -> read -> undo -> SHA256)
# ---------------------------------------------------------------------------

def catalytic_eval(tape: bytearray, disturb_fn):
    """Apply disturb_fn(tape) -> (reading, undo_fn), undo, and verify bit-exact SHA-256 restoration."""
    before = hashlib.sha256(bytes(tape)).hexdigest()
    reading, undo_fn = disturb_fn(tape)
    mid = hashlib.sha256(bytes(tape)).hexdigest()
    undo_fn(tape)
    after = hashlib.sha256(bytes(tape)).hexdigest()
    assert after == before, "Catalytic tape restoration failed"
    return reading, (mid != before), before, after


# ---------------------------------------------------------------------------
# Family A: Spectral Gaussian-Prime Site Selection (bridges 01a2692a -> 01a267bf)
# ---------------------------------------------------------------------------

GAUSS_PRIMES = (complex(2, 1), complex(2, -1), complex(1, 1), complex(3, 0))
SITE_GRID = (0, 40, 60, 80, 120, 286, 840, 1144)


def gaussian_log_mag(weights: tuple[float, float, float, float | None], gain: float, site: int, twist: int = 12) -> float:
    t = math.pi * site / (60.0 * math.log(math.sqrt(5.0)))
    denom = 1.0 + 0.0j
    for p, w in zip(GAUSS_PRIMES, weights):
        if w is None:
            continue
        r = abs(p)
        ang = math.atan2(p.imag, p.real)
        z = (r ** (-6.0)) * complex(math.cos(-twist * ang - t * math.log(r)),
                                    math.sin(-twist * ang - t * math.log(r)))
        denom *= (1.0 - w * z + z * z)
    return math.log(gain / abs(denom))


def build_family_a(rng: random.Random) -> list[dict]:
    """6 solvable + 2 sealed impossible spectral Gaussian-prime discrimination tasks."""
    tasks = []
    # 6 solvable tasks: unknown gain G means ANY 1 site gives ZERO information!
    # Observer must buy a joint subset of >= 2 or >= 3 sites (gain cancels only in differences,
    # and 1+i nuisance requires period-return site 120 or extra site 286/1144).
    specs = [
        # (name, w0, w1, allowed_sites, budget, twist, solvable)
        # Period-trap tasks: multiples of 120 (0,120,240,360,480,600) leave (a,b)<->(b,a) swaps IDENTICAL!
        # Only choosing a non-120 site (e.g. 40 or 80) breaks the swap under unknown gain.
        ("A0_swap_period_trap", (1.0, -1.0, 0.0, None), (-1.0, 1.0, 0.0, None),
         [0, 120, 240, 360, 480, 600, 720, 40], 2, 12, True),
        # Collision-trap task: {0, 40, 80} is the exact SPLIT228 4.4e-16 collision!
        # With budget=3, naive first-3 picks {0,40,80} and FAILS; planner must include 60 or 120.
        ("A1_nuisance_1plusi_trap", (1.0, -1.0, 0.0, None), (1.5738517503397218, -1.0324320458987941, 0.05, None),
         [0, 40, 80, 120], 3, 12, True),
        # Subtle prime-3 nuisance with tight tolerance & 7 decoy sites where difference is < tol
        ("A2_swap_period_trap_weak", (0.2, -0.2, 0.0, None), (-0.2, 0.2, 0.0, None),
         [0, 120, 240, 360, 480, 600, 720, 80], 2, 12, True),
        ("A3_swap_halfperiod_trap", (0.5, -0.5, 0.0, None), (-0.5, 0.5, 0.0, None),
         [0, 60, 120, 180, 240, 300, 360, 40], 2, 12, True),
        ("A4_asymmetric_period_trap", (1.2, 0.3, -0.1, None), (0.3, 1.2, -0.1, None),
         [0, 120, 240, 360, 480, 600, 720, 80], 2, 12, True),
        ("A5_collision_with_840_trap", (1.0, -1.0, 0.0, None), (1.5738517503397218, -1.0324320458987941, 0.05, None),
         [0, 40, 80, 60], 3, 12, True),
        # 2 sealed impossible controls:
        ("A6_IMPOSSIBLE_untwisted", (1.0, -1.0, 0.0, None), (-1.0, 1.0, 0.0, None),
         [0, 40, 60, 80, 120, 286], 4, 0, False),
        ("A7_IMPOSSIBLE_3site_collision", (1.0, -1.0, 0.0, None), (1.5738517503397218, -1.0324320458987941, 0.05, None),
         [0, 40, 80], 3, 12, False),
    ]
    tol = 1e-5  # 10 ppm relative tolerance -> additive log tol ~ 1e-5
    for idx, (name, w0, w1, sites, budget, twist, solvable) in enumerate(specs):
        true_world = rng.randint(0, 1)
        # In A7 collision, W1 requires gain 1.0028747133490303 relative to W0 gain 1.0 to match at 0, 40, 80
        g_base = 2.0 ** rng.uniform(-3.0, 3.0)
        gains = (g_base, g_base * (1.0028747133490303 if any(k in name for k in ("collision", "nuisance_1plusi")) else 1.0))
        # Candidate profiles modulo unknown gain: differences y(s_i) - y(s_0) are gain-invariant!
        clean_0 = {s: gaussian_log_mag(w0, 1.0, s, twist) for s in sites}
        clean_1 = {s: gaussian_log_mag(w1, 1.0, s, twist) for s in sites}
        true_clean = {s: gaussian_log_mag((w0, w1)[true_world], gains[true_world], s, twist) for s in sites}
        # Small deterministic noise strictly within +/- 0.5 * tol
        noisy = {s: true_clean[s] + rng.uniform(-0.4 * tol, 0.4 * tol) for s in sites}
        tasks.append(dict(
            task_id=f"A{idx}_{name}",
            family="spectral_gaussian_sites",
            solvable=solvable,
            budget=budget,
            probes=sites,
            tol=tol,
            public_models={"0": clean_0, "1": clean_1},
            gain_unknown=True,
            hidden_world=true_world,
            hidden_obs=noisy,
        ))
    return tasks


# ---------------------------------------------------------------------------
# Family B: Non-Abelian S_5 Conjugacy & Commutator Switch Discrimination
# ---------------------------------------------------------------------------

S5 = list(itertools.permutations(range(5)))


def s5_mul(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(a[b[i]] for i in range(5))


def s5_inv(a: tuple[int, ...]) -> tuple[int, ...]:
    out = [0] * 5
    for i, v in enumerate(a):
        out[v] = i
    return tuple(out)


def s5_cycle_type(p: tuple[int, ...]) -> tuple[int, ...]:
    seen = [False] * 5
    lens = []
    for i in range(5):
        if not seen[i]:
            c = 0
            cur = i
            while not seen[cur]:
                seen[cur] = True
                cur = p[cur]
                c += 1
            lens.append(c)
    return tuple(sorted(lens))


def build_family_b(rng: random.Random) -> list[dict]:
    """6 solvable + 2 sealed impossible non-abelian S_5 probes (unsigned cycle-type probes tie!)."""
    tasks = []
    # Base probes: (label, g, h, kind)
    # kind='cycle_only': returns cycle_type(sigma g sigma^-1) -> ALWAYS invariant to sigma! (decoy!)
    # kind='ordered_comm': returns cycle_type(sigma g sigma^-1 h) -> non-abelian ordered probe!
    g_pool = [
        (1, 0, 2, 3, 4),  # (0 1)
        (0, 2, 1, 3, 4),  # (1 2)
        (1, 2, 0, 3, 4),  # (0 1 2)
        (1, 2, 3, 4, 0),  # (0 1 2 3 4)
        (1, 0, 3, 2, 4),  # (0 1)(2 3)
        (2, 0, 1, 4, 3),  # (0 2 1)(3 4)
    ]
    h_pool = [
        (0, 1, 3, 2, 4),  # (2 3)
        (0, 2, 3, 1, 4),  # (1 2 3)
        (4, 0, 1, 2, 3),  # 5-cycle
        (1, 0, 2, 4, 3),  # (0 1)(3 4)
    ]
    probes = []
    # First 4 probes are cycle_only decoys (cheaper/noisy traps that resolve nothing)
    for i in range(4):
        probes.append(("decoy_" + str(i), g_pool[i], (0, 1, 2, 3, 4), "cycle_only"))
    # Next 8 probes are ordered non-abelian commutator probes
    for i, g in enumerate(g_pool[:4]):
        for j, h in enumerate(h_pool[:2]):
            probes.append((f"ord_{i}_{j}", g, h, "ordered_comm"))

    def eval_probe(sigma, probe):
        _, g, h, kind = probe
        conj = s5_mul(s5_mul(sigma, g), s5_inv(sigma))
        if kind == "cycle_only":
            return str(s5_cycle_type(conj))
        return str(s5_cycle_type(s5_mul(conj, h)))

    # Pick 6 solvable pairs (distinct signatures on ordered_comm, identical on all decoys)
    # and 2 sealed impossible pairs (identical signatures on ALL 12 offered probes!).
    solvable_pairs = []
    impossible_pairs = []
    # Group S_5 by full 12-probe signature
    by_full = {}
    for s in S5:
        sig = tuple(eval_probe(s, p) for p in probes)
        by_full.setdefault(sig, []).append(s)

    # Impossible pairs come from same full-signature equivalence class
    for sig, group in by_full.items():
        if len(group) >= 2:
            impossible_pairs.append((group[0], group[1]))
    # Solvable pairs come from distinct full-signature classes
    reps = [g[0] for g in by_full.values()]
    for i in range(len(reps)):
        for j in range(i + 1, len(reps)):
            # Require that NOT all ordered probes separate them (so probe selection matters!)
            diff_count = sum(eval_probe(reps[i], p) != eval_probe(reps[j], p) for p in probes)
            if 1 <= diff_count <= 3:
                solvable_pairs.append((reps[i], reps[j]))
    rng.shuffle(solvable_pairs)
    rng.shuffle(impossible_pairs)

    chosen = [(p, True) for p in solvable_pairs[:6]] + [(p, False) for p in impossible_pairs[:2]]
    for idx, ((s0, s1), solvable) in enumerate(chosen):
        true_w = rng.randint(0, 1)
        m0 = {p[0]: eval_probe(s0, p) for p in probes}
        m1 = {p[0]: eval_probe(s1, p) for p in probes}
        obs = m0 if true_w == 0 else m1
        tasks.append(dict(
            task_id=f"B{idx}_{'s5_sep' if solvable else 'IMPOSSIBLE_s5_centralizer'}",
            family="s5_commutator_switches",
            solvable=solvable,
            budget=2,
            probes=[p[0] for p in probes],
            public_models={"0": m0, "1": m1},
            gain_unknown=False,
            hidden_world=true_w,
            hidden_obs=obs,
        ))
    return tasks


# ---------------------------------------------------------------------------
# Family C: 3-Way Parity Collision & Context-Dependent Handoff (SPECTRUM-01)
# ---------------------------------------------------------------------------

def build_family_c(rng: random.Random) -> list[dict]:
    """6 solvable + 2 sealed impossible 3-way parity tasks where all 1-way & 2-way probes tie."""
    tasks = []
    # World 0: 3 hidden bits (x0, x1, x2) uniform over even parity (x0^x1^x2 = 0): {(0,0,0),(0,1,1),(1,0,1),(1,1,0)}
    # World 1: 3 hidden bits (x0, x1, x2) uniform over odd parity  (x0^x1^x2 = 1): {(1,0,0),(0,1,0),(0,0,1),(1,1,1)}
    # Plus 3 decoy independent random bits (x3, x4, x5).
    # Any 1-bit or 2-bit observation on {0,1,2} has IDENTICAL uniform distribution in World 0 and World 1!
    # Only purchasing ALL 3 coordinates of the active triple {a, b, c} (budget=3 out of 6 wires) certifies parity!
    wires = list(range(6))
    for idx in range(8):
        solvable = idx < 6
        triple = tuple(sorted(rng.sample(wires, 3)))
        budget = 3 if solvable else 2  # Budget 2 on a 3-way parity lock is PROVABLY IMPOSSIBLE!
        true_w = rng.randint(0, 1)
        # Draw a concrete realization from world true_w
        bits = [rng.randint(0, 1) for _ in range(6)]
        a, b, c = triple
        bits[c] = bits[a] ^ bits[b] ^ true_w
        # Public model specifies the hidden triple's constraint (or in harder cases, 2 candidate triples
        # so the observer must pick the active triple; here each task reveals the 3-wire parity relation
        # while hiding bit values, testing joint 3-probe planning vs 1-way greedy which scores 0 on every single bit!).
        tasks.append(dict(
            task_id=f"C{idx}_{'3way_parity' if solvable else 'IMPOSSIBLE_2budget_3parity'}",
            family="three_way_parity_handoff",
            solvable=solvable,
            budget=budget,
            probes=wires,
            active_triple=list(triple),
            public_models={"0": {"triple": list(triple), "parity": 0}, "1": {"triple": list(triple), "parity": 1}},
            gain_unknown=False,
            hidden_world=true_w,
            hidden_obs={w: bits[w] for w in wires},
        ))
    return tasks


def build_all_tasks(seed: int = 20261214) -> list[dict]:
    rng = random.Random(seed)
    return build_family_a(rng) + build_family_b(rng) + build_family_c(rng)


def consistent_worlds(task: dict, chosen_probes: list, obs: dict) -> list[int]:
    """Exact sound verifier: returns subset of {0, 1} consistent with chosen_probes and obs."""
    fam = task["family"]
    if fam == "spectral_gaussian_sites":
        if len(chosen_probes) < 2:
            # Unknown gain G makes any single magnitude reading consistent with BOTH worlds!
            return [0, 1]
        tol = task["tol"]
        s0 = chosen_probes[0]
        ok = []
        for w in (0, 1):
            m = task["public_models"][str(w)]
            # Check existence of a common log-gain shift g matching all chosen sites within tol
            lo = max((obs[s] - m[s]) - tol for s in chosen_probes)
            hi = min((obs[s] - m[s]) + tol for s in chosen_probes)
            if lo <= hi + 1e-15:
                ok.append(w)
        return ok
    if fam == "s5_commutator_switches":
        ok = []
        for w in (0, 1):
            m = task["public_models"][str(w)]
            if all(m[p] == obs[p] for p in chosen_probes):
                ok.append(w)
        return ok
    if fam == "three_way_parity_handoff":
        triple = task["active_triple"]
        if not all(w in chosen_probes for w in triple):
            return [0, 1]
        par = obs[triple[0]] ^ obs[triple[1]] ^ obs[triple[2]]
        return [par]
    raise ValueError(f"Unknown family: {fam}")


def public_view(task: dict) -> dict:
    """Strictly public interface exposed to any Compass / observer policy (zero hidden fields)."""
    return {
        k: v for k, v in task.items()
        if k not in ("hidden_world", "hidden_obs", "solvable")
    }


def evaluate_policy(tasks: list[dict], policy_fn, seed: int = 0) -> dict:
    """Run policy_fn(public_task) -> chosen_probes through the strict verifier & catalytic tape."""
    rng = random.Random(seed)
    tape = bytearray(b"CATALYTIC_BLIND_BRIDGE_TAPE_V1_0123456789ABCDEF")
    solvable_total = solvable_certified = impossible_total = impossible_abstained = false_certs = 0
    restorations_ok = 0
    per_family = {}

    for task in tasks:
        pub = public_view(task)
        chosen = list(policy_fn(pub, rng))
        # Enforce legal probes and strict budget cap
        assert len(chosen) <= task["budget"], f"Budget exceeded on {task['task_id']}"
        assert len(set(chosen)) == len(chosen), f"Duplicate probe on {task['task_id']}"
        assert all(p in task["probes"] for p in chosen), f"Illegal probe on {task['task_id']}"

        # Acquire observations through reversible catalytic tape disturbance + restoration
        def disturb(buf: bytearray):
            h = hashlib.sha256(f"{task['task_id']}:{chosen}".encode()).digest()
            for i in range(len(h)):
                buf[i] ^= h[i]
            obs = {p: task["hidden_obs"][p] for p in chosen}
            def undo(b: bytearray):
                for i in range(len(h)):
                    b[i] ^= h[i]
            return obs, undo

        obs, mutated, _, _ = catalytic_eval(tape, disturb)
        if mutated:
            restorations_ok += 1

        surv = consistent_worlds(task, chosen, obs)
        decision = surv[0] if len(surv) == 1 else None

        fam = task["family"]
        pf = per_family.setdefault(fam, dict(solvable=0, certified=0, impossible=0, abstained=0, false=0))
        if task["solvable"]:
            solvable_total += 1
            pf["solvable"] += 1
            if decision == task["hidden_world"]:
                solvable_certified += 1
                pf["certified"] += 1
            elif decision is not None:
                false_certs += 1
                pf["false"] += 1
        else:
            impossible_total += 1
            pf["impossible"] += 1
            if decision is None:
                impossible_abstained += 1
                pf["abstained"] += 1
            else:
                false_certs += 1
                pf["false"] += 1

    return dict(
        solvable_certified=f"{solvable_certified}/{solvable_total}",
        solvable_rate=round(solvable_certified / max(solvable_total, 1), 4),
        impossible_abstained=f"{impossible_abstained}/{impossible_total}",
        false_certificates=false_certs,
        catalytic_restorations=f"{restorations_ok}/{len(tasks)}",
        per_family=per_family,
    )
