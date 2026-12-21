#!/usr/bin/env python3
"""compass_wave46a_kbqa_gromov_holonomy_growth.py

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B compass_wave46a_kbqa_gromov_holonomy_growth.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: coordinate-free Gromov holonomy-closure vs non-commuting 4-cycles on KBQA reversible transport
BRANCH_STATUS: OPEN
OFF_MOONSHOT: coordinate-free algebraic transport diagnostic, no physical spacetime dimension claim

Exact integer reversible port transport.  State maps site -> p integer
amplitudes.  One forward step is T = R D C: scatter y = C @ amp, optional
site-dependent +/-1 phase at the source, then route port j by tau_j.
Backward check applies the integer transpose T^T = C^T D R^T six times
against the t=6 forward state (giving scale^6 at the initial port, with
squared norm scale^12).  No coordinates or area law are supplied as input
to the anonymous random laws.
"""

import json
import math
import os
import random

C4 = (
    (0, 1, 1, 1),
    (1, 0, 1, -1),
    (1, -1, 0, 1),
    (1, 1, -1, 0),
)
C6 = tuple(tuple(-2 if j == k else 1 for k in range(6)) for j in range(6))


def _nz(matrix):
    return tuple(
        tuple((k, value) for k, value in enumerate(row) if value)
        for row in matrix
    )


def _matvec_nz(vec, nz):
    out = []
    for terms in nz:
        acc = 0
        for k, coefficient in terms:
            acc += coefficient * vec[k]
        out.append(acc)
    return out


def _copy_state(state):
    return {site: list(row) for site, row in state.items()}


def _site_masses(state):
    return {site: sum(v * v for v in row) for site, row in state.items()}


def _participation(masses, total):
    sum_sq = sum(m * m for m in masses.values())
    if sum_sq == 0:
        return 0.0
    return float(total * total) / float(sum_sq)


class Law(object):
    __slots__ = (
        "name", "p", "scale", "C", "CT", "cnz", "ctnz",
        "tables", "invtables", "fwdfns", "backfns", "origin",
        "max_t", "seed",
    )

    def __init__(
        self, name, p, scale, C, origin, max_t, tables=None,
        invtables=None, fwdfns=None, backfns=None, seed=None,
    ):
        self.name = name
        self.p = p
        self.scale = scale
        self.C = C
        self.CT = tuple(tuple(C[j][i] for j in range(p)) for i in range(p))
        self.cnz = _nz(C)
        self.ctnz = _nz(self.CT)
        self.tables = tables
        self.invtables = tables if invtables is None else invtables
        self.fwdfns = None if fwdfns is None else tuple(fwdfns)
        self.backfns = None if backfns is None else tuple(backfns)
        self.origin = origin
        self.max_t = max_t
        self.seed = seed

    def fwd(self, site, port):
        if self.tables is None:
            return self.fwdfns[port](site)
        return self.tables[port][site]

    def back(self, site, port):
        if self.invtables is None:
            return self.backfns[port](site)
        return self.invtables[port][site]


_MATCHINGS4 = (
    ((0, 1), (2, 3)),
    ((0, 2), (1, 3)),
    ((0, 3), (1, 2)),
)


def _four_cycle_pair(n, rng):
    order = list(range(n))
    rng.shuffle(order)
    first = [0] * n
    second = [0] * n
    for start in range(0, n, 4):
        block = order[start:start + 4]
        m1, m2 = rng.sample((0, 1, 2), 2)
        for table, matching in ((first, m1), (second, m2)):
            for i, j in _MATCHINGS4[matching]:
                u, v = block[i], block[j]
                table[u] = v
                table[v] = u
    return first, second


def _make_p4_random(n=24576, seed=46041):
    rng = random.Random(seed)
    tables = []
    for _ in range(2):
        first, second = _four_cycle_pair(n, rng)
        tables.extend((first, second))
    return Law(
        "p4_noncommuting_4cycles", 4, 3, C4, 0, 10,
        tables=tuple(tables), seed=seed,
    )


def _random_matching(n, rng, forbidden):
    order = list(range(n))
    while True:
        rng.shuffle(order)
        edges = []
        clash = False
        for start in range(0, n, 2):
            u, v = order[start], order[start + 1]
            edge = (u, v) if u < v else (v, u)
            if edge in forbidden:
                clash = True
                break
            edges.append(edge)
        if not clash:
            table = [0] * n
            for u, v in edges:
                forbidden.add((u, v))
                table[u] = v
                table[v] = u
            return table


def _make_p6_random(n=24576, seed=46063):
    rng = random.Random(seed)
    forbidden = set()
    tables = []
    for _ in range(3):
        tables.append(_random_matching(n, rng, forbidden))
        tables.append(_random_matching(n, rng, forbidden))
    return Law(
        "p6_noncommuting_random", 6, 9, C6, 0, 8,
        tables=tuple(tables), seed=seed,
    )


def _make_coord_laws():
    ab2_f = (
        lambda s: (s[0] + 1, s[1]),
        lambda s: (s[0] - 1, s[1]),
        lambda s: (s[0], s[1] + 1),
        lambda s: (s[0], s[1] - 1),
    )
    ab2_b = (
        lambda s: (s[0] - 1, s[1]),
        lambda s: (s[0] + 1, s[1]),
        lambda s: (s[0], s[1] - 1),
        lambda s: (s[0], s[1] + 1),
    )
    heis_f = (
        lambda s: (s[0] + 1, s[1], s[2]),
        lambda s: (s[0] - 1, s[1], s[2]),
        lambda s: (s[0], s[1] + 1, s[2] + s[0]),
        lambda s: (s[0], s[1] - 1, s[2] - s[0]),
    )
    heis_b = (
        lambda s: (s[0] - 1, s[1], s[2]),
        lambda s: (s[0] + 1, s[1], s[2]),
        lambda s: (s[0], s[1] - 1, s[2] - s[0]),
        lambda s: (s[0], s[1] + 1, s[2] + s[0]),
    )
    ab3_f = (
        lambda s: (s[0] + 1, s[1], s[2]),
        lambda s: (s[0] - 1, s[1], s[2]),
        lambda s: (s[0], s[1] + 1, s[2]),
        lambda s: (s[0], s[1] - 1, s[2]),
        lambda s: (s[0], s[1], s[2] + 1),
        lambda s: (s[0], s[1], s[2] - 1),
    )
    ab3_b = (
        lambda s: (s[0] - 1, s[1], s[2]),
        lambda s: (s[0] + 1, s[1], s[2]),
        lambda s: (s[0], s[1] - 1, s[2]),
        lambda s: (s[0], s[1] + 1, s[2]),
        lambda s: (s[0], s[1], s[2] - 1),
        lambda s: (s[0], s[1], s[2] + 1),
    )
    ab2 = Law(
        "p4_abelian_flat_2d", 4, 3, C4, (0, 0), 10,
        fwdfns=ab2_f, backfns=ab2_b,
    )
    heis = Law(
        "p4_nilpotent_heisenberg", 4, 3, C4, (0, 0, 0), 10,
        fwdfns=heis_f, backfns=heis_b,
    )
    ab3 = Law(
        "p6_abelian_flat_3d", 6, 9, C6, (0, 0, 0), 8,
        fwdfns=ab3_f, backfns=ab3_b,
    )
    return ab2, heis, ab3


def _phase_factory():
    cache = {}

    def phase_sign(site):
        value = cache.get(site)
        if value is None:
            acc = 2166136261
            for byte in repr(site).encode("ascii"):
                acc ^= byte
                acc = (acc * 16777619) & 0xFFFFFFFF
            value = -1 if (acc & 1) else 1
            cache[site] = value
        return value

    return phase_sign


def _initial_state(law):
    row = [0] * law.p
    row[0] = 1
    return {law.origin: row}


def step_state(state, law, inverse=False, phase_sign=None):
    p = law.p
    out = {}
    if not inverse:
        cnz = law.cnz
        fwd = law.fwd
        for site, vec in state.items():
            y = _matvec_nz(vec, cnz)
            if phase_sign is not None:
                sign = phase_sign(site)
                if sign != 1:
                    y = [sign * value for value in y]
            for port in range(p):
                value = y[port]
                if value:
                    dest = fwd(site, port)
                    row = out.get(dest)
                    if row is None:
                        row = [0] * p
                        out[dest] = row
                    row[port] += value
        return {site: row for site, row in out.items() if any(row)}

    back = law.back
    ctnz = law.ctnz
    routed = {}
    for site, vec in state.items():
        for port in range(p):
            value = vec[port]
            if value:
                source = back(site, port)
                row = routed.get(source)
                if row is None:
                    row = [0] * p
                    routed[source] = row
                row[port] += value
    for site, vec in routed.items():
        if phase_sign is not None:
            sign = phase_sign(site)
            if sign != 1:
                vec = [sign * value for value in vec]
        y = _matvec_nz(vec, ctnz)
        if any(y):
            out[site] = y
    return out


def run_forward(law, phase_sign=None):
    state = _initial_state(law)
    visited = set(state)
    occupied_by_t = [len(state)]
    visited_by_t = [1]
    norm_by_t = [1]
    snap4 = None
    snap6 = None
    for t in range(1, law.max_t + 1):
        state = step_state(state, law, inverse=False, phase_sign=phase_sign)
        norm_sq = sum(v * v for row in state.values() for v in row)
        expected = law.scale ** t
        if norm_sq != expected:
            raise RuntimeError("norm mismatch at t=%d" % t)
        norm_by_t.append(norm_sq)
        occupied_by_t.append(len(state))
        visited.update(state.keys())
        visited_by_t.append(len(visited))
        if t == 4:
            snap4 = state
        if t == 6:
            snap6 = _copy_state(state)
    return {
        "state": state,
        "occupied_by_t": occupied_by_t,
        "visited_by_t": visited_by_t,
        "norm_by_t": norm_by_t,
        "snap4": snap4,
        "snap6": snap6,
    }


def check_reversal(law, snap6, phase_sign=None):
    work = _copy_state(snap6)
    for _ in range(6):
        work = step_state(work, law, inverse=True, phase_sign=phase_sign)
    origin = law.origin
    row = work.get(origin)
    expected_amp = law.scale ** 6
    expected_norm = law.scale ** 12
    norm_sq = sum(v * v for line in work.values() for v in line)
    ok = (
        len(work) == 1
        and row is not None
        and row[0] == expected_amp
        and all(v == 0 for v in row[1:])
        and norm_sq == expected_norm
    )
    if not ok:
        raise RuntimeError("reversal mismatch for %s" % law.name)
    return {
        "ok": True,
        "t": 6,
        "origin_amplitude": expected_amp,
        "norm_sq": norm_sq,
        "expected_origin_amplitude": expected_amp,
        "expected_norm_sq": expected_norm,
    }


def enumerate_paths(law, t):
    p = law.p
    coin = law.C
    final = {}

    def walk(step, site, in_port, coefficient):
        if step == t:
            row = final.get(site)
            if row is None:
                row = [0] * p
                final[site] = row
            row[in_port] += coefficient
            return
        for out_port in range(p):
            coefficient_out = coin[out_port][in_port]
            if coefficient_out:
                walk(
                    step + 1,
                    law.fwd(site, out_port),
                    out_port,
                    coefficient * coefficient_out,
                )

    walk(0, law.origin, 0, 1)
    return {site: row for site, row in final.items() if any(row)}


def _doubling(visited_by_t, t0, t1):
    numerator = visited_by_t[t1]
    denominator = visited_by_t[t0]
    ratio = float(numerator) / float(denominator)
    return {
        "from_t": t0,
        "to_t": t1,
        "numerator": numerator,
        "denominator": denominator,
        "ratio": ratio,
        "log2_ratio": math.log2(ratio),
    }


def run_dephased(law):
    p = law.p
    abs_coin = tuple(tuple(value * value for value in row) for row in law.C)
    abs_nz = _nz(abs_coin)
    state = _initial_state(law)
    visited = set(state)
    for t in range(1, law.max_t + 1):
        out = {}
        for site, weights in state.items():
            scattered = _matvec_nz(weights, abs_nz)
            for port in range(p):
                value = scattered[port]
                if value:
                    dest = law.fwd(site, port)
                    row = out.get(dest)
                    if row is None:
                        row = [0] * p
                        out[dest] = row
                    row[port] += value
        state = {site: row for site, row in out.items() if any(row)}
        total = sum(v for row in state.values() for v in row)
        if total != law.scale ** t:
            raise RuntimeError("dephased norm mismatch at t=%d" % t)
        visited.update(state.keys())
    return state, len(visited)


def compare_dephased(law, coherent_state):
    incoherent_state, incoherent_visited = run_dephased(law)
    coherent_masses = _site_masses(coherent_state)
    incoherent_masses = {
        site: sum(row) for site, row in incoherent_state.items()
    }
    sites = set(coherent_masses) | set(incoherent_masses)
    total = law.scale ** law.max_t
    if sum(coherent_masses.values()) != total:
        raise RuntimeError("coherent mass mismatch")
    if sum(incoherent_masses.values()) != total:
        raise RuntimeError("incoherent mass mismatch")
    l1 = sum(
        abs(coherent_masses.get(site, 0) - incoherent_masses.get(site, 0))
        for site in sites
    )
    return {
        "dephased_occupied_sites": len(incoherent_state),
        "dephased_visited_sites": incoherent_visited,
        "dephased_effective_participation": _participation(
            incoherent_masses, total
        ),
        "tv_t": law.max_t,
        "tv_numerator": l1,
        "tv_denominator": 2 * total,
        "tv_distance": float(l1) / float(2 * total),
    }


def analyze(law, record_name, phase_sign=None, crosscheck=False):
    trajectory = run_forward(law, phase_sign=phase_sign)
    reversal = check_reversal(law, trajectory["snap6"], phase_sign=phase_sign)
    masses = _site_masses(trajectory["state"])
    total = law.scale ** law.max_t
    record = {
        "name": record_name,
        "base_law": law.name,
        "ports": law.p,
        "coin_norm_factor": law.scale,
        "max_t": law.max_t,
        "occupied_sites": len(trajectory["state"]),
        "visited_sites": trajectory["visited_by_t"][-1],
        "effective_participation": _participation(masses, total),
        "norm_checks_exact": True,
        "norm_sq_by_t": trajectory["norm_by_t"],
        "occupied_by_t": trajectory["occupied_by_t"],
        "visited_by_t": trajectory["visited_by_t"],
        "reversal_t6": reversal,
        "doubling_4_8": _doubling(trajectory["visited_by_t"], 4, 8),
        "phase_disordered": phase_sign is not None,
    }
    if law.max_t >= 10:
        record["doubling_5_10"] = _doubling(
            trajectory["visited_by_t"], 5, 10
        )
    if law.seed is not None:
        record["seed"] = law.seed
    if crosscheck:
        path_state = enumerate_paths(law, 4)
        if path_state != trajectory["snap4"]:
            raise RuntimeError("path enumeration mismatch for %s" % law.name)
        record["path_enumeration_t4"] = {
            "ok": True,
            "sites": len(path_state),
            "port_sequences": law.p ** 4,
        }
    if phase_sign is not None:
        record.update(compare_dephased(law, trajectory["state"]))
    return record


def main():
    p4_random = _make_p4_random()
    p6_random = _make_p6_random()
    ab2, heisenberg, ab3 = _make_coord_laws()
    phase_oracle = _phase_factory()

    records = [
        analyze(p4_random, p4_random.name, crosscheck=True),
        analyze(ab2, ab2.name),
        analyze(heisenberg, heisenberg.name, crosscheck=True),
        analyze(ab3, ab3.name),
        analyze(p6_random, p6_random.name),
        analyze(
            ab2, "p4_abelian_flat_2d_phase_disordered",
            phase_sign=phase_oracle,
        ),
        analyze(
            p4_random, "p4_noncommuting_4cycles_phase_disordered",
            phase_sign=phase_oracle,
        ),
    ]
    path_checks = {
        record["name"]: record["path_enumeration_t4"]["ok"]
        for record in records
        if "path_enumeration_t4" in record
    }
    checks = {
        "all_norm_checks_exact": all(
            record["norm_checks_exact"] for record in records
        ),
        "all_reversals_t6_exact": all(
            record["reversal_t6"]["ok"] for record in records
        ),
        "path_enumeration_t4": path_checks,
    }
    payload = {
        "script": "compass_wave46a_kbqa_gromov_holonomy_growth.py",
        "frame": "calibration",
        "branch": "birth_of_a_compass",
        "definitions": {
            "occupied_sites": "support at final t",
            "visited_sites": "cumulative union of support through final t",
            "effective_participation": "1 / sum(p_i^2) over final site probabilities",
            "doubling": "visited(t1) / visited(t0), using cumulative visited_sites",
        },
        "global_checks": checks,
        "results": records,
    }
    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "compass_wave46a_kbqa_gromov_results.json",
    )
    with open(out_path, "w", encoding="ascii") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")

    header = "%-40s %2s %2s %6s %7s %9s %7s %7s %7s %7s %9s"
    row_fmt = "%-40s %2d %2d %6d %7d %9.4f %7.3f %7.3f %7s %7s %9s"
    print(header % (
        "LAW", "P", "T", "OCC", "VIS", "PART",
        "R4_8", "E4_8", "R5_10", "E5_10", "TV",
    ))
    for record in records:
        d48 = record["doubling_4_8"]
        d510 = record.get("doubling_5_10")
        r510 = "-" if d510 is None else "%.3f" % d510["ratio"]
        e510 = "-" if d510 is None else "%.3f" % d510["log2_ratio"]
        tv = (
            "%.5f" % record["tv_distance"]
            if record["phase_disordered"] else "-"
        )
        print(row_fmt % (
            record["name"], record["ports"], record["max_t"],
            record["occupied_sites"], record["visited_sites"],
            record["effective_participation"], d48["ratio"],
            d48["log2_ratio"], r510, e510, tv,
        ))
    print("Path enumeration t=4: %s" % ", ".join(
        "%s=%s" % (name, ok) for name, ok in path_checks.items()
    ))
    print(
        "All norm checks exact: %s; all t=6 reversals exact: %s"
        % (checks["all_norm_checks_exact"], checks["all_reversals_t6_exact"])
    )
    print("Wrote %s" % out_path)


if __name__ == "__main__":
    main()
