"""Find a smallest set of gas probes, replay the integer comparisons in Lean and cross-check with disks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B gas_sites208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations

import mpmath as mp

from band208 import check, finish, options, pins, require
from gas_gap208 import (CUTS, NAMES, PRIMES, SCALE, SITES, SOURCES, align,
                        bounds, readings)
from verify188 import kernel

SRC = ("gas_sites208.py", *SOURCES, "verify188.py", "gas_gap.json", "Correction.lean")


def masks(bank):
    all_sites = []
    minima = {}
    universe = set(range(1, len(bank)+1))
    for n in CUTS:
        k = str(PRIMES[n-1])
        table = {row["index"]: row["budgets"][k]["expanded"] for row in bank}
        require(set(table) == universe, "Missing state")
        covered = [{i for i, r in table.items() if r[j]["state"] == "excluded"} for j in range(7)]
        choices = {v for d in range(1, 8) for v in combinations(range(7), d)
                   if set.union(*(covered[h] for h in v)) == universe}
        size = min(map(len, choices))
        minima[k] = sorted(t for t in choices if len(t) == size)
        all_sites.append(choices)
    possible = set.intersection(*all_sites)
    size = min(map(len, possible))
    best = sorted(q for q in possible if len(q) == size)
    return minima, best


def witnesses(bank, chosen):
    rows, single = {}, []
    for n in CUTS:
        k = str(PRIMES[n-1])
        rows[k] = []
        for item in sorted(bank, key=lambda r: r["index"]):
            z = item["budgets"][k]["expanded"]
            j = max(chosen, key=lambda h: Q(z[h]["distance2"][0], z[h]["denominator2"][1]))
            a, b = z[j]["distance2"][0], z[j]["denominator2"][1]
            require(a*10**10 >= b > 0, "Not an exclusion")
            rows[k].append(dict(index=item["index"], probe=j, lo=a, hi=b))
    # Every singleton has a state whose entire box passes this one probe.
    for j in range(7):
        for r in sorted(bank, key=lambda row: row["index"]):
            box = r["budgets"]["107"]["expanded"][j]
            a, b = box["distance2"][1], box["denominator2"][0]
            if a*10**10 < b:
                single.append(dict(index=r["index"], probe=j, hi=a, lo=b))
                break
    require([r["probe"] for r in single] == list(range(7)), "No singleton lower bound")
    return rows, single


def verify(rows, single):
    # Lean checks the final integer comparisons. The Python interval
    # construction and the physical assumptions are separate.
    src = ["import Std", "set_option autoImplicit false", "set_option maxRecDepth 2048",
           "set_option maxHeartbeats 800000",
           "namespace Probe"]
    names = []

    def theorem(name, propositions):
        names.append(name)
        src.extend(["theorem "+name+" :", "  "+" \u2227\n  ".join(propositions)+" := by",
                    "-- BEGIN_PROOF:"+name, "  decide", "-- END_PROOF:"+name])

    for k, seq in rows.items():
        require([v["index"] for v in seq] == list(range(1, 34)), "Expected all 33 admissions")
        theorem("cover"+k, [f'(10000000000 * ({a["lo"]} : Nat) \u2265 {a["hi"]})' for a in seq])
    theorem("singletons", [f'(10000000000 * ({a["hi"]} : Nat) < {a["lo"]})' for a in single])
    src.append("end Probe")
    src.extend("#print axioms Probe."+name for name in names)
    result = kernel("\n".join(src)+"\n")
    require(result.compiler_output.splitlines() ==
            [f"'Probe.{n}' does not depend on any axioms" for n in names], result.compiler_output[:600])
    return dict(status=result.status, theorems=names, sha256=result.certificate_sha256,
                lock_sha256=result.lock_sha256, axioms=[])


def center(interval):
    a, b = interval
    return mp.mpf(a+b)/(2*SCALE), mp.mpf(b-a)/(2*SCALE)


def disks(cells, targets, chosen):
    # Independent numerical cross-check. Use analytic variation of each
    # normalized factor and direct high-precision complex exponentiation.
    estimates = {str(PRIMES[n-1]): [] for n in CUTS}
    for j in chosen:
        sigma, t = SITES[j+1]
        s = mp.mpc(mp.mpf(sigma)/2, t)
        (x, u), (y, v) = map(center, targets[j])
        target, spread = mp.mpc(x, y), mp.sqrt(u*u+v*v)
        a, variation = mp.mpc(1), mp.mpf(1)
        for n, (p, cell) in enumerate(zip(PRIMES, cells, strict=True), 1):
            mu, radius = center(cell)
            q, z = mp.power(p, -mp.mpf(5)/2), mp.power(p, -s)
            A, B = 1-mu*q+q*q, 1-mu*z+z*z
            den = abs(A)*(abs(B)-radius*abs(z))
            require(den > 0, "Singular disk")
            a *= A/B
            variation *= 1+radius*abs(z*A-q*B)/den
            if n in CUTS:
                value = (abs(a-target)-abs(a)*(variation-1)-spread)/(abs(target)+spread)
                estimates[str(p)].append(float(max(0, value)))
    return estimates


def cross(data, chosen):
    forms = align(data["catalogue"]["forms"], data["eleven"]["packets"], 11)
    maps = {k: {f["index"]: f for f in data[k][name]}
            for k, name in (("base", "rows"), ("high", "rows"), ("next", "rows"), ("direct", "forms"))}
    out = []
    with mp.workdps(80):
        for f, packet, old, late, held in zip(forms, data["eleven"]["packets"], data["extension"]["rows"],
                                              data["four"]["rows"], data["fifth"]["rows"], strict=True):
            i = f["index"]
            args = [maps[key][i] for key in ("base", "high", "next")]
            cells = readings(f, old, late, held, *args, packet)[0]["expanded"]
            targets = [tuple(bounds(x, Q(1, 10**7)) for x in zip(a, b, strict=True))
                       for a, b in zip(*maps["direct"][i]["ratios"], strict=True)]
            out.append(dict(index=i, disk=disks(cells, targets, chosen)))
    return out


def run(write):
    src = pins(*SRC)
    bank = check("gas_gap.json")
    require(all(bank["tests"].values()) and bank["sites"] == list(map(list, SITES)), "Gas inputs")
    minima, best = masks(bank["rows"])
    pair = best[0]
    require(len(pair) == 2, "Expected a pair")
    rows, single = witnesses(bank["rows"], pair)
    proofs = verify(rows, single)
    disks_out = cross({k: check(k+".json") for k in NAMES}, pair)
    missing = {k: sorted(t["index"] for t in disks_out if max(t["disk"][k]) <= 1e-5) for k in rows}
    print("Smallest sets", minima, best, "kernel", proofs["status"], "disk exceptions", missing)
    finish("sites.json", src, write, minimal_covers=minima, common=best, individual=single, comparisons=rows,
           lean=proofs, disk=disks_out, disk_unconfirmed=missing,
           scope="Panel-specific selection from seven sites after seeing the exclusions. Lean checks only "
           "the final comparisons. The numerical disk method uses the same inputs and a different bound.")


if __name__ == "__main__":
    run(options(__doc__).write)
