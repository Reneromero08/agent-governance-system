"""Independent arithmetic, matching, control and zero checks after unblinding.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit41.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from decimal import Decimal as D, getcontext
from itertools import combinations
from math import fsum
import re

from base41 import BANDS, HERE, KNOWN, NEW, P, check, finish, folder, load, options, pins, require

getcontext().prec = 60
METHODS = ("primary", "joint", "inward", "zero")


def number(x):
    return D(str(x))


def close(a, b):
    require(abs(number(a)-number(b)) <= D("2e-10")*(1+abs(number(b))), "Solve mismatch")


def exhaustive(row):
    """Solve independently in normalized coordinates for the recorded decimals."""
    columns = [list(map(number, site)) for site in row["sites"]]
    require(len(columns) == 17, "Site count")
    s, w, m = [], [], []
    for _, a, b, h, y, *parts in columns:
        require(h > 0 and b != 0 and all(v >= 0 for v in parts), "Invalid budget")
        close(h, sum(parts))
        s.append(a/b)
        w.append(h/abs(b))
        m.append(y/b)
    all_pairs = {}
    for i, j in combinations(range(17), 2):
        gap = abs(s[i]-s[j])
        if gap:
            all_pairs[i, j] = ((w[i]+w[j])/gap, (abs(s[j])*w[i]+abs(s[i])*w[j])/gap,
                               gap*abs(columns[i][2]*columns[j][2]))
    ix = min(all_pairs, key=lambda ij: all_pairs[ij][0])
    iz = min(all_pairs, key=lambda ij: all_pairs[ij][1])
    both = min(all_pairs, key=lambda ij: max(all_pairs[ij][:2]))
    det = max(all_pairs, key=lambda ij: all_pairs[ij][2])
    best = min(range(17), key=lambda i: (w[i]+2)/abs(s[i]))
    for name, expected in dict(primary=ix, joint=both, maxdet=det, fixed=(8, 10),
                               inward=(8,), turn=(10,), best=(best,), zero=()).items():
        entry = row["estimates"][name]
        require(tuple(entry["sites"]) == expected, "Placement differs")
        if len(expected) == 2:
            i, j = expected
            rx, rz, _ = all_pairs[i, j]
            close(entry["radii"][0], rx)
            close(entry["radii"][1], rz)
            x = (m[i]-m[j])/(s[i]-s[j])
            z = m[i]-s[i]*x
        else:
            x = m[expected[0]]/s[expected[0]] if expected else D(0)
            z = D(0)
        close(entry["raw"][0], x)
        close(entry["raw"][1], z)
    # The normal equations give a second implementation of unweighted LS.
    aa = sum(a*a for _, a, *_ in columns)
    ab = sum(a*b for _, a, b, *_ in columns)
    bb = sum(b*b for _, a, b, *_ in columns)
    ay = sum(a*y for _, a, b, h, y, *_ in columns)
    by = sum(b*y for _, a, b, h, y, *_ in columns)
    x, z = row["estimates"]["all"]["raw"]
    close(x, (ay*bb-by*ab)/(aa*bb-ab*ab))
    close(z, (by*aa-ay*ab)/(aa*bb-ab*ab))
    sl = sorted(s[i] for i in ix)
    return (min(sl), max(sl), ix == iz == both)


def ticks(v):
    require(len(v) == 3 and 0 < v[0] < v[1] < v[2], "Ordinal failure")
    return [int(number(z)*10**9) for z in v]


def reciprocal(wave, forecasts):
    left = [ticks(w["first_three"]) for w in wave]
    right = [ticks(z[:3]) for z in forecasts]
    edges = []
    for i, (a, b, c) in enumerate(left):
        for j, (d, e, f) in enumerate(right):
            distance = max(abs(a-d), abs(b-e), abs(c-f))
            if distance <= 30_000_000:
                edges.append([i, j, distance])
    pairs = [[i, j] for i, j, cost in edges
             if all(err > cost for a, b, err in edges if (a == i) != (b == j))]
    return dict(pairs=pairs, eligible=edges)


def align(k, short):
    generated = k not in KNOWN
    raw = load(folder(k)+("candidates.json" if generated else "reference_inputs.json"))["forms"]
    joined = {}
    for t in raw:
        src = t["first"] if generated else t["coefficients"]
        key = tuple(format(float(src[p-1]), ".6f") for p in P)
        require(key not in joined, "Duplicate")
        v = t["second"] if generated else src
        joined[key] = (t["index"], number(v[40]), number(v[42]))
    ordered = [joined.pop(tuple(format(float(p), ".6f") for p in row)) for row in short]
    require(not joined and len(ordered) == len(raw), "Panel not exhausted")
    return ordered

def panel(k, data):
    rows, pairs, forecasts, known, result = [d["panels"][k] for d in data]
    labels = align(k, known)
    wave = load(folder(k)+"waves.json")["forms"]
    refs = {v["index"]: number(v["searches"][1]["zeros"][3])
            for v in load(folder(k)+"references.json")["forms"]}
    require(len(rows) == len(known) == len(forecasts) == len(refs) == len(wave), "Incomplete")
    lo, hi, same = zip(*(exhaustive(r) for r in rows), strict=True)
    misses = {}
    for method, summary in result["weights"].items():
        bad = set()
        for j, key in enumerate(("x41", "x43")):
            gaps = {}
            for t, r in zip(labels, rows, strict=True):
                raw = number(r["estimates"][method]["raw"][j])
                gaps[t[0]] = abs(max(-2, min(2, raw))-t[j+1])
            failed = {i for i in gaps if gaps[i] > D(".01")}
            if not j:
                misses[method] = failed
            bad.update(failed)
            require(failed == set(summary[key]["missed"]), "Error threshold")
            close(fsum(gaps.values())/len(gaps), summary[key]["mean"])
        require(len(rows)-len(bad) == summary["both"], "Joint count")
    for method in METHODS:
        z = [v[method] for v in forecasts]
        mapping = reciprocal(wave, z)
        require(mapping == pairs[method], "Nonreciprocal decision")
        right = {j for i, j in mapping["pairs"] if labels[j][0] == wave[i]["index"]}
        valid = {j for j, xs in enumerate(z) if len(xs) == 4 and xs[3] > xs[2] and
                 abs(number(xs[3])-refs[labels[j][0]]) <= D(".03")}
        joint = right & valid
        count = len([j for j in joint if labels[j][0] not in misses[method]])
        scores = result["nodes"][method]
        require((len(right), len(valid), len(joint), count) ==
                tuple(scores[key] for key in ("correct", "fourth", "both", "with_41")),
                "Identity or independent fourth score differs")
    require(len(rows) == sum(same) and min(lo) > 0, "Common optimum claim failed")
    return dict(rows=len(rows), same_x_z_joint=sum(same), min_selected_slope=float(min(lo)),
                max_selected_slope=float(max(hi)), checked_forecasts=len(rows)*len(METHODS))


def main(write):
    names = ("fits.json", "matches.json", "forecasts.json", "prefixes.json", "results.json")
    data = [check(f) for f in names]
    frozen = pins("audit41.py", "FREEZE.md", *names, *data[-1]["sources"])
    seals = re.findall(r"^\| ([\w.]+) \| ([a-f0-9]{64}) \|$", (HERE/"FREEZE.md").read_text(), re.M)
    require(len(seals) == 5 and all(frozen[name] == h for name, h in seals), "Seal drift")
    out = {k: panel(k, data) for k in BANDS}
    print(sum(v["same_x_z_joint"] for v in out.values()), "same optimal pair")
    print(sum(v["checked_forecasts"] for v in out.values()), "checked forecasts")
    finish("audit.json", frozen, write, panels=out)


if __name__ == "__main__":
    main(options(__doc__).write)
