"""Adversarial source construction and scoring against a fixed four-word reader.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import json
from source import HERE, check, R, HALF, source, cat_check
from design import receipt
from observer import SCALE, read


def word(x):
    k = (x*SCALE+HALF).floor().unique_fmpz()
    check(k is not None, ("unresolved rounding", x))
    return int(k)


def cross(a, b):
    return [a[i-2]*b[i-1]-a[i-1]*b[i-2] for i in range(3)]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def fit(columns, desired):
    # Cramer's rule on three rows only. Nonsingularity and signs by Arb.
    a, b, c = columns
    det = dot(a, cross(b, c))
    check(0 not in det, ("rank", det))
    weights = [dot(desired, cross(x, y))/det for x, y in ((b, c), (c, a), (a, b))]
    check(all(w > 0 for w in weights), ("positive", weights))
    return weights


def combine(bank, weights, key):
    return [dot(weights, row) for row in zip(*(d[key] for d in bank), strict=True)]


def run(e):
    plan = e["forecast"]
    h, m, n, p, q = e["h"], plan["m"], plan["n"], e["p"], e["q"]
    t = e["modes"][0][0]
    def wave(d, k, mode=1):
        return source(d, k, t, h, p, q, m, n, mode)
    target, *donors = [wave(*pair) for pair in e["modes"]]
    alt = wave(t, 0, 2)
    records = {}
    def test(name, bank, weights, expected):
        packet = combine(bank, weights, "packet")
        words = list(map(word, packet))
        result = read(plan, words)
        check(result["verdict"] == expected, (name, result))
        a2 = dot(weights, [x["a2"] for x in bank])/packet[0]
        children = combine(bank, weights, "children")
        row = dict(result, words=words, amplitudes=list(map(float, weights)),
                   gas_children=list(map(word, children)),
                   a2_per_parent=float(a2), a2_rejects=word(a2) != 0,
                   raw_left=list(map(float, combine(bank, weights, "raw"))))
        records[name] = row
        return packet
    ref = test("target", [target], [R(1)], "unresolved")
    test("other_character", [alt], [R(1)], "unresolved")
    test("same_field_mix", [target, alt], [HALF, HALF], "unresolved")
    check(0 not in ref[1]*alt["packet"][0]-ref[0]*alt["packet"][1], "within-field rank")
    for i, donor in enumerate(donors):
        test("single_"+str(i), [donor], [R(1)], "foreign")
    for name, keep in (("keep_m", 2), ("keep_n", 3)):
        idx = (0, 1, keep)
        data = [[w["packet"][i] for i in idx] for w in donors]
        weights = fit(data, [ref[i] for i in idx])
        packet = test(name, donors, weights, "foreign")
        # The reserved coordinate is read only after constructing the rival.
        row = records[name]
        check(all(0 in packet[i]-ref[i] and row["words"][i] == records["target"]["words"][i]
                  for i in idx), name)
        check(row["gas_children"] == records["target"]["gas_children"], "restriction")
        check(0 not in packet[5-keep]-ref[5-keep], "held out")
        check(row["first_rejects"] == (keep == 3) and row["second_rejects"] == (keep == 2),
              "individual mirror")
        row["held_out_delta"] = float(packet[5-keep]-ref[5-keep])
        row["min_weight_lower"] = float(min(w.lower() for w in weights))
    test("tiny", [target, donors[-1]], [R(1), R(2)**-96], "unresolved")
    check(records["tiny"]["words"] == records["target"]["words"], "finite resolution")
    # A signed combination can be in both defect kernels.
    defects = [[w["packet"][i+2]-w["packet"][i] for w in donors] for i in (0, 1)]
    null = cross(*defects)
    check(any(v < 0 for v in null) and any(v > 0 for v in null), "sign")
    signed = [v/null[0] for v in null]
    z = test("signed", donors, signed, "unresolved")
    check(0 in z[2]-z[0] and 0 in z[3]-z[1], "nullspace")
    # The same two independent in-field responses can absorb small foreigners
    # in any three-coordinate projection. Check nonzero ordinary determinant.
    return dict(target=t, h=h, sources=[{k: w[k] for k in ("d","crosscheck","rows")}
                                        for w in [target, *donors, alt]],
                records=records)


if __name__ == "__main__":
    cases = [e for e in json.loads((HERE/"forecast.json").read_text()) if e["candidates"]]
    audit = dict(catos=cat_check(sorted({d for e in cases for d, k in e["modes"]})), cases=[])
    for case in cases:
        result = run(case)
        print(result["target"], [result["records"][name]["held_out_delta"]
                                 for name in ("keep_m", "keep_n")], flush=True)
        audit["cases"].append(result)
    receipt("signals.json", audit)
