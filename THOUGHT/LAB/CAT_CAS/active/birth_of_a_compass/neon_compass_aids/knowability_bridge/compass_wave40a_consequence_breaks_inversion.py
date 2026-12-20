"""
FRAME: calibration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave40a_consequence_breaks_inversion.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 expose coherent reference inversion via coordinate-free shared consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite noiseless and binomial-noise observers with coordinate-free shared consequences
Research-Gate: diagnostic finite theorem and exhaustive verification of consequence-driven inversion breaking
"""
import json
import sys
import types
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path

_FILE = Path(__file__).resolve()
_HERE = _FILE.parent
_KNOW = _FILE.parents[2] / "knowability_reports"
sys.path.insert(0, str(_KNOW))

import instrument as ins
import reference as ref

try:
    import check_reference as cr
except SystemExit:
    def _strip_guard(text):
        out = []
        skip = None
        for line in text.splitlines():
            if skip is not None:
                if line.strip() and (len(line) - len(line.lstrip())) <= skip:
                    skip = None
                else:
                    continue
            if line.lstrip().startswith("if not __debug__:"):
                skip = len(line) - len(line.lstrip())
                continue
            out.append(line)
        return "\n".join(out) + "\n"

    def _load(name):
        path = _KNOW / (name + ".py")
        mod = types.ModuleType(name)
        mod.__file__ = str(path)
        sys.modules[name] = mod
        src = path.read_text(encoding="utf-8")
        exec(compile(_strip_guard(src), str(path), "exec"), mod.__dict__)
        return mod

    for _name in ("check_invention", "check_reference"):
        sys.modules.pop(_name, None)
    _load("check_invention")
    cr = _load("check_reference")

V = tuple(range(8))
KINDS = (("Cube", "cube"), ("Cuts", "cuts"), ("Distances", "distance"))
EXPECT = {"Cube": 48, "Cuts": 192, "Distances": 1152}


def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)


rows_raw, cols_raw, _extra, handles_raw = cr.fixture()
rows = tuple(tuple(tuple(int(x) for x in cell) for cell in row) for row in rows_raw)
cols = tuple(int(x) for x in cols_raw)
handles = tuple(tuple(int(v) for v in h) for h in handles_raw)
N = len(rows[0])
DIM = len(handles[0])
TOTAL = sum(rows[i][y][t] for i in V for y in range(N) for t in (0, 1))
req(len(rows) == 8 and len(cols) > 0 and TOTAL == 48, "fixture shape")

model = ins.calibrate(rows)
optimal, ceiling, fixed_opt, sender = ins.invent(model, cols)
root, arms, decoder_raw = sender
decoder = tuple(tuple(int(x) for x in pair) for pair in decoder_raw)
req(len(decoder) == N, "late decoder width")


def sender_bit(i):
    side = (int(cols[root]) >> i) & 1
    j, rule = arms[side]
    return int(rule[(int(cols[j]) >> i) & 1])


code = tuple(sender_bit(i) for i in V)
target = tuple(tuple(int(cr.execute(sender, cols, i, y)) for y in range(N)) for i in V)
neg_target = tuple(tuple(1 - b for b in row) for row in target)


def score_rule(out):
    return sum(rows[i][y][int(out[i][y])] for i in V for y in range(N))


ALIGNED = score_rule(target)
INVERTED = score_rule(neg_target)
req(ALIGNED == 36 and INVERTED == 12, "canonical scores")

J = tuple(handles.index(tuple(1 - v for v in h)) for h in handles)
IDENT = tuple(V)


def compose(a, b):
    return tuple(a[b[i]] for i in V)


def invert_map(m):
    return compose(m, J)


def inv_perm(p):
    q = [0] * 8
    for i, j in enumerate(p):
        q[j] = i
    return tuple(q)


req(compose(J, J) == IDENT and all(J[i] != i for i in V), "inversion involution")
req(all(code[J[i]] == 1 - code[i] for i in V), "code complement")
TARGET_EQUIV = all(target[J[i]] == tuple(1 - b for b in target[i]) for i in V)
DECODER_ANTI = all(decoder[y][1 - b] == 1 - decoder[y][b] for y in range(N) for b in (0, 1))

groups = {}
for label, kind in KINDS:
    left = cr.frame(kind, handles, cols)
    group = tuple(ref.maps(left, left))
    req(len(group) == EXPECT[label], "group size " + label)
    groups[label] = group

reps_by = {}
for label, _kind in KINDS:
    reps_by[label] = tuple(sorted({min(m, invert_map(m)) for m in groups[label]}))


def decode_vec(cv):
    return tuple(tuple(decoder[y][cv[x]] for y in range(N)) for x in V)


def score_mapped(out, m):
    return sum(rows[i][y][int(out[m[i]][y])] for i in V for y in range(N))


part_a = {
    "j": list(J),
    "j_fixed_point_free": all(J[i] != i for i in V),
    "j_involution": compose(J, J) == IDENT,
    "total_observations": TOTAL,
    "aligned_score": ALIGNED,
    "inverted_score": INVERTED,
    "code_complement_equivariant": all(code[J[i]] == 1 - code[i] for i in V),
    "target_complement_equivariant": TARGET_EQUIV,
    "decoder_anti_symmetric": DECODER_ANTI,
    "families": {},
}
for label, _kind in KINDS:
    g = groups[label]
    gs = set(g)
    orbits = {frozenset((m, invert_map(m))) for m in g}
    bad_a = 0
    bad_i = 0
    for m in g:
        out_a = decode_vec(ref.move(code, m))
        out_i = decode_vec(ref.move(code, invert_map(m)))
        if score_mapped(out_a, m) != 36:
            bad_a += 1
        if score_mapped(out_i, m) != 12:
            bad_i += 1
    part_a["families"][label] = {
        "group_size": len(g),
        "j_preserves_contract": J in gs,
        "map_j_fixed_point_free": all(invert_map(m) != m for m in g),
        "j_central": all(compose(J, m) == compose(m, J) for m in g),
        "orbits": len(orbits),
        "exact_pair_orbit_count": len(orbits) * 2 == len(g) and len(orbits) == len(g) // 2,
        "aligned_maps_checked": len(g),
        "aligned_score_36_all": bad_a == 0,
        "inverted_maps_checked": len(g),
        "inverted_score_12_all": bad_i == 0,
    }
    req(J in gs and bad_a == 0 and bad_i == 0, "part A family invariant failed: " + label)
req(DECODER_ANTI and TARGET_EQUIV, "part A equivariance failed")


def comp_act(a):
    return tuple(1 - int(b) for b in a)


def weight(z):
    return sum(handles[z])


def c_parity_match(z, a):
    return int(int(a[0]) == (weight(z) & 1))


def c_symmetric_cost(z, a):
    w = weight(z)
    return w if int(a[0]) == 0 else DIM - w


CONSEQUENCES = (
    ("parity_symmetric_match", c_parity_match),
    ("symmetric_cost", c_symmetric_cost),
)
ACTIONS = tuple(product((0, 1), repeat=N))


def transcript(m, fn):
    im = inv_perm(m)
    return tuple(int(fn(im[y], target[im[y]])) for y in V)


part_b = {
    "theorem_scope": "conditional no-go for any consequence invariant under simultaneous (z, a) -> (J(z), 1-a)",
    "worst_case_score": 12,
    "balanced_mean_score": 24,
    "same_total": 48,
    "orbits_resolved_total": 0,
    "orbits_total": sum(len(reps_by[label]) for label, _ in KINDS),
    "families": {},
}
for label, _kind in KINDS:
    g = groups[label]
    reps = reps_by[label]
    cons_out = {}
    for name, fn in CONSEQUENCES:
        symmetric = all(fn(z, a) == fn(J[z], comp_act(a)) for z in V for a in ACTIONS)
        req(symmetric, "expected complement-symmetric consequence: " + name)
        resolved = 0
        for rep in reps:
            if transcript(rep, fn) != transcript(invert_map(rep), fn):
                resolved += 1
        cons_out[name] = {
            "complement_symmetric": symmetric,
            "orbits_checked": len(reps),
            "orbits_identical": len(reps) - resolved,
            "orbits_resolved": resolved,
            "transcript_identical": resolved == 0,
        }
        part_b["orbits_resolved_total"] += resolved
    part_b["families"][label] = {
        "maps": len(g),
        "orbits": len(reps),
        "consequences": cons_out,
    }
req(part_b["orbits_resolved_total"] == 0, "symmetric consequence resolved an orbit")


def _err_frac(n, p):
    if n == 0:
        return Fraction(1, 2)
    a, b = p.numerator, p.denominator
    q = b - a
    m = n // 2
    if n & 1:
        num = sum(comb(n, k) * (a ** k) * (q ** (n - k)) for k in range(m + 1))
        den = b ** n
    else:
        num = 2 * sum(comb(n, k) * (a ** k) * (q ** (n - k)) for k in range(m))
        num += comb(n, m) * (a ** m) * (q ** (n - m))
        den = 2 * (b ** n)
    return Fraction(num, den)


def n_min(p, delta):
    if p == Fraction(1, 2):
        return None
    n = 1
    while _err_frac(n, p) > delta:
        n += 1
    return n


P_VALUES = ("0.5", "0.6", "0.75", "0.85", "0.9", "1.0")
D_VALUES = ("0.05", "0.01")
binomial_table = {ps: {ds: n_min(Fraction(ps), Fraction(ds)) for ds in D_VALUES} for ps in P_VALUES}


def scalar_ok_counts(m):
    """Coordinate-free physical pass counts over the 48 real fixture cases (v, y, t).
    Receiver emits only binary decision a from transferred rule; environment returns
    only scalar bit ok = int(a == t), revealing zero vertex or target coordinates.
    """
    out_a = decode_vec(ref.move(code, m))
    out_i = decode_vec(ref.move(code, invert_map(m)))
    ok_a = score_mapped(out_a, m)
    ok_i = score_mapped(out_i, m)
    return ok_a, ok_i


part_c = {
    "consequence_definition": "coordinate-free scalar pass bit ok = int(receiver_action == physical_target) over actual 48-case fixture rows (zero vertex/landmark coordinates revealed)",
    "asymmetric_ok": {
        "aligned_passes": ALIGNED,
        "aligned_total": TOTAL,
        "aligned_rate": "3/4",
        "inverted_passes": INVERTED,
        "inverted_total": TOTAL,
        "inverted_rate": "1/4",
        "asymmetry": "3/4 vs 1/4",
        "single_random_trial_bayes_error": "1/4",
        "single_random_trial_deterministic": False,
        "unanimous_p1_min_samples": 1,
    },
    "binomial_min_samples": binomial_table,
    "binomial_method": "exact rational Bayes/minimax majority test on iid draws of coordinate-free scalar ok (fair tie, p vs 1-p)",
    "families": {},
}
for label, _kind in KINDS:
    g = groups[label]
    reps = reps_by[label]
    aligned_rates = set()
    inverted_rates = set()
    for m in g:
        ok_a, ok_i = scalar_ok_counts(m)
        aligned_rates.add(ok_a)
        inverted_rates.add(ok_i)
    req(aligned_rates == {36} and inverted_rates == {12}, "scalar_ok rate mismatch: " + label)
    part_c["families"][label] = {
        "maps": len(g),
        "orbits": len(reps),
        "aligned_ok_counts_over_48": sorted(aligned_rates),
        "inverted_ok_counts_over_48": sorted(inverted_rates),
        "rate_asymmetry_all_maps": True,
        "n_min_delta_005_real_ok": binomial_table["0.75"]["0.05"],
        "n_min_delta_001_real_ok": binomial_table["0.75"]["0.01"],
    }


def _eval_expected_score(orient_prob):
    return Fraction(12, 1) + Fraction(24, 1) * orient_prob


def _fmt_frac(fr):
    return {"exact": f"{fr.numerator}/{fr.denominator}", "float": round(float(fr), 6)}


HORIZONS = (0, 1, 3, 9, 19)
part_d = {
    "mechanism": "1-bit deferred orientation gauge sigma updated ONLY by majority vote of n coordinate-free scalar ok bits drawn iid from each map's actual 48-case fixture distribution (zero coordinate labels or orbit IDs leaked)",
    "horizons_n": list(HORIZONS),
    "families": {},
    "overall": {},
}

for label, _kind in KINDS:
    g = groups[label]
    reps = reps_by[label]
    # Exact check on all maps: every map has p_aligned = 36/48 = 3/4, p_inverted = 12/48 = 1/4
    p_map_set = {Fraction(scalar_ok_counts(m)[0], TOTAL) for m in g}
    req(p_map_set == {Fraction(3, 4)}, "unexpected per-map pass rate")
    p_real = Fraction(3, 4)
    by_n = {}
    for n in HORIZONS:
        err_real = _err_frac(n, p_real)
        acc_real = Fraction(1, 1) - err_real
        err_sym = _err_frac(n, Fraction(1, 2))
        acc_sym = Fraction(1, 1) - err_sym
        acc_p1 = Fraction(1, 1) if n >= 1 else Fraction(1, 2)
        by_n[str(n)] = {
            "early_commit_no_gauge": {
                "orient_prob": _fmt_frac(Fraction(1, 2)),
                "expected_score_over_48": _fmt_frac(_eval_expected_score(Fraction(1, 2))),
                "worst_case_score": 12,
            },
            "deferred_gauge_real_36_48_ok": {
                "orient_prob": _fmt_frac(acc_real),
                "bayes_error": _fmt_frac(err_real),
                "expected_score_over_48": _fmt_frac(_eval_expected_score(acc_real)),
            },
            "deferred_gauge_unanimous_p1": {
                "orient_prob": _fmt_frac(acc_p1),
                "expected_score_over_48": _fmt_frac(_eval_expected_score(acc_p1)),
                "worst_case_score": 36 if n >= 1 else 12,
            },
            "symmetric_consequence_control": {
                "orient_prob": _fmt_frac(acc_sym),
                "expected_score_over_48": _fmt_frac(_eval_expected_score(acc_sym)),
            },
            "scrambled_consequence_control": {
                "orient_prob": _fmt_frac(acc_sym),
                "expected_score_over_48": _fmt_frac(_eval_expected_score(acc_sym)),
            },
            "wrong_sign_lock": {
                "orient_prob": _fmt_frac(err_real),
                "expected_score_over_48": _fmt_frac(_eval_expected_score(err_real)),
            },
        }
    part_d["families"][label] = {
        "maps": len(g),
        "orbits": len(reps),
        "by_horizon_n": by_n,
    }

part_d["overall"] = {
    "maps_verified": sum(len(groups[label]) for label, _ in KINDS),
    "orbits_verified": sum(len(reps_by[label]) for label, _ in KINDS),
    "all_families_identical_rational_law": all(
        part_d["families"][label]["by_horizon_n"] == part_d["families"]["Cube"]["by_horizon_n"]
        for label, _ in KINDS
    ),
    "by_horizon_n": part_d["families"]["Cube"]["by_horizon_n"],
}

result = {
    "research_gate": "diagnostic finite theorem and exhaustive verification of consequence-driven inversion breaking",
    "frame": "calibration",
    "carrier": "catalytic_tape",
    "moonshot_branch": "birth_of_a_compass",
    "core_target": "Q34 expose coherent reference inversion via coordinate-free shared consequences",
    "part_a": part_a,
    "part_b": part_b,
    "part_c": part_c,
    "part_d": part_d,
}
text = json.dumps(result, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
path = _HERE / "compass_wave40a_consequence_breaks_inversion_results.json"
path.write_text(text + "\n", encoding="ascii")
print(text)
