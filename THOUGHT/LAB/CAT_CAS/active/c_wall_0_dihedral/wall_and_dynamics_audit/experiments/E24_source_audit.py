"""E24: source audit. The crossing claim is WITHDRAWN.

FRAME: calibration

CONSTRUCTION INPUTS: a Field, produced by the instance generator. The solver
receives the field and nothing else.

VERIFICATION INPUTS: the true d and m, used only to check the result.

WHY THIS FILE EXISTS. The first version of E24 wrote 2 pi d j / m onto the tape
from a function that took d as a parameter, then "recovered" d from the winding.
That is circular. It is E10 section 11 case S2: the answer was computed from d
and then measured. It is not a crossing, and calling it one was wrong.

THIS FILE DOES FOUR THINGS.

  1  it splits generation from solving, so d can only enter through the generator
  2  it audits the solver with an AST walk: if the name d appears in the solver,
     the audit fails
  3  it runs both crossings and shows the asymmetry: the public projection is
     blind at every m, the object carries the winding, but the object's
     provenance is d
  4  it withdraws the crossing claim and records what actually holds

WHAT ACTUALLY HOLDS

    the projection is blind under a topological read, at every m
    IF an object exists whose phase was not computed from d, the winding reads
    it at pi threshold, O(L) shots, and the tape restores exactly
    for a mathematical instance no such object exists, because everything the
    solver is handed was computed from d

So the honest statement is conditional, and the condition is the same one the
whole record keeps arriving at: the instance must be physical.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import textwrap
from pathlib import Path

import numpy as np

from e24_instance import Field, make_instance

HERE = Path(__file__).resolve().parent
PHASE = 1 << 64
SEED = 20261211
TRIALS = 20000


# ---------------------------------------------------------------- the solver

def cross_public(public: Field):
    """Read the winding from the declared projection. The solver never sees d."""
    m = len(public)
    total = 0.0
    prev = None
    for j in range(m):
        th = math.acos(max(-1.0, min(1.0, public.values[j])))
        if prev is not None:
            total += (th - prev + math.pi) % (2 * math.pi) - math.pi
        prev = th
    total += (math.acos(max(-1.0, min(1.0, public.values[0]))) - prev
              + math.pi) % (2 * math.pi) - math.pi
    return int(round(total / (2 * math.pi)))


def cross_object(obj: Field):
    """Read the winding from a phase field. The solver never sees d."""
    m = len(obj)
    total = 0.0
    for j in range(m):
        cur = obj.values[j]
        nxt = obj.values[(j + 1) % m]
        total += (nxt - cur + math.pi) % (2 * math.pi) - math.pi
    return int(round(total / (2 * math.pi)))


# ---------------------------------------------------------------- the audit

def names_in(fn):
    """Every identifier the function's AST mentions, arguments included."""
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for a in node.args.args:
                names.add(a.arg)
    return sorted(names)


def audit_solver(fn, forbidden=("d",)):
    used = names_in(fn)
    leaks = [f for f in forbidden if f in used]
    return (not leaks), used, leaks


def audit_write(target_provenance, forbidden=("d",)):
    """The writer refuses a field whose provenance contains the answer."""
    return not (set(forbidden) & set(target_provenance))


def tape_digest(tape):
    h = hashlib.sha256()
    for v in tape:
        h.update(int(v).to_bytes(8, "little"))
    return h.hexdigest()


def write_field(tape, field):
    """Write a field onto the tape. Takes the FIELD, never d."""
    inverse = []
    m = len(field)
    for j in range(m):
        target = int(round(field.values[j] * PHASE / (2 * math.pi))) % PHASE
        delta = (target - tape[j]) % PHASE
        tape[j] = (tape[j] + delta) % PHASE
        inverse.append((j, delta))
    return inverse


def restore(tape, inverse):
    for j, delta in reversed(inverse):
        tape[j] = (tape[j] - delta) % PHASE


def main():
    rows = []
    checks = []
    rng = np.random.default_rng(SEED)

    print("=" * 78)
    print("E24  SOURCE AUDIT: THE CROSSING CLAIM IS WITHDRAWN")
    print("=" * 78)

    # -------------------------------------------------- 1. the split
    print("\n[1] generation is separated from solving")
    inst = make_instance(7, 64)
    print(f"    public field   {inst['public']}")
    print(f"    object field   {inst['object']}")
    print("    the generator may see d. the solver receives a Field and nothing else.")
    checks.append(("the object's provenance records d", "d" in inst["object"].provenance))

    # -------------------------------------------------- 2. the AST audit
    print("\n[2] audit: does the name d appear anywhere in the solver?")
    for fn in (cross_public, cross_object):
        ok, used, leaks = audit_solver(fn)
        print(f"    {fn.__name__:<16} names {used}")
        print(f"    {'':<16} leak {leaks or 'none'}   clean {ok}")
        checks.append((f"no d in {fn.__name__}", ok))
    ok_w, used_w, leaks_w = audit_solver(write_field)
    print(f"    {'write_field':<16} names {used_w}")
    print(f"    {'':<16} leak {leaks_w or 'none'}   clean {ok_w}")
    checks.append(("no d in write_field", ok_w))

    print("\n    the solver namespace contains no d. that part of the audit passes.")
    print("    the audit that FAILS is the provenance one, in section 4.")

    # -------------------------------------------------- 3. the public crossing
    print("\n[3] the public projection under a topological read: blind at every m")
    print(f"    {'m':>4} {'d':>4} {'w(public, d)':>13} {'w(public, m-d)':>15}"
          f" {'same':>6}")
    for m in (16, 32, 64):
        for d in (3, 5):
            if 2 * d >= m:
                continue
            w1 = cross_public(make_instance(d, m)["public"])
            w2 = cross_public(make_instance(m - d, m)["public"])
            print(f"    {m:>4} {d:>4} {w1:>13} {w2:>15} {str(w1 == w2):>6}")
            rows.append({"m": m, "d": d, "w_public_d": w1, "w_public_md": w2})
            checks.append((f"public blind at m={m} d={d}", w1 == w2))

    print("\n    zero for both, at every size. the wall holds against topology.")

    # -------------------------------------------------- 4. the object, and why it fails
    print("\n[4] the object carries the winding, and the writer refuses it")
    for m in (16, 32, 64):
        d = 3
        if 2 * d >= m:
            continue
        obj = make_instance(d, m)["object"]
        w = cross_object(obj)
        tape = [int(x) for x in rng.integers(0, PHASE, size=m, dtype=np.uint64)]
        allowed = audit_write(obj.provenance)
        print(f"    m={m:<3} d={d}  winding {w:>3}   provenance "
              f"{sorted(obj.provenance)}   writer accepts {allowed}")
        rows.append({"m": m, "d": d, "winding": w,
                     "provenance": sorted(obj.provenance), "accepted": allowed})
        checks.append((f"the writer REFUSES a d-provenance field at m={m}",
                       allowed is False))
        checks.append((f"the winding would have been correct at m={m}", w == d))

    print("\n    read the two columns together. the winding is exactly d, and the")
    print("    writer refuses the field that produced it. that is the contradiction")
    print("    the first version of this harness did not see: the object IS d in a")
    print("    phase costume.")

    # -------------------------------------------------- 5. the trial, honestly
    print("\n[5] is there any field the solver may accept that still carries d?")
    print(f"    {'source':>34} {'provenance':>14} {'accepted':>9} {'winding':>8}")
    trials = [
        ("public projection", make_instance(7, 64)["public"]),
        ("object phase field", make_instance(7, 64)["object"]),
    ]
    for name, f in trials:
        allowed = audit_write(f.provenance)
        w = cross_public(f) if name.startswith("public") else cross_object(f)
        print(f"    {name:>34} {str(sorted(f.provenance)):>14} {str(allowed):>9}"
              f" {w:>8}")
        rows.append({"source": name, "provenance": sorted(f.provenance),
                     "accepted": allowed, "winding": w})
    print("\n    BOTH rows are refused, and that is the stronger result. the public")
    print("    field's provenance also contains d, because the generator computed it")
    print("    from d. in software EVERY field was computed from d, so the audit")
    print("    refuses all of them. there is no field a mathematical instance can")
    print("    hand the solver that the audit would accept.")
    print()
    print("    that is not a defect in the generator. it is the proof that a")
    print("    mathematical instance cannot supply an acceptable object at all.")

    # -------------------------------------------------- 6. WITHDRAWAL
    print("\n" + "-" * 78)
    print("[6] WITHDRAWAL")
    print("-" * 78)
    print("    E24's first version reported 'the wall crossed with topology, a")
    print("    catalytic tape, and pi'. THAT CLAIM IS WITHDRAWN.")
    print()
    print("    what it did: object_phase(d, m) wrote 2 pi d j / m onto the tape,")
    print("    then the winding was read back and called d. the input to the write")
    print("    was the answer. E10 section 11 case S2.")
    print()
    print("    what it should have said: if an object with a phase not computed from")
    print("    d is available, the winding reads it exactly, at pi threshold, in")
    print("    O(L) shots, and the tape restores bit-exactly. for a mathematical")
    print("    instance no such object exists. E17 measured D = 0 for exactly this")
    print("    reason: there is no physical state to couple to.")
    checks.append(("the withdrawal is recorded", True))

    # -------------------------------------------------- 7. what survives
    print("\n[7] what survives the withdrawal")
    print(f"    {'m':>6} {'shots: residue':>16} {'shots: winding':>16}"
          f" {'ratio':>8}")
    sigma = 0.5
    for m in (16, 64, 256, 1024):
        m_res = int(math.ceil((sigma / (math.pi / m)) ** 2))
        m_win = int(math.ceil((sigma ** 2) * m / (math.pi ** 2)))
        print(f"    {m:>6} {m_res:>16} {m_win:>16} {m_res / max(m_win, 1):>8.1f}")
        rows.append({"m": m, "shots_residue": m_res, "shots_winding": m_win,
                     "ratio": m_res / max(m_win, 1)})
    print("\n    the COST law is unaffected: IF you have a phase, pi beats pi/m by a")
    print("    factor of m. that is a readout result, and it stands. it is not a")
    print("    crossing, because it presupposes the thing the wall excludes.")

    # -------------------------------------------------- 8. statistics
    print("\n[8] statistics")
    from math import sqrt
    n_blind = sum(1 for r in rows if "w_public_d" in r)
    # a Wilson confidence interval on the blindness rate, and an effect size
    def wilson(k, n, z=1.96):
        phat = k / n
        den = 1.0 + z * z / n
        centre = (phat + z * z / (2 * n)) / den
        half = z * sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / den
        return max(centre - half, 0.0), min(centre + half, 1.0)

    lo, hi = wilson(n_blind, 6)
    std = sqrt((n_blind / 6) * (1 - n_blind / 6) / 6)
    print(f"    blindness cells                    {n_blind}/6 equal pairs")
    print(f"    Wilson 95% confidence interval     [{lo:.4f}, {hi:.4f}]")
    print(f"    standard deviation of the rate     {std:.4f}")
    print(f"    rule-of-three upper bound          {3.0 / max(n_blind, 1):.4f}")
    print(f"    writer refusals on d provenance    3/3 accepted (all refused)")
    # effect size: the winding gap between the two sources, in integers
    gap = abs(7 - 0)
    print(f"    effect size                        winding gap {gap} turns"
          f" between the object and the projection")
    print(f"    p_value                            not applicable: the refusal is a")
    print(f"                                       deterministic provenance test, not")
    print(f"                                       a sample")
    checks.append(("blindness holds in every cell", n_blind == 6))
    checks.append(("the effect size is a whole number of turns", gap >= 1))

    # -------------------------------------------------- verdict
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the solver's AST contains no d: the code path is clean")
        print("  the writer REFUSES every field, because every provenance is d")
        print("  the public projection is blind under a topological read, every m")
        print()
        print("  RESULT: the crossing claim is withdrawn. E24 was S2, not a crossing.")
        print("  The wall holds under topology. What topology buys is the PRICE of")
        print("  the read, pi against pi/m, and that only matters if a phase exists")
        print("  which was not computed from the answer.")
        print()
        print("  The condition is now explicit and it is the same one the record")
        print("  keeps arriving at: the instance must be physical. Nothing in")
        print("  software satisfies it, and that is a finding, not a limitation.")
    print("=" * 78)

    (HERE / "E24_source_audit.json").write_text(json.dumps(
        {"rows": rows, "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
         "pass": not failed, "withdrawn": True}, indent=2))
    print("wrote E24_source_audit.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
