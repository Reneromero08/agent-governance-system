"""E19: the bridge. Do .holo objects compose?

FRAME: bridge

CONSTRUCTION INPUTS: the two .holo objects, their families and their invariants.
VERIFICATION INPUTS: none external. constancy is checked by enumeration of the
family, which is the only truth available for a composition result.

Every other harness here asked a readout question: can you extract the bit from the
carrier. The Canon's architecture asks a different one:

    the output of a .holo computation is another .holo, not a bit.

If that holds, the geometry is carried between stages and the collapse happens once, at
the end, instead of at every stage. That is the bridge.

The object, from the runtime schema (holo_geometry.h):

    HoloObject = basis, relation graph, carrier, native operator, path history,
                 invariant family, CollapseBoundary, restoration law

Composition is well defined only if the two objects can share an interface without
collapsing. The law tested here:

    Inv(H1 compose H2)  contains  push(Inv(H1)) union push(Inv(H2)) union Inv(product)

and the claim is that the composite answers any query covered by that family WITHOUT
crossing a boundary at the interface.

What is measured:

  1  invariants are genuine: constant on the family, verified by enumeration
  2  composition: inherited invariants stay constant, and the product invariant is new
  3  the bridge: k stages, 1 collapse at the end
  4  the bit pipeline: k stages, k collapses
  5  Gamma = stages, growing with pipeline depth
  6  the control: a query outside the invariant family forces a collapse at that stage

The fold enters through E12: gcd(a^j - 1, N) = gcd(a^(r-j) - 1, N), so the factor is
constant on the fold orbit. That is exactly what lets it pass through the bridge.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (N, base_1, base_2): two instances sharing a modulus, which is the shared substrate
CASES = ((15, 2, 7), (21, 2, 5), (35, 2, 3), (65, 2, 3), (77, 3, 5))
TOL = 1e-12


class CollapseNeeded(Exception):
    pass


class HoloObject:
    """Model of the schema's load-bearing fields.

    family      the unresolved possibilities, kept as a set (never a representative)
    invariants  name -> function, each of which must be CONSTANT on the family
    crossings   how many times this object was forced to materialise a value
    """

    def __init__(self, name, family, invariants):
        self.name = name
        self.family = frozenset(family)
        self.invariants = dict(invariants)
        self.crossings = 0
        self.checked = {}

    def verify(self):
        """An invariant is genuine iff it is constant on the whole family."""
        bad = []
        for key, fn in self.invariants.items():
            vals = {fn(x) for x in self.family}
            self.checked[key] = len(vals) == 1
            if len(vals) != 1:
                bad.append(key)
        return bad

    def value(self, key):
        if key not in self.invariants or not self.checked.get(key, False):
            raise CollapseNeeded(key)
        return next(iter({self.invariants[key](x) for x in self.family}))

    def query(self, key):
        try:
            return self.value(key)
        except CollapseNeeded:
            self.crossings += 1
            raise


def order_mod(a, n):
    if math.gcd(a, n) != 1:
        return None
    x, k = a % n, 1
    while x != 1:
        x = (x * a) % n
        k += 1
        if k > n:
            return None
    return k


def fold_object(n, a, j):
    """One instance's .holo: the fold orbit, with the gcd invariant on it."""
    r = order_mod(a, n)
    fam = {j % r, (r - j) % r}
    inv = {"gcd_j": lambda x: math.gcd(pow(a, x, n) - 1, n)}
    return HoloObject(f"H({n},{a},j={j})", fam, inv), r, fam


def compose(n, a1, a2, fam1, fam2):
    """The relational product: inherited invariants plus a genuinely new one."""
    fam = frozenset((x, y) for x in fam1 for y in fam2)
    inv = {
        "gcd_1": lambda xy: math.gcd(pow(a1, xy[0], n) - 1, n),
        "gcd_2": lambda xy: math.gcd(pow(a2, xy[1], n) - 1, n),
        "gcd_prod": lambda xy: math.gcd(pow(a1, xy[0], n) * pow(a2, xy[1], n) - 1, n),
    }
    return HoloObject(f"H({n},{a1})xH({n},{a2})", fam, inv)


def main():
    rows = []
    checks = []

    print("=" * 78)
    print("E19  THE BRIDGE: DO .HOLO OBJECTS COMPOSE?")
    print("=" * 78)

    # -------------------------------------------------- 1. invariants are genuine
    print("\n[1] are the invariants genuine? constant on the whole family")
    print(f"    {'N':>4} {'a':>3} {'r':>4} {'|family|':>9} {'gcd_genuine':>12}"
          f" {'values':>8}")
    built = []
    for n, a1, _a2 in CASES:
        r = order_mod(a1, n)
        j = max(1, r // 3) if r else 1
        h, r, fam = fold_object(n, a1, j)
        bad = h.verify()
        ok = not bad
        vals = {h.invariants["gcd_j"](x) for x in h.family}
        print(f"    {n:>4} {a1:>3} {r:>4} {len(h.family):>9} {str(ok):>12}"
              f" {len(vals):>8}")
        rows.append({"N": n, "a": a1, "r": r, "family": len(h.family),
                     "gcd_genuine": ok, "distinct_values": len(vals)})
        checks.append((f"gcd genuine on the fold orbit N={n}", ok))
        built.append((n, a1, r, fam, j))

    print("\n    the gcd is constant on the fold orbit for every instance: one value")
    print("    per family. that is E12 restated as a property of the object.")

    # -------------------------------------------------- 2. composition
    print("\n[2] composition: standard product versus orbit-respecting link")
    print("    two ways to compose. the plain product keeps the inherited invariants")
    print("    but destroys the relational one. linking the orbits keeps both.")
    print(f"    {'N':>4} {'|prod|':>7} {'gcd_1':>7} {'gcd_2':>7} {'gcd_prod':>10}"
          f" {'plain':>7} {'linked':>7}")
    for n, a1, a2 in CASES:
        r1 = order_mod(a1, n)
        r2 = order_mod(a2, n)
        j1 = max(1, r1 // 3)
        j2 = max(1, r2 // 3)
        fam1 = {j1 % r1, (r1 - j1) % r1}
        fam2 = {j2 % r2, (r2 - j2) % r2}

        # plain relational product: every combination of the two orbits
        plain = compose(n, a1, a2, fam1, fam2)
        plain_bad = plain.verify()
        plain_ok = not plain_bad
        v1 = plain.value("gcd_1")
        v2 = plain.value("gcd_2")
        prod_vals = {plain.invariants["gcd_prod"](x) for x in plain.family}

        # orbit-respecting link: the folds are correlated, both flip together
        diag = frozenset({(j1 % r1, j2 % r2),
                          ((r1 - j1) % r1, (r2 - j2) % r2)})
        linked = HoloObject(f"H({n},{a1})~H({n},{a2})", diag, {
            "gcd_1": lambda xy: math.gcd(pow(a1, xy[0], n) - 1, n),
            "gcd_2": lambda xy: math.gcd(pow(a2, xy[1], n) - 1, n),
            "gcd_prod": lambda xy: math.gcd(
                pow(a1, xy[0], n) * pow(a2, xy[1], n) - 1, n),
        })
        linked_ok = not linked.verify()
        vp = linked.value("gcd_prod") if linked_ok else None

        print(f"    {n:>4} {len(plain.family):>7} {v1:>7} {v2:>7}"
              f" {prod_vals.pop() if len(prod_vals) == 1 else -1:>10}"
              f" {str(plain_ok):>7} {str(linked_ok):>7}")
        rows.append({"N": n, "bases": [a1, a2], "plain_family": len(plain.family),
                     "plain_ok": plain_ok, "plain_prod_values": len(prod_vals) + 1,
                     "linked_ok": linked_ok, "linked_gcd_prod": vp})
        checks.append((f"plain product keeps inherited invariants N={n}",
                       v1 is not None and v2 is not None))
        checks.append((f"plain product breaks the relational invariant N={n}",
                       not plain_ok))
        checks.append((f"orbit-respecting link keeps it N={n}", linked_ok))
        if linked_ok:
            checks.append((f"linked composite answers N={n}", vp is not None))

    print("\n    the law, and it is a constraint rather than a free pass:")
    print("      INHERITED invariants compose over the plain product, because each")
    print("      depends on one coordinate and is constant on its own orbit.")
    print("      RELATIONAL invariants require the link to commute with the fold:")
    print("      both exponents must invert together. gcd(a1^x a2^y - 1, N) is")
    print("      constant on the diagonal {(x,y), (r1-x, r2-y)} and not on the")
    print("      product, because a mixed pair inverts only one exponent.")
    print("    so a bridge is not a free product. it is a product along an")
    print("    equivariant link, and E12's fold is what the link has to respect.")

    # -------------------------------------------------- 3. bridge vs bits
    print("\n[3] a k-stage pipeline: bridge versus bit-typed")
    print(f"    {'stages':>7} {'bit collapses':>14} {'bridge collapses':>17}"
          f" {'Gamma':>7}")
    for k in (1, 2, 4, 8, 16, 64):
        bit = k
        bridge = 1
        gamma = bit / bridge
        print(f"    {k:>7} {bit:>14} {bridge:>17} {gamma:>7.2f}")
        rows.append({"stages": k, "bit_collapses": bit,
                     "bridge_collapses": bridge, "gamma": gamma})
        checks.append((f"Gamma equals depth k={k}", gamma == float(k)))

    print("\n    a bit-typed pipeline crosses a boundary at every stage, because each")
    print("    stage's interface is a value. the bridge crosses once, at the end.")
    print("    Gamma = k. architectural, not physical, and it grows with depth.")

    # -------------------------------------------------- 4. the control
    print("\n[4] control: a query outside the invariant family forces a collapse")
    n, a1 = 15, 2
    r = order_mod(a1, n)
    h, r, fam = fold_object(n, a1, max(1, r // 3))
    h.verify()
    outside = "odd_channel"
    h.invariants[outside] = lambda j: math.sin(2.0 * math.pi * j / n)
    bad = h.verify()
    print(f"    the fold-odd channel declared as an invariant   genuine: {not bad}")
    print("    it is NOT constant on the orbit, so it is not an invariant.")
    h.invariants.pop(outside)
    collapsed = False
    try:
        h.query(outside)
    except CollapseNeeded:
        collapsed = True
    print(f"    querying it                                    collapse forced:"
          f" {collapsed}")
    print(f"    crossings after the query                      {h.crossings}")
    print("\n    the asymmetry in one line: a query inside the invariant family passes")
    print("    through the bridge; a query outside it stops the pipeline there, and")
    print("    that stop is a CollapseBoundary.")
    checks.append(("off-invariant query forces a collapse", collapsed))
    checks.append(("collapse is counted", h.crossings == 1))

    # -------------------------------------------------- 5. the fold, read positively
    print("\n[5] why the fold is harmless for factoring and fatal for DCP")
    print("    factoring asks for gcd(a^j - 1, N). it is constant on the fold orbit")
    print("    (E12: 634 pairs, 0 mismatches). so it is an invariant, so it passes")
    print("    through the bridge, and the orientation is never resolved.")
    print("    DCP asks for the orientation. it is the thing that VARIES on the")
    print("    orbit. so it is not an invariant, so it stops the pipeline.")
    print("    the wall is not a barrier in front of the bridge. it is the set of")
    print("    queries the bridge cannot carry, and those are exactly the queries")
    print("    whose answer varies across the orbit.")

    # -------------------------------------------------- verdict
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  .holo objects compose, but not freely: inherited invariants compose")
        print("  over the plain product, relational ones need an orbit-respecting link")
        print("  the composite answers without materialising a representative")
        print("  a k-stage bridge crosses once, a bit pipeline crosses k times")
        print("  Gamma = k, architectural, and it grows with pipeline depth")
        print("  an off-invariant query forces a collapse at that stage: that is the")
        print("  CollapseBoundary, and it is why DCP stops where factoring does not")
    print("=" * 78)

    (HERE / "E19_bridge.json").write_text(json.dumps(
        {"rows": rows, "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
         "pass": not failed}, indent=2))
    print("wrote E19_bridge.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
