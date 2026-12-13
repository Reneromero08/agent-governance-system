"""Audit empty, partial and complete packets with the original curvature inequalities.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q

from band192 import require
from check_guard import D, H, T, Enclosure, polarity, validate
from grade188 import empty


def short(w, cert, refined):
    """The same witness checks as check_guard.validate on complete short lists."""
    require(0 < cert["count"] < 4, "Expected one to three zeros")
    local = True
    leaves = cert["leaves"]
    require(cert["unresolved"] == 0 and cert["samples"] == len(leaves), "Missing samples")
    edges = {v[0] for v in leaves} | {D}
    require(set(range(0, D+1, H)) <= edges, "Initial mesh lost")
    brackets = []
    end = 0
    for l, r, count, a, b, m in leaves:
        require(all(type(z) is int for z in (l, r, count, a, b, m)), "Integer record")
        h = r-l
        require(l == end and H//2**18 <= h <= H and h & (h-1) == 0 and l % h == 0, "Tiling")
        end = r
        for t, lower in ((l, a), (r, b)):
            box = w.point(t)
            require((t == 0 and lower == 0) or 0 < lower <= max(box[0], -box[1]), "Bad margin")
        necessary = w.global2
        if local:
            for t in (l, r):
                if t not in (0, D):
                    step = min(H, t & -t)
                    require({t-step, t+step} <= edges, "Extra reading")
            necessary = min(necessary, max(w.curvature(l), w.curvature(r))+w.global4*Q(h, T)**2/8)
        require(m >= necessary, "Unsound curvature")
        k = Q(m, 2)*Q(h, T)**2
        require(k < a+b or (k-a-b)**2 < 4*a*b, "Unresolved cell")
        change = l != 0 and polarity(w.point(l)) != polarity(w.point(r))
        require(count == int(change), "Wrong leaf verdict")
        if change:
            brackets.append((l, r))
    require(end == D and len(brackets) == cert["count"], "Total")
    require(len(refined["resolved"]) == len(refined["roots"]) == len(brackets), "Missing root")
    for (l, r), row, root in zip(brackets, refined["resolved"], refined["roots"], strict=True):
        a, b = row["bracket"]
        require(l <= a < b <= r and Q(b-a, T) <= Q(1, 10**11), "Isolation width")
        require(polarity(w.point(a)) != polarity(w.point(b)), "No certified sign change")
        require(all(round(Q(t, T), 9) == Q(str(root)) for t in (a, b)), "Reported rounding")
        require(row["root"] == root, "Reported value")
    require(cert["coarse"] == sum(polarity(w.point(j)) != polarity(w.point(j+H))
                                  for j in range(H, D, H)), "Coarse count")
    return brackets


def audit(outcomes, fourths):
    leaves = zeros = 0
    for f, z in zip(outcomes, fourths, strict=True):
        receipt = f["fit"]["receipt"]
        require(receipt["before"] == receipt["after"] and receipt["changed"] > 0, "Loan")
        require(f["triple"]["resolved"] == z["resolved"][:3], "Changed first triples")
        w = Enclosure(f["b"])
        screen = f["screen"]
        require(screen["unresolved"] == 0 and screen["count"] is not None, "Unsettled count")
        if screen["count"] >= 4:
            roots = validate(w, screen, z, True)
        elif screen["count"]:
            roots = short(w, screen, z)
        else:
            roots = empty(w, screen, z)
        zeros += len(roots)
        leaves += len(f["screen"]["leaves"])
    return dict(leaves=leaves, zeros=zeros, distinct_reconstructions=len(outcomes))
