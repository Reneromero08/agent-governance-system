"""Independent certificate validator with fixed-point Taylor enclosures on t/12.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_guard.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from math import factorial

from guardbase import check, finish, options, pins, require

T = 2**46
D = T*12
H = T//2
VALUE = 2**48
EXTRA = 2**100


class Enclosure:
    """Evaluate intervals in units of the original certificate using a longer polynomial."""
    def __init__(self, b):
        require(len(b) == 1025 and b[0] == 0 and all(type(z) is int for z in b), "Packet")
        self.values = {0: (Q(0), Q(0))}
        self.taylor = []
        scale = EXTRA*VALUE
        # Full coefficients in ascending odd powers of x=t/12, rounded DOWN.
        for m in range(1, 222, 2):
            signed = sum(value*j**m for j, value in enumerate(b))
            self.taylor.append((scale*(-1)**(m//2)*180**m*signed)//(4096**m*factorial(m)))
        # Each coefficient and each multiplication loses <1, never amplified for x in [0,1].
        self.rounding = 2*len(self.taylor)+1
        tail = sum(map(abs, b))*45**222*scale
        self.tail = (tail+factorial(222)-1)//factorial(222)
        self.global2, self.global4 = [
            sum(Q(abs(w)*VALUE)*(Q(15*j, 4096)**n) for j, w in enumerate(b)) for n in (2, 4)]

    def point(self, t):
        require(type(t) is int and 0 <= t <= D, "Time range")
        if t not in self.values:
            z, q = 0, t*t
            for c in reversed(self.taylor):
                z = c+(q*z)//(D*D)
            z = (t*z)//D
            self.values[t] = (Q(z-self.tail, EXTRA), Q(z+self.tail+self.rounding, EXTRA))
        return self.values[t]

    def curvature(self, t):
        if t == 0:
            return 0
        if t == D:
            return self.global2
        # Every inserted dyadic point first appeared in a cell of width 2h.
        step = min(H, t & -t)
        h2 = Q(step, T)**2
        l, c, r = (self.point(x) for x in (t-step, t, t+step))
        envelope = max(abs(l[k]-2*c[1-k]+r[k]) for k in (0, 1))
        return min(self.global2, envelope/h2+self.global4*h2/12)


def polarity(box):
    a, b = box
    require(a <= b and (a > 0 or b < 0), "Sign not proved")
    return 1 if a > 0 else -1


def validate(w, cert, refined, local):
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
    require(len(refined["resolved"]) == len(refined["roots"]) == 4, "Missing root")
    for (l, r), row, root in zip(brackets[:4], refined["resolved"], refined["roots"], strict=True):
        a, b = row["bracket"]
        require(l <= a < b <= r and Q(b-a, T) <= Q(1, 10**11), "Isolation width")
        require(polarity(w.point(a)) != polarity(w.point(b)), "No certified sign change")
        require(all(round(Q(t, T), 9) == Q(str(root)) for t in (a, b)), "Reported rounding")
        require(row["root"] == root, "Reported value")
    require(cert["coarse"] == sum(polarity(w.point(j)) != polarity(w.point(j+H))
                                  for j in range(H, D, H)), "Coarse count")
    return brackets


def audit():
    fits, before, after = [check(x+".json")["rows"] for x in ("fits", "triples", "forecasts")]
    results = []
    for f, first, last in zip(fits, before, after, strict=True):
        w = Enclosure(f["b"])
        controls = {}
        for name in ("local", "global"):
            proof = first["certificates"][name]
            end = last["certificates"][name]["refinement"]
            require(end["roots"] == last["roots"][name] and
                    end["roots"][:3] == first["roots"][name] == proof["refinement"]["roots"] and
                    end["resolved"][:3] == proof["refinement"]["resolved"], "Forecast changed")
            controls[name] = validate(w, proof["screen"], end, name == "local")
        require(len(controls["local"]) == len(controls["global"]), "Count conflict")
        cells = [sum(i*H <= l < (i+1)*H for l, _ in controls["local"]) for i in range(24)]
        require(sum(cells) == len(controls["local"]), "Lost roots")
        results.append(dict(cell_counts=cells, max_per_cell=max(cells),
                            screening=sum(len(first["certificates"][n]["screen"]["leaves"])
                                          for n in controls), checked_endpoints=len(w.values)))
    return results


def main(write):
    frozen = pins("check_guard.py", "fits.json", "triples.json", "forecasts.json")
    rows = audit()
    summary = dict(waves=len(rows), zeros=sum(sum(r["cell_counts"]) for r in rows),
                   inequalities=sum(r["screening"] for r in rows),
                   isolated_fourths=len(rows), max_in_coarse_cell=max(r["max_per_cell"] for r in rows))
    print(summary)
    finish("audit.json", frozen, write, rows=rows, summary=summary)


if __name__ == "__main__":
    main(options(__doc__).write)
