"""Verify the Compass on known, exact-pattern and unmodelled controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh swarm249.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""

from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations, product

from blind247 import discover
from bound235 import load, pins
from grade247 import loaded
from learn246 import projected
from learn247 import sample, sockets
from peel227 import digest, encoded, mode, need, save
from reader249 import ACTIVE, ALL, Reader, Revision, arrange, diversify, learn, ring, signatures
from swarm248 import actual_reversal, panels

INPUTS = ("reader249.py", "swarm249.py", "learned247.json", "learn247.py", "blind247.py",
          "learn246.py", "grade246.py", "swarm248.py", "swarm248.json", "grade247.json",
          "grade247.py", "inspect240.py", "gas242.json", "companion242.json", "train245.py")
DIRECTIONS = [(a, q) for a in (1, 2, 4) for q in range(8) if a != q]
OLD = ([("on", j) for j in range(11)] + [("ordered", *p) for p in permutations(range(11), 2)]
       + [("xor", *p) for p in combinations(range(11), 2)])
EXACT = [("exact", h) for h in range(1, ALL+1)]


def fires(g, h):
    if g[0] == "pair":
        return h == g[1] or h == g[2]
    if g[0] == "exact":
        return g[1] == h
    x = bool(h & (1 << g[1]))
    if g[0] == "on":
        return x
    y = bool(h & (1 << g[2]))
    return x != y if g[0] == "xor" else x and not y


@lru_cache(None)
def reversing(f, a, q, kind):
    # A nonempty exact set is equivalent for edge existence to requiring
    # one bit on, plus one off if any spare lies outside. An edge entering
    # or leaving the pattern lifts by fixing all other spare bits.
    on = dict(on=[1], full=[1], exact=[1], ordered=[1], xor=[1, 2])[kind]
    size = 2 if kind in ("on", "full") else 4
    return actual_reversal([f[q if u == a and j in on else u]
                            for j in range(size) for u in range(8)])


def shape(g):
    return "full" if g == ("exact", ALL) else g[0]


def reference():
    data, layout, wave, tape = sample()
    positions = sockets(layout)[:3]
    initial = [r[0] for r in data]
    raw = discover(14, initial, lambda i, m: data[i][projected(m, positions)])
    prior = loaded()["worlds"]["clean"]
    need(digest(encoded(raw["trace"])) == prior["trace_sha256"], "Wrong historical log")
    active = raw["actions"]
    rows = learn(raw["trace"], initial, active)
    spare = sorted(set(range(14)) - set(active))
    convert = [projected(sum(1 << x for j, x in enumerate(active) if u >> j & 1),
                         positions) for u in range(8)]
    real = lambda f: tuple(int(f[x]) for x in convert)
    need(rows == {i: real(f) for i, f in enumerate(data) if not f[0]}, "Unpaid learning")
    counts = panels()
    for part in ("early", "mixed", "late", "all"):
        need(counts["nominal_"+part] == counts["stress_"+part], "Stress drift")
    late = {real(f): n for f, n in counts["nominal_late"].items()}
    need(set(late) <= set(rows.values()), "Unseen late profile")
    return rows, late, dict(addresses=active, spares=spare, trace=prior["trace_sha256"],
                            paid=len(raw["trace"]), wave=wave, tape=tape, rows=len(rows),
                            late_rows=sum(late.values()), total=len(data))


def local(rows, meta):
    old = load("swarm248.json")
    need(old["known_addresses"] == meta["addresses"], "Old binding changed")
    team = old["families"]["union"]
    original = [projected(t[0], meta["spares"]) for t in team["teams"]
                if projected(t[0], meta["addresses"]) == 1]
    need(len(set(original)) == 8 and {0, ALL} <= set(original), "Wrong repeated plan")
    original.remove(0)
    codes = diversify(len(rows))
    assigned = {i: tuple(code + [ALL]) for i, code in zip(rows, codes)}
    new_h = set().union(*assigned.values())
    need(len(new_h) == 6*len(rows)+1, "Overlap")
    # Empty and full singleton controls, six groups, three full active pairs.
    for hs in assigned.values():
        need(3*sum(1+x.bit_count() for x in (0, *hs)) + 39 == 195, "Press budget")
        need(all(any(fires(g, x) for x in hs[:-1]) for g in OLD), "Lost old coverage")
    # Direct witnesses on each row, independent of the global stability promise.
    # Firing a nonfull gate gives a changed bit between empty and full controls.
    # Full-only gains require a larger active setting to fail.
    def compare(g, a, q, f, hs):
        hits = [h for h in hs if fires(g, h)]
        if not hits or f[a] == f[q]:
            return False
        return bool(f[a] or not fires(g, ALL) or
                    any(not f[u] for u in (3, 5, 6) if u & a == a))
    n_old = 0
    for i, f in rows.items():
        for a, q in DIRECTIONS:
            for g in OLD:
                truth = reversing(f, a, q, shape(g))
                need(compare(g, a, q, f, assigned[i]) == truth, "Local witness failed")
                n_old += truth
    need(n_old == team["panels"]["calibration"]["reversals"], "Study 248 mismatch")
    # With a stable fault, a changed reply on any one row detects it.
    laws = []
    for a, q in DIRECTIONS:
        ids = [i for i, f in rows.items() if f[a] != f[q]]
        seen = set().union(*(assigned[i] for i in ids))
        bound = 1 + 6*len(ids)
        need(len(seen) == bound, "Missed local bound")
        laws.append(dict(a=a, q=q, changed=len(ids), detected=bound))
    return dict(repeated=sorted(original), codes_sha256=digest(encoded(codes)), laws=laws,
                old_reversals=n_old, total=sum(x["detected"] for x in laws),
                min=min(x["detected"] for x in laws), max=max(x["detected"] for x in laws),
                original=len(original)*len(laws), per_row=27, presses=195)


def check_rotations(n):
    seq = ring()*2
    hits, min_hits, max_presses = Counter(), n, 0
    for start in range(ALL):
        window, second = arrange(seq[start:start+n])
        hits.update(window)
        for chunk in (window, window[:-4]):
            words = signatures(chunk)
            min_hits = min(min_hits, min(x.bit_count() for x in words))
        need(second in window[:-2] and second & window[-1] == second
             and any(h != second and h & window[-1] == h and h & window[-2] == h
                     for h in window[:-2]), "No cached lower endpoints")
        max_presses = max(max_presses, 6*sum(1+h.bit_count() for h in window))
    need(len(hits) == ALL and set(hits.values()) == {n}, "Unequal coverage")
    return dict(starts=ALL, each=n, minimum_old_weight=min_hits,
                max_clean_presses=max_presses)


class Oracle:
    """Packed batch simulator. Check every reused raw bit against the paid prefix."""
    def __init__(self, r, meta):
        self.r = r
        self.layout = meta["addresses"] + meta["spares"]
        self.activemask = sum(1 << i for i in self.layout[:3])
        self.u = [self.transport(v) for v in range(8)]
        self.h = [self.transport(h << 3) for h in range(ALL+1)]
        need(len({m | h for m in self.u for h in self.h}) == 16384, "Bad transport")
        self.base, self.spent = [], {}
        for z, (a, _, _, _) in enumerate(r.blocks):
            word = 0
            for j, h in enumerate(r.patterns):
                i = r.sender(z, j)
                m = self.u[a] | self.h[h]
                need((i, m) not in self.spent and projected(m, self.layout) == (a | h << 3),
                     "Bad request")
                self.spent[i, m] = z, j
                word |= r.rows[i][a] << j
            self.base.append(word)
        self.words = {g: sum(1 << j for j, h in enumerate(r.patterns) if fires(g, h))
                      for g in OLD}
        self.words.update({("exact", h): 1 << j for j, h in enumerate(r.patterns)})
        self.words[None] = 0

    def transport(self, v):
        return sum(1 << x for j, x in enumerate(self.layout) if v & (1 << j))

    def trial(self, law, row_only=None):
        r = self.r
        a, q, g = law if law else (-1, -1, None)
        words = self.base[:]
        if g and g[0] == "pair":
            trigger = sum(self.words.get(("exact", x), 0) for x in g[1:])
        else:
            trigger = self.words.get(g, 0)
        for z, (u, t, ids, _) in enumerate(r.blocks):
            if u != a or r.rows[ids[0]][u] == r.rows[ids[0]][q]:
                continue
            if row_only is None:
                words[z] ^= trigger
            else:
                words[z] ^= sum(1 << j for j in range(r.n)
                                if trigger >> j & 1 and r.sender(z, j) == row_only)
        until = [0]*6
        extra = {}
        def batch(z, l, end):
            need(until[z] == l and l < end <= r.n, "Unpaid or duplicate batch")
            until[z] = end
            return (words[z] >> l) & ((1 << (end-l))-1)

        def read(i, u, h, cached):
            key = i, self.u[u] | self.h[h]
            z, j = self.spent.get(key, (0, r.n))
            f = r.rows[i]
            v = f[q if u == a and fires(g, h) and row_only in (None, i) else u]
            if cached:
                need(j < until[z] and (words[z] >> j) & 1 == v, "Invented cached bit")
            else:
                need(j >= until[z] and key not in extra, "Double charge")
                extra[key] = v
            return v

        result = r.audit(batch, read)
        need(result["calls"] == sum(until)+len(extra), "Wrong bill")
        need(result["presses"] == sum(r.cost[end] for end in until)
             + sum(m.bit_count() for i, m in extra), "Wrong button bill")
        for i, (x, y) in result["direct"].items():
            m, n = (self.u[u] | self.h[h] for u, h in (x, y))
            need(m != n and m & n == m, "Not comparable")
            for mask, value in ((m, 1), (n, 0)):
                z, j = self.spent.get((i, mask), (0, r.n))
                actual = (words[z] >> j) & 1 if j < until[z] else extra.get((i, mask))
                need(actual == value, "Unpaid witness")
        return result


def sweep(reader, meta, late):
    oracle = Oracle(reader, meta)
    maximum = dict(calls=0, presses=0, first=0, identified=0)
    sums = {k: Counter() for k in ("old", "full", "exact", "clean")}
    truth = {}
    for kind, a, q in product(("exact", "full", "on", "ordered", "xor"), ACTIVE, range(8)):
        truth[kind, a, q] = {i for i, f in reader.rows.items() if reversing(f, a, q, kind)}
    worlds = [None] + [(a, q, g) for a, q in DIRECTIONS for g in OLD + EXACT]
    last = None
    for law in worlds:
        found = oracle.trial(law)
        if law:
            a, q, g = law
            kind = shape(g)
            family = kind if kind in ("exact", "full") else "old"
            expected = law if g[0] != "exact" or g[1] in reader.index else None
            if reader.opaque:
                expected = (a, q, ("table", oracle.words[g]))
            direct = truth[kind, a, q]
        else:
            family, expected, direct = "clean", None, set()
        need(found["law"] == expected, "Missed, misclassified or false alarm")
        need(set(found["direct"]) == (direct if expected else set()), "Missing or spurious evidence")
        stats = sums[family]
        stats["cases"] += 1
        stats["named"] += int(expected is not None)
        stats["reversing_panels"] += bool(direct)
        stats["reversing_rows"] += len(direct)
        stats["witnessed_rows"] += len(found["direct"])
        stats["detected_without_reversal"] += int(bool(expected) and not direct)
        if law and expected:
            # This is a forecast using the decoded law, never a paid witness.
            u, v, gate = found["law"]
            for f, count in late.items():
                effect = f[u] != f[v]
                need(effect == (f[a] != f[q]), "Transfer error")
                stats["late_changed_rows"] += count * effect
                if reader.opaque:
                    # The table was checked in full above, including the spare order.
                    gate = g
                stats["late_reversals"] += count * reversing(f, u, v, shape(gate))
        if found["calls"] > maximum["calls"]:
            last = law
        for key in maximum:
            maximum[key] = max(maximum[key], found[key])
        stats["sum_calls"] += found["calls"]
    need(maximum["identified"] == 6*reader.n, "Diagnosis budget failed")
    if reader.opaque:
        need(maximum["calls"] == 6*reader.n+3, "Table witness budget failed")
    else:
        need(maximum["first"] == 6*reader.n and maximum["calls"] == 6*reader.n+1,
             "Budget bound failed")
    need(sums["old"]["witnessed_rows"] == 102399 and sums["old"]["late_reversals"] == 1001000,
         "Old reversal counts changed")
    return dict(n=reader.n, patterns_sha256=digest(encoded(reader.patterns)), scores=sums,
                maximum=maximum, last=last, clean=6*reader.n, cases=len(worlds))


def break_stability(full, meta):
    # A fault confined to one of the two rows at the lowest boundary.
    # One queried copy can detect it. The other can never confirm it.
    counts = Counter()
    oracle = Oracle(full, meta)
    for h in range(1, ALL+1):
        for i in full.blocks[-1][2]:
            try:
                answer = oracle.trial((1, 0, ("exact", h)), row_only=i)
            except Revision as exc:
                need(str(exc) == "Contradiction failed", "Unrelated error")
                counts["inconsistent_on_repair"] += 1
            else:
                need(answer["law"] is None and not answer["direct"], "Unsupported certainty")
                counts["quiet_despite_reversal"] += 1
    need(set(counts.values()) == {ALL} and len(counts) == 2, "Unstable control drift")
    return dict(counts)


def two_controls():
    # After an anomaly, could an older trigger explain it? Check each
    # candidate separately against Flash's two alternative observations.
    total = 0
    for h in range(1, ALL+1):
        pool = ALL ^ h
        if pool.bit_count() < 2:
            pool = h
        bits = [1 << j for j in range(11) if pool >> j & 1]
        x, y = (h ^ bit for bit in bits[:2])
        need(0 < x != y > 0 and h not in (x, y), "Invalid controls")
        for g in OLD:
            if fires(g, h):
                total += 1
                need(fires(g, x) or fires(g, y), "Control miss")
    return dict(patterns=ALL, active_gate_cases=total, further_replies=2)


def novel(closed, open_reader, meta):
    # Every pair differing by one spare bit, excluding the empty set.
    # These gates are absent from the dictionary. Compare the fast
    # diagnosis and the table reader on the same hidden instrument.
    fast = Oracle(closed, meta)
    table = Oracle(open_reader, meta)
    pairs = [("pair", h, h | (1 << b)) for h in range(1, ALL+1)
             for b in range(11) if not h >> b & 1]
    need(len(pairs) == len(set(pairs)) == 11253, "Wrong cube edge count")
    counts = Counter()
    worst, example = 0, None
    for g in pairs:
        _, x, y = g
        # Only a top edge is upward closed. Others have a spare-only exit.
        kind = "full" if y == ALL else "exact"
        word = (1 << open_reader.index[x]) | (1 << open_reader.index[y])
        for a, q in DIRECTIONS:
            result = table.trial((a, q, g))
            need(result["law"] == (a, q, ("table", word)), "Wrong inferred truth table")
            target = {i for i, f in closed.rows.items() if reversing(f, a, q, kind)}
            need(target == set(result["direct"]), "Wrong pair evidence")
            counts["witnessed_rows"] += len(target)
            counts["recovered"] += 1
            worst = max(worst, result["calls"])
            try:
                output = fast.trial((a, q, g))
            except Revision as exc:
                need(str(exc) == "Outside dictionary", "Unexpected failure")
                counts["dictionary_rejected"] += 1
            else:
                need((a, q) == (1, 0) and output["law"] in
                     [(1, 0, ("exact", v)) for v in (x, y)], "Unexpected alias")
                counts["dictionary_alias"] += 1
                if not example:
                    example = dict(hidden=g, decoded=output["law"], calls=output["calls"])
    need(worst <= 6*ALL+3, "Unbounded repair")
    return dict(pairs=len(pairs), counts=counts, example=example, max_calls=worst)


def run():
    rows, late, meta = reference()
    p = ring()
    local_score = local(rows, meta)
    readers = [Reader(rows, p[:n]) for n in (278, 279, ALL)]
    full = readers[-1]
    scores = [sweep(r, meta, late) for r in readers]
    open_reader = Reader(rows, p, opaque=True)
    data = dict(inputs=pins(*INPUTS), meta=meta, local=local_score,
                order=full.order, cuts=full.cuts, blocks=full.blocks,
                patterns=digest(encoded(p)), windows=[check_rotations(n) for n in (278, 279)],
                sweeps=scores, unstable=break_stability(full, meta), controls=two_controls(),
                table=sweep(open_reader, meta, late), novel=novel(full, open_reader, meta))
    return data


if __name__ == "__main__":
    write = mode()
    data = run()
    save("swarm249.json", encoded(data), write)
    print("Verified", [(s["n"], s["maximum"]) for s in data["sweeps"]])
