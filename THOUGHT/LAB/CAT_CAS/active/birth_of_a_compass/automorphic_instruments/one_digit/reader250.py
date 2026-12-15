"""Learn which response equivalences need independent repeat observations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh swarm250.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""

from collections import defaultdict, deque
from functools import lru_cache

BUTTONS = (1, 2, 4)


def insist(ok, message):
    if not ok:
        raise ValueError(message)


def first(word):
    """Pattern number in the 1-based packed order."""
    return (word & -word).bit_length()


def color(width):
    # Discover the smaller color class of the nonempty spare graph.
    n = (1 << width)-1
    todo, side = deque([1]), {1: 0}
    while todo:
        u = todo.popleft()
        for k in range(width):
            v = u ^ (1 << k)
            if not v:
                continue
            if v not in side:
                side[v] = 1-side[u]
                todo.append(v)
            insist(side[u] != side[v], "Color conflict")
    insist(len(side) == n, "Disconnected graph")
    return sorted((sum(1 << (h-1) for h, c in side.items() if c == b)
                   for b in (0, 1)), key=int.bit_count)


class Compass:
    """Only the paid calibration rows, spare width and trust scope are supplied."""
    def __init__(self, rows, scope="edge", width=11):
        insist(scope in ("rare", "trust", "edge", "isolated"), "Unknown scope")
        self.rows = rows
        self.scope = scope
        self.n = (1 << width)-1
        self.full = (1 << self.n)-1
        self.small, self.large = color(width)
        groups = defaultdict(list)
        for i, f in sorted(rows.items()):
            insist(len(f) == 8 and set(f) == {0, 1}, "Invalid calibration")
            groups[tuple(f)].append(i)
        self.classes = sorted(tuple(ids) for ids in groups.values())
        insist(all(len(g) >= 2 for g in self.classes), "Missing replicates")

        # Learn the smallest observable changes under substitution of a
        # single active button. No row IDs, rank or threshold table provided.
        self.delta, self.options = {}, {}
        for a in BUTTONS:
            diffs = {q: frozenset(i for i, f in rows.items() if f[a] != f[q])
                     for q in range(8) if q != a}
            insist(all(diffs.values()) and len(set(diffs.values())) == len(diffs),
                   "Indistinguishable replacement")
            minimal = {s for s in diffs.values() if not any(t < s for t in diffs.values())}
            for q, support in diffs.items():
                insist(sum(t <= support for t in minimal) == 1, "Unresolved direction")
                self.delta[a, q] = support
            for t in minimal:
                g = tuple(sorted(t))
                insist(g in self.classes, "Minimal change is not one class")
                opts = tuple(q for q, s in diffs.items() if t <= s)
                ordered = sorted((diffs[q] for q in opts), key=len)
                insist(all(x < y for x, y in zip(ordered, ordered[1:])), "Not nested")
                self.options[a, g] = opts
        self.directions = sorted(self.options, key=lambda d: (-len(self.options[d]), d))
        risk = min(len(g) for a, g in self.options)
        rare = [d for d in self.options if len(d[1]) == risk]
        insist(len(rare) == 1 and risk == 2 and len(self.options[rare[0]]) == 1,
               "This schedule needs one uniquely thin two-copy cut")
        self.rare = rare[0]
        self.tests, self.guards, self.finish = {}, [], []
        for a in BUTTONS:
            for g in self.classes:
                d = a, g
                if scope == "isolated" or (scope == "rare" and d == self.rare):
                    self.protect(a, g, self.full)
                elif scope == "rare":
                    continue
                elif scope == "trust" or d not in self.options or d == self.rare:
                    self.protect(a, g, self.small)
                else:
                    insist(len(g) >= 4, "Cannot split into two replicated groups")
                    self.protect(a, g[:2], self.large)
                    self.protect(a, g[2:], self.small)
        if scope != "trust":
            for d in self.directions:
                a, group = d
                seen = 0
                for i in group:
                    seen |= self.tests.get((i, a), 0)
                if seen != self.full:
                    self.finish.append((d, self.full ^ seen))
        self.guard_cost = sum(mask.bit_count() for mask in self.tests.values())
        self.clean_cost = self.guard_cost + sum(m.bit_count() for d, m in self.finish)

    def protect(self, a, g, masks):
        insist(len(g) >= 2, "Unpaired check")
        self.guards.append((a, g, masks))
        for i in g:
            insist((i, a) not in self.tests, "Repeated observation")
            self.tests[i, a] = masks

    def schedule(self):
        def label(d):
            a, g = d
            return dict(button=a, ids=g, replacements=self.options[d])
        return dict(scope=self.scope, guard=self.guard_cost, clean=self.clean_cost,
                    rare=label(self.rare), minimal=[label(d) for d in self.directions],
                    batches=[(a, g, m.bit_count()) for a, g, m in self.guards],
                    later=[(label(d), m.bit_count()) for d, m in self.finish])

    @lru_cache(None)
    def split(self, a, choices):
        tests = []
        for i in sorted(self.rows):
            f = self.rows[i]
            yes = tuple(v for v in choices if f[v])
            no = tuple(v for v in choices if not f[v])
            if yes and no:
                tests.append((max(len(yes), len(no)), i, no, yes))
        insist(tests, "No separating row")
        _, i, no, yes = min(tests)
        return i, no, yes

    def run(self, read):
        """read(i, a, masks) returns raw 1 bits on exactly the selected masks.

        Every set bit of masks costs a reply, including observed zeroes.
        A rejection always cites two readings on distinct, calibrated copies.
        """
        count, paid = 0, {}

        def observe(i, a, masks):
            nonlocal count
            before, old = paid.get((i, a), (0, 0))
            insist(not masks & before and 0 < masks <= self.full, "Invalid purchase")
            raw = read(i, a, masks)
            insist(type(raw) is int and raw >= 0 and not raw & ~masks, "Bad response")
            paid[i, a] = before | masks, old | raw
            count += masks.bit_count()
            return raw

        for a, group, masks in self.guards:
            ref = group[0]
            base = observe(ref, a, masks)
            for i in group[1:]:
                word = observe(i, a, masks)
                if word != base:
                    h = first(word ^ base)
                    p = 1 << (h-1)
                    return dict(status="reject", calls=count,
                                witness=(a, h, ref, int(bool(base & p)), i, int(bool(word & p))))
        if self.scope == "trust":
            return dict(status="pass", calls=count)

        def changes(d):
            a, group = d
            seen = diff = 0
            for i in group:
                m, word = paid.get((i, a), (0, 0))
                seen |= m
                diff |= word ^ (m if self.rows[i][a] else 0)
            return seen, diff

        def diagnose(d, hits):
            a, group = d
            options = self.options[d]
            h = 1 << (first(hits)-1)
            while len(options) > 1:
                i, no, yes = self.split(a, options)
                bought, raw = paid.get((i, a), (0, 0))
                bit = raw & h if bought & h else observe(i, a, h)
                options = yes if bit else no
            return dict(status="pass", calls=count, law=(a, options[0], hits))

        # A trusted substitution changes exactly one minimal class. Some
        # directions already have every mask covered by the duplicate checks.
        for d in self.directions:
            seen, hits = changes(d)
            if hits and seen == self.full:
                return diagnose(d, hits)
        for d, masks in self.finish:
            a, group = d
            observe(group[0], a, masks)
            seen, hits = changes(d)
            insist(seen == self.full, "Incomplete activation table")
            if hits:
                return diagnose(d, hits)
        return dict(status="pass", calls=count, law=None)
